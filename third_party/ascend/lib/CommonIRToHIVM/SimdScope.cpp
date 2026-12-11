// Lower an explicit tile SIMD region before tensor bufferization. Logical
// tensors live in the frontend; only the target region contains AVE vectors.
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <optional>

namespace mlir::triton {
namespace {
using namespace mlir::hivmave;

static bool supportedElement(Type ty) {
  return ty.isF32() || ty.isF16() || ty.isBF16() || ty.isInteger(8) ||
         ty.isInteger(16) || ty.isInteger(32) || ty.isInteger(64);
}

// A vector register is 2048 bits, except that 64-bit lanes span 4096 bits
// (matching IsAllowedAVEBitsVector and the reference's full-register lane
// counts).  Returns 0 for an element type without a register width.
static int64_t fullRegisterLanes(Type elem) {
  if (!elem.isIntOrFloat())
    return 0;
  int64_t bits = elem.getIntOrFloatBitWidth();
  int64_t width = bits == 64 ? 4096 : 2048;
  return width / bits;
}

static bool supportedBuffer(Value value, bool reading) {
  auto ty = dyn_cast<MemRefType>(value.getType());
  if (!ty || ty.getRank() != 1 || !ty.hasStaticShape())
    return false;
  auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(ty.getMemorySpace());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (!space || space.getAddressSpace() != hivm::AddressSpace::UB ||
      failed(ty.getStridesAndOffset(strides, offset)) || strides[0] != 1)
    return false;
  auto elem = ty.getElementType();
  if (!supportedElement(elem))
    return false;
  int64_t lanes = ty.getDimSize(0);
  int64_t full = fullRegisterLanes(elem);
  if (full == 0)
    return false;
  // vlds fills a whole register, so a short view would leave the upper lanes
  // undefined.  vsts is an element-granular masked store, so it may be
  // narrower (the bf16 narrowing path stores 64 of 128 lanes) but never wider.
  if (reading ? lanes != full : lanes > full)
    return false;
  return true;
}

// A predicate buffer is a whole rank-one i1 UB allocation: the element type is
// the dispatch key because i1 is not a data element in AVE.  Subviews are not
// accepted: pld/pst address the packed register from its base, so a bit-window
// would need byte-address scaling that the i1 memref does not express.
static bool isPredicateBuffer(Value value) {
  auto ty = dyn_cast<MemRefType>(value.getType());
  if (!ty || ty.getRank() != 1 || !ty.hasStaticShape() ||
      !ty.getElementType().isInteger(1) || !ty.getLayout().isIdentity())
    return false;
  auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(ty.getMemorySpace());
  return space && space.getAddressSpace() == hivm::AddressSpace::UB;
}

// The hardware density is the inverse of the logical lane count: a 256-lane
// predicate is one packed bit per data byte (pb8), 128 lanes are pb16, and 64
// lanes are pb32.
static std::optional<FunctionDistType> predicateDensity(int64_t lanes) {
  switch (lanes) {
  case 256:
    return FunctionDistType::PB8;
  case 128:
    return FunctionDistType::PB16;
  case 64:
    return FunctionDistType::PB32;
  default:
    return std::nullopt;
  }
}

static VectorType vectorTypeFor(RankedTensorType ty) {
  return VectorType::get(ty.getShape(), ty.getElementType());
}

// A tensor operand may be a splat constant hoisted outside the SIMD scope by
// canonicalization.  Materialize it as an AVE scalar broadcast at the use.
static Value resolveTile(OpBuilder &builder, IRMapping &values, Value v,
                         Location loc) {
  if (Value mapped = values.lookupOrNull(v))
    return mapped;
  // A scope-external tt.splat of a runtime scalar (e.g. tl.full(..., pid)) is
  // broadcast at the use; the scalar is captured by the outlined region.
  if (auto splat = v.getDefiningOp<triton::SplatOp>()) {
    auto ty = dyn_cast<RankedTensorType>(splat.getType());
    if (!ty || !ty.getElementType().isIntOrFloat() ||
        ty.getElementType().isInteger(1))
      return Value();
    return builder.create<VFBroadcastScalarOp>(loc, vectorTypeFor(ty),
                                               splat.getSrc())
        .getResult();
  }
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return Value();
  auto ty = dyn_cast<RankedTensorType>(cst.getType());
  auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
  if (!ty || !dense || !dense.isSplat() || !ty.getElementType().isIntOrFloat() ||
      ty.getElementType().isInteger(1))
    return Value();
  auto attr = dyn_cast<TypedAttr>(dense.getSplatValue<Attribute>());
  if (!attr)
    return Value();
  Value scalar = builder.create<arith::ConstantOp>(loc, attr);
  return builder.create<VFBroadcastScalarOp>(loc, vectorTypeFor(ty), scalar)
      .getResult();
}

static Value allTrue(OpBuilder &builder, Location loc, int64_t lanes) {
  auto maskTy = VectorType::get({lanes}, builder.getI1Type());
  return builder
      .create<VFPgeOp>(loc, maskTy, PgePatternAttr::get(builder.getContext(),
                                                        PgePattern::ALL))
      .getResult();
}

static Value zeroVector(OpBuilder &builder, Location loc, VectorType vecTy) {
  Type elem = vecTy.getElementType();
  Value zero;
  if (elem.isIntOrIndex())
    zero = builder.create<arith::ConstantOp>(loc, IntegerAttr::get(elem, 0));
  else
    zero = builder.create<arith::ConstantOp>(loc, FloatAttr::get(elem, 0.0));
  return builder.create<VFBroadcastScalarOp>(loc, vecTy, zero).getResult();
}

static std::optional<CmpType> mapCmpFPredicate(arith::CmpFPredicate pred) {
  switch (pred) {
  case arith::CmpFPredicate::OEQ:
  case arith::CmpFPredicate::UEQ:
    return CmpType::EQ;
  case arith::CmpFPredicate::ONE:
  case arith::CmpFPredicate::UNE:
    return CmpType::NE;
  case arith::CmpFPredicate::OGT:
  case arith::CmpFPredicate::UGT:
    return CmpType::GT;
  case arith::CmpFPredicate::OGE:
  case arith::CmpFPredicate::UGE:
    return CmpType::GE;
  case arith::CmpFPredicate::OLT:
  case arith::CmpFPredicate::ULT:
    return CmpType::LT;
  case arith::CmpFPredicate::OLE:
  case arith::CmpFPredicate::ULE:
    return CmpType::LE;
  default:
    return std::nullopt;
  }
}

static std::optional<CmpType> mapCmpIPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
  case arith::CmpIPredicate::eq:
    return CmpType::EQ;
  case arith::CmpIPredicate::ne:
    return CmpType::NE;
  case arith::CmpIPredicate::sgt:
    return CmpType::GT;
  case arith::CmpIPredicate::sge:
    return CmpType::GE;
  case arith::CmpIPredicate::slt:
    return CmpType::LT;
  case arith::CmpIPredicate::sle:
    return CmpType::LE;
  case arith::CmpIPredicate::ugt:
    return CmpType::UGT;
  case arith::CmpIPredicate::uge:
    return CmpType::UGE;
  case arith::CmpIPredicate::ult:
    return CmpType::ULT;
  case arith::CmpIPredicate::ule:
    return CmpType::ULE;
  }
  return std::nullopt;
}

// Carry the SSA mapping through loops, retaining only scalar/index control
// flow and UB views. No live-outs, implicit scalarization or memory fallback.
static LogicalResult lowerScope(tile::SimdScopeOp src) {
  OpBuilder builder(src);
  auto loc = src.getLoc();
  auto *ctx = src.getContext();
  auto vf = builder.create<scope::ScopeOp>(loc, TypeRange{});
  vf->setAttr("outline", builder.getUnitAttr());
  vf->setAttr("no_inline", builder.getUnitAttr());
  vf->setAttr("vector_mode", builder.getStringAttr("vec"));
  vf->setAttr("hivm.vector_function", builder.getUnitAttr());
  vf->setAttr("hivm.func_core_type", hivm::TFuncCoreTypeAttr::get(ctx, hivm::TFuncCoreType::AIV));
  vf->setAttr("hivm.tcore_type", hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::VECTOR));
  vf->setAttr("hivm.vf_mode", hivm::VFModeAttr::get(ctx, hivm::VFMode::SIMD));
  // Work on a clone so diagnostics never leave a half-converted source region.
  IRMapping cloned;
  src.getBody().cloneInto(&vf->getRegion(0), cloned);
  auto &body = vf->getRegion(0).front();
  builder.setInsertionPointToStart(&body);
  IRMapping values;
  SmallVector<Operation *> erase;
  auto result = vf->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (op == vf.getOperation() || isa<VFPgeOp>(op)) return WalkResult::advance();
    auto fail = [&](StringRef reason) {
      op->emitError(reason);
      return WalkResult::interrupt();
    };
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (loop.getNumResults()) return fail("SIMD loop-carried values are unsupported");
      return WalkResult::advance();
    }
    if (isa<scf::YieldOp, memref::SubViewOp>(op)) return WalkResult::advance();
    if (isa<arith::IndexCastOp, arith::AddIOp, arith::MulIOp>(op) &&
        op->getResult(0).getType().isIntOrIndex()) return WalkResult::advance();
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      if (!isa<RankedTensorType>(cst.getType())) return WalkResult::advance();
      auto tensorTy = cast<RankedTensorType>(cst.getType());
      auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
      if (!dense || !dense.isSplat())
        return fail("only splat tensor constants are supported");
      auto splatAttr = dyn_cast<TypedAttr>(dense.getSplatValue<Attribute>());
      if (!splatAttr)
        return fail("splat tensor constant requires a typed attribute");
      Value scalar =
          builder.create<arith::ConstantOp>(op->getLoc(), splatAttr);
      auto vecTy = vectorTypeFor(tensorTy);
      auto vec = builder.create<VFBroadcastScalarOp>(op->getLoc(), vecTy, scalar);
      values.map(op->getResult(0), vec.getResult());
      erase.push_back(op);
      return WalkResult::advance();
    }
    builder.setInsertionPoint(op);
    auto at = op->getLoc();
    Value replacement;
    if (auto splat = dyn_cast<triton::SplatOp>(op)) {
      auto tensorTy = cast<RankedTensorType>(splat.getType());
      auto vecTy = vectorTypeFor(tensorTy);
      auto vec = builder.create<VFBroadcastScalarOp>(at, vecTy, splat.getSrc());
      replacement = vec.getResult();
    } else if (auto load = dyn_cast<tile::VLoadOp>(op)) {
      Value base = op->getOperand(0);
      auto tensorTy = cast<RankedTensorType>(load.getResult().getType());
      if (cast<MemRefType>(base.getType()).getElementType().isInteger(1)) {
        // tle.vload on an i1 buffer is a packed-predicate load (pld).
        if (!isPredicateBuffer(base))
          return fail("predicate vload requires a whole rank-one i1 UB buffer");
        auto dens = predicateDensity(tensorTy.getShape()[0]);
        if (!dens)
          return fail("predicate vload requires 64, 128 or 256 lanes");
        auto maskTy = VectorType::get(tensorTy.getShape(), builder.getI1Type());
        auto zero = builder.create<arith::ConstantIndexOp>(at, 0);
        // The plain builder already selects LoadDist::NORM, which is what a
        // packed predicate load wants; only the density is extra.
        auto ave = builder.create<VFLoadOp>(at, maskTy, base, zero);
        ave->setAttr("functionType", FunctionDistTypeAttr::get(ctx, *dens));
        replacement = ave.getResult(0);
      } else {
        if (!supportedBuffer(base, true)) return fail("vload requires a full-register contiguous UB view");
        auto vecTy = vectorTypeFor(tensorTy);
        auto zero = builder.create<arith::ConstantIndexOp>(at, 0);
        replacement = builder.create<VFLoadOp>(at, vecTy, base, zero).getResult(0);
      }
    } else if (auto load = dyn_cast<tile::VLoadMaskOp>(op)) {
      Value base = op->getOperand(0);
      Value mask = values.lookupOrNull(op->getOperand(1));
      if (!supportedBuffer(base, true)) return fail("vload_mask requires a contiguous UB view");
      auto tensorTy = cast<RankedTensorType>(load.getResult().getType());
      auto vecTy = vectorTypeFor(tensorTy);
      if (!mask || mask.getType() != VectorType::get(tensorTy.getShape(), builder.getI1Type()))
        return fail("vload_mask requires a scope-local predicate tensor");
      auto zero = builder.create<arith::ConstantIndexOp>(at, 0);
      Value loaded = builder.create<VFLoadOp>(at, vecTy, base, zero).getResult(0);
      replacement = builder.create<VFSelectOp>(at, vecTy, mask, loaded,
                                               zeroVector(builder, at, vecTy));
    } else if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
                   arith::MaximumFOp, arith::MaxNumFOp, arith::MinimumFOp,
                   arith::MinNumFOp, arith::AddIOp, arith::SubIOp,
                   arith::MulIOp, arith::DivSIOp, arith::DivUIOp,
                   arith::AndIOp, arith::OrIOp, arith::XOrIOp,
                   arith::MaxSIOp, arith::MaxUIOp, arith::MinSIOp,
                   arith::MinUIOp>(op)) {
      Value lhs = resolveTile(builder, values, op->getOperand(0), at);
      Value rhs = resolveTile(builder, values, op->getOperand(1), at);
      if (!lhs || !rhs || lhs.getType() != rhs.getType())
        return fail("expected two same-typed scope-local vector tiles");
      auto vecTy = cast<VectorType>(lhs.getType());
      auto mask = allTrue(builder, at, vecTy.getDimSize(0));
      if (isa<arith::AddFOp, arith::AddIOp>(op)) {
        replacement = builder.create<VFAddOp>(at, vecTy, lhs, rhs, mask);
      } else if (isa<arith::SubFOp, arith::SubIOp>(op)) {
        replacement = builder.create<VFSubOp>(at, vecTy, lhs, rhs, mask);
      } else if (isa<arith::MulFOp, arith::MulIOp>(op)) {
        replacement = builder.create<VFMulOp>(at, vecTy, lhs, rhs, mask);
      } else if (isa<arith::DivFOp, arith::DivSIOp, arith::DivUIOp>(op)) {
        // AVE_VFDivOp admits only I16/I32/I64/F16/F32 lanes.
        auto elem = vecTy.getElementType();
        if (!(elem.isF16() || elem.isF32() || elem.isInteger(16) ||
              elem.isInteger(32) || elem.isInteger(64)))
          return fail("SIMD division requires i16/i32/i64/f16/f32 lanes");
        auto div = builder.create<VFDivOp>(at, vecTy, lhs, rhs, mask);
        if (isa<arith::DivUIOp>(op)) div.setCast(hivm::TypeFn::cast_unsigned);
        replacement = div;
      } else if (isa<arith::AndIOp>(op)) {
        replacement = builder.create<VFAndOp>(at, vecTy, lhs, rhs, mask);
      } else if (isa<arith::OrIOp>(op)) {
        replacement = builder.create<VFOrOp>(at, vecTy, lhs, rhs, mask);
      } else if (isa<arith::XOrIOp>(op)) {
        replacement = builder.create<VFXorOp>(at, vecTy, lhs, rhs, mask);
      } else if (isa<arith::MaximumFOp, arith::MinimumFOp>(op)) {
        // vmax/vmin follow the NaN-suppressing maxNum/minNum contract; the
        // IEEE propagate-NaN forms have no AVE equivalent here.
        return fail("maximumf/minimumf (propagate_nan=ALL) is unsupported in a SIMD scope");
      } else if (isa<arith::MaxNumFOp, arith::MaxSIOp>(op)) {
        replacement = builder.create<VFMaxOp>(at, vecTy, lhs, rhs, mask);
      } else if (isa<arith::MaxUIOp>(op)) {
        replacement = builder.create<VMaxUIOp>(at, vecTy, lhs, rhs, mask);
      } else if (isa<arith::MinNumFOp, arith::MinSIOp>(op)) {
        replacement = builder.create<VFMinOp>(at, vecTy, lhs, rhs, mask);
      } else {
        replacement = builder.create<VMinUIOp>(at, vecTy, lhs, rhs, mask);
      }
    } else if (isa<arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp>(op)) {
      Value lhs = resolveTile(builder, values, op->getOperand(0), at);
      Value rhs = resolveTile(builder, values, op->getOperand(1), at);
      if (!lhs || !rhs || lhs.getType() != rhs.getType())
        return fail("expected two same-typed scope-local integer tiles");
      auto vecTy = cast<VectorType>(lhs.getType());
      auto mask = allTrue(builder, at, vecTy.getDimSize(0));
      bool sign = isa<arith::ShRSIOp>(op);
      Value signValue = builder.create<arith::ConstantOp>(at, builder.getBoolAttr(sign));
      if (isa<arith::ShLIOp>(op))
        replacement = builder.create<VFShlOp>(at, vecTy, lhs, rhs, mask, signValue);
      else
        replacement = builder.create<VFShrOp>(at, vecTy, lhs, rhs, mask, signValue);
    } else if (isa<arith::NegFOp, math::AbsFOp, math::SqrtOp>(op)) {
      Value x = resolveTile(builder, values, op->getOperand(0), at);
      if (!x || !isa<VectorType>(x.getType()))
        return fail("expected a scope-local vector tile");
      auto vecTy = cast<VectorType>(x.getType());
      auto mask = allTrue(builder, at, vecTy.getDimSize(0));
      if (isa<arith::NegFOp>(op)) {
        replacement = builder.create<VFNegOp>(at, vecTy, x, mask);
      } else if (isa<math::AbsFOp>(op)) {
        replacement = builder.create<VFAbsOp>(at, vecTy, x, mask);
      } else {
        if (!vecTy.getElementType().isF16() && !vecTy.getElementType().isF32())
          return fail("sqrt requires an f16/f32 vector");
        replacement = builder.create<VFSqrtOp>(at, vecTy, x, mask);
      }
    } else if (auto cmpf = dyn_cast<arith::CmpFOp>(op)) {
      Value lhs = resolveTile(builder, values, cmpf.getLhs(), at);
      Value rhs = resolveTile(builder, values, cmpf.getRhs(), at);
      auto cmp = mapCmpFPredicate(cmpf.getPredicate());
      if (!lhs || !rhs || !cmp || lhs.getType() != rhs.getType())
        return fail("expected two same-typed scope-local float tiles");
      auto vecTy = cast<VectorType>(lhs.getType());
      auto maskTy = VectorType::get(vecTy.getShape(), builder.getI1Type());
      auto mask = allTrue(builder, at, vecTy.getDimSize(0));
      replacement = builder.create<VFCmpOp>(at, maskTy, CmpTypeAttr::get(ctx, *cmp),
                                            lhs, rhs, mask);
    } else if (auto cmpi = dyn_cast<arith::CmpIOp>(op)) {
      Value lhs = resolveTile(builder, values, cmpi.getLhs(), at);
      Value rhs = resolveTile(builder, values, cmpi.getRhs(), at);
      auto cmp = mapCmpIPredicate(cmpi.getPredicate());
      if (!lhs || !rhs || !cmp || lhs.getType() != rhs.getType())
        return fail("expected two same-typed scope-local integer tiles");
      auto vecTy = cast<VectorType>(lhs.getType());
      auto maskTy = VectorType::get(vecTy.getShape(), builder.getI1Type());
      auto mask = allTrue(builder, at, vecTy.getDimSize(0));
      replacement = builder.create<VFCmpOp>(at, maskTy, CmpTypeAttr::get(ctx, *cmp),
                                            lhs, rhs, mask);
    } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      Value cond = values.lookupOrNull(sel.getCondition());
      Value t = resolveTile(builder, values, sel.getTrueValue(), at);
      Value f = resolveTile(builder, values, sel.getFalseValue(), at);
      if (!cond || !t || !f || t.getType() != f.getType() ||
          !isa<VectorType>(t.getType()))
        return fail("select requires a scope-local predicate and two vector tiles");
      replacement = builder.create<VFSelectOp>(at, t.getType(), cond, t, f);
    } else if (auto trunc = dyn_cast<arith::TruncFOp>(op)) {
      Value x = resolveTile(builder, values, trunc.getIn(), at);
      auto ty = dyn_cast<RankedTensorType>(trunc.getType());
      if (!x || !ty || !ty.getElementType().isBF16() || trunc.getRoundingmodeAttr())
        return fail("SIMD narrowing requires default RTNE FP32 to BF16");
      auto vecTy = cast<VectorType>(x.getType());
      auto bf16Ty = VectorType::get(vecTy.getShape(), builder.getBF16Type());
      auto mask = allTrue(builder, at, vecTy.getDimSize(0));
      replacement = builder.create<VFTruncFOp>(at, bf16Ty, x, mask,
          hivm::RoundModeAttr::get(ctx, hivm::RoundMode::RINT), builder.getBoolAttr(false),
          VCVT_PartTypeAttr::get(ctx, VCVT_PartType::PART_EVEN), VCVT_ModeTypeAttr{});
    } else if (dyn_cast<tile::VStoreOp>(op)) {
      Value base = op->getOperand(0), x = resolveTile(builder, values, op->getOperand(1), at);
      if (cast<MemRefType>(base.getType()).getElementType().isInteger(1)) {
        // tle.vstore on an i1 buffer is a packed-predicate store (pst).
        if (!isPredicateBuffer(base))
          return fail("predicate vstore requires a whole rank-one i1 UB buffer");
        if (!x || !isa<VectorType>(x.getType()) ||
            !cast<VectorType>(x.getType()).getElementType().isInteger(1))
          return fail("predicate vstore requires a scope-local predicate tensor");
        auto vecTy = cast<VectorType>(x.getType());
        auto dens = predicateDensity(vecTy.getDimSize(0));
        if (!dens)
          return fail("predicate vstore requires 64, 128 or 256 lanes");
        auto zero = builder.create<arith::ConstantIndexOp>(at, 0);
        auto mask = allTrue(builder, at, vecTy.getDimSize(0));
        auto st = builder.create<VFMaskedStoreOp>(
            at, StoreDistAttr::get(ctx, StoreDist::NORM_B8), base,
            ValueRange{zero}, mask, x);
        st->setAttr("functionType", FunctionDistTypeAttr::get(ctx, *dens));
      } else {
        if (!supportedBuffer(base, false) || !x || !isa<VectorType>(x.getType()) ||
            cast<MemRefType>(base.getType()).getElementType() !=
                cast<VectorType>(x.getType()).getElementType())
          return fail("vstore requires a matching contiguous UB view");
        auto vecTy = cast<VectorType>(x.getType());
        auto mask = allTrue(builder, at, vecTy.getDimSize(0));
        auto zero = builder.create<arith::ConstantIndexOp>(at, 0);
        auto st = builder.create<VFMaskedStoreOp>(at, base, zero, mask, x);
        if (vecTy.getElementType().isBF16() && vecTy.getDimSize(0) == 64)
          st->setAttr("functionType", FunctionDistTypeAttr::get(ctx, FunctionDistType::PK));
      }
    } else if (dyn_cast<tile::VStoreMaskOp>(op)) {
      Value base = op->getOperand(0), x = resolveTile(builder, values, op->getOperand(1), at);
      Value mask = values.lookupOrNull(op->getOperand(2));
      if (!supportedBuffer(base, false) || !x || !mask || !isa<VectorType>(x.getType()) ||
          cast<MemRefType>(base.getType()).getElementType() !=
              cast<VectorType>(x.getType()).getElementType())
        return fail("vstore_mask requires a matching contiguous UB view and predicate");
      auto vecTy = cast<VectorType>(x.getType());
      auto zero = builder.create<arith::ConstantIndexOp>(at, 0);
      auto op = builder.create<VFMaskedStoreOp>(at, base, zero, mask, x);
      if (vecTy.getElementType().isBF16() && vecTy.getDimSize(0) == 64)
        op->setAttr("functionType", FunctionDistTypeAttr::get(ctx, FunctionDistType::PK));
    } else if (auto intlv = dyn_cast<tile::VIntlvOp>(op)) {
      Value lhs = resolveTile(builder, values, intlv.getLhs(), at);
      Value rhs = resolveTile(builder, values, intlv.getRhs(), at);
      if (!lhs || !rhs || lhs.getType() != rhs.getType())
        return fail("vintlv requires two same-typed scope-local tiles");
      auto ty = lhs.getType();
      auto ave = builder.create<VFInterleaveOp>(at, ty, ty, lhs, rhs,
                                                Layout_Change::SPARSE);
      values.map(intlv.getResult(0), ave.getResult(0));
      values.map(intlv.getResult(1), ave.getResult(1));
      erase.push_back(op);
      return WalkResult::advance();
    } else if (auto dintlv = dyn_cast<tile::VDeIntlvOp>(op)) {
      Value lhs = resolveTile(builder, values, dintlv.getLhs(), at);
      Value rhs = resolveTile(builder, values, dintlv.getRhs(), at);
      if (!lhs || !rhs || lhs.getType() != rhs.getType())
        return fail("vdintlv requires two same-typed scope-local tiles");
      auto ty = lhs.getType();
      auto ave = builder.create<VFDeInterleaveOp>(at, ty, ty, lhs, rhs,
                                                  Layout_Change::SPARSE);
      values.map(dintlv.getResult(0), ave.getResult(0));
      values.map(dintlv.getResult(1), ave.getResult(1));
      erase.push_back(op);
      return WalkResult::advance();
    } else if (isa<tile::SimdYieldOp>(op)) {
      builder.create<scope::ReturnOp>(at, ValueRange{});
    } else {
      return fail("unsupported operation in SIMD scope on Ascend 950");
    }
    if (replacement) values.map(op->getResult(0), replacement);
    erase.push_back(op);
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) { vf.erase(); return failure(); }
  for (Operation *op : llvm::reverse(erase)) op->erase();
  src.erase();
  return success();
}
} // namespace

LogicalResult lowerTileSimdScopes(ModuleOp module) {
  SmallVector<tile::SimdScopeOp> scopes;
  module.walk([&](tile::SimdScopeOp scope) { scopes.push_back(scope); });
  for (auto scope : scopes) if (failed(lowerScope(scope))) return failure();
  return success();
}
} // namespace mlir::triton
