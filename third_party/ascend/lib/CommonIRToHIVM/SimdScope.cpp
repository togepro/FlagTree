// Lower an explicit tile SIMD region before tensor bufferization. Logical
// tensors live in the frontend; only the target region contains vectors.
//
// The region is a plain `scope.scope` marked (tcore_type=VECTOR,
// vf_mode=SIMD) by the frontend (`with tle.scope.simd():`), not a dedicated op:
// one scope op, one attribute pair, one code path shared with cube/vector
// scopes. This pass finds it by that pair, marks it for outlining as a vector
// function, and rewrites the whitelisted tensor chain in place:
//
//   tile.vload  -> vector.transfer_read   (UB -> register)
//   arith.*     -> the same op on vectors (register -> register)
//   tile.vstore -> vector.transfer_write  (register -> UB)
//
// Everything after that is the shared AVE pipeline: convert-vector-to-hivmave
// turns the transfer ops into ave.hir.vload/masked_store and classifies the
// distribution, analyze-vector-layout + ave-normalize-ops materialise it, and
// convert-hivmave-to-ave-intrin emits the hardware instructions. This pass
// therefore never builds an AVE op itself, except the one thing the generic
// pipeline cannot infer: the VST->VLD memory barrier.
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"

namespace mlir::triton {
namespace {
using namespace mlir::hivmave;

/// Total bits of one SIMD vector register (hivm::util::VL_BITS).
constexpr int64_t kVectorRegisterBits = 2048;

/// True when `op` is a scope.scope carrying the frontend's SIMD marker.
static bool isSimdScope(scope::ScopeOp op) {
  auto mode = op->getAttrOfType<hivm::VFModeAttr>("hivm.vf_mode");
  return mode && mode.getValue() == hivm::VFMode::SIMD;
}

/// The register type for a logical tile: one flat vector, lanes in tile order.
static VectorType toRegisterType(RankedTensorType tensor) {
  return VectorType::get({tensor.getNumElements()}, tensor.getElementType());
}

/// Ops that are elementwise in the register and lower through
/// convert-arith-to-hivmave. Anything else is rejected rather than silently
/// miscompiled.
static bool isRegisterElementwise(Operation *op) {
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::MaximumFOp, arith::MinimumFOp, arith::NegFOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::ExtFOp, arith::TruncFOp,
             arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::SIToFPOp,
             arith::FPToSIOp, arith::FPToUIOp, arith::UIToFPOp, arith::SelectOp,
             arith::CmpFOp, arith::CmpIOp>(op) ||
         // Exactly the math ops ArithToHIVMAVE turns into a register op.
         isa<math::SqrtOp, math::RsqrtOp, math::ExpOp, math::LogOp, math::AbsFOp,
             math::AbsIOp, math::RoundOp, math::FmaOp>(op);
}

/// Follow subviews/casts back to the buffer a register access really touches, so
/// two accesses to different slices of one allocation are seen as aliasing.
static Value getRootBuffer(Value memref) {
  Value current = memref;
  while (Operation *def = current.getDefiningOp()) {
    if (auto subview = dyn_cast<memref::SubViewOp>(def))
      current = subview.getSource();
    else if (auto cast = dyn_cast<memref::CastOp>(def))
      current = cast.getSource();
    else if (auto reinterpret = dyn_cast<memref::ReinterpretCastOp>(def))
      current = reinterpret.getSource();
    else if (auto view = dyn_cast<memref::ViewOp>(def))
      current = view.getSource();
    else
      break;
  }
  return current;
}

/// A tile the register boundary can read or write: a static, rank-one UB view.
static LogicalResult checkTile(Operation *op, Value tile) {
  auto memref = dyn_cast<MemRefType>(tile.getType());
  if (!memref)
    return op->emitOpError("expects a memref tile; the buffer was not materialised");
  if (memref.getRank() != 1 || !memref.hasStaticShape())
    return op->emitOpError("expects a static rank-one tile (M1); rank>1 tiles "
                           "arrive with the strided-store work");
  auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(memref.getMemorySpace());
  if (!space || space.getAddressSpace() != hivm::AddressSpace::UB)
    return op->emitOpError("expects a UB tile");
  int64_t bits = memref.getDimSize(0) * memref.getElementTypeBitWidth();
  if (bits > kVectorRegisterBits)
    return op->emitOpError() << "tile is " << bits << " bits, but one SIMD "
                             << "register holds " << kVectorRegisterBits;
  return success();
}

/// Mark the scope for outlining as a SIMD vector function.
static void markVectorFunction(scope::ScopeOp vf) {
  auto *ctx = vf.getContext();
  vf->setAttr("outline", UnitAttr::get(ctx));
  vf->setAttr("no_inline", UnitAttr::get(ctx));
  vf->setAttr("vector_mode", StringAttr::get(ctx, "vec"));
  vf->setAttr("hivm.vector_function", UnitAttr::get(ctx));
  vf->setAttr("hivm.func_core_type",
              hivm::TFuncCoreTypeAttr::get(ctx, hivm::TFuncCoreType::AIV));
  vf->setAttr("hivm.tcore_type",
              hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::VECTOR));
  vf->setAttr("hivm.vf_mode", hivm::VFModeAttr::get(ctx, hivm::VFMode::SIMD));
}

/// A vector-store followed by a vector-load of the same buffer needs an explicit
/// barrier: the vector pipe does not order UB traffic for us. `ave-process-membar`
/// only lowers barriers, it does not discover them, and a TLE user has no
/// vocabulary for VST_VLD, so the pass inserts it.
static void insertStoreLoadBarriers(Block &block, OpBuilder &builder) {
  struct Access {
    Operation *op;
    Value root;
    bool isWrite;
  };
  SmallVector<Access> accesses;
  for (Operation &op : block) {
    if (auto write = dyn_cast<vector::TransferWriteOp>(op))
      accesses.push_back({&op, getRootBuffer(write.getBase()), true});
    else if (auto read = dyn_cast<vector::TransferReadOp>(op))
      accesses.push_back({&op, getRootBuffer(read.getBase()), false});
  }
  for (size_t index = 0; index < accesses.size(); ++index) {
    const Access &access = accesses[index];
    if (access.isWrite)
      continue;
    bool aliased = false;
    for (size_t prev = 0; prev < index && !aliased; ++prev)
      aliased = accesses[prev].isWrite && accesses[prev].root == access.root;
    if (!aliased)
      continue;
    builder.setInsertionPoint(access.op);
    auto kind = builder.create<arith::ConstantOp>(
        access.op->getLoc(), builder.getI32Type(),
        builder.getI32IntegerAttr(1 /* VST_VLD */));
    builder.create<VFMemBarOp>(access.op->getLoc(), kind);
  }
}

/// A logical tensor constant becomes a register constant. It is materialised
/// inside the region even when the inliner hoisted it to the function entry,
/// which is what makes a scalar-literal broadcast (`x * 2.0`) a live-in.
static Value materializeRegisterConstant(OpBuilder &builder, Location loc,
                                         arith::ConstantOp constant) {
  auto tensor = dyn_cast<RankedTensorType>(constant.getType());
  if (!tensor)
    return Value();
  auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
  if (!dense)
    return Value();
  VectorType regType = toRegisterType(tensor);
  auto values = llvm::to_vector(dense.getValues<Attribute>());
  return builder.create<arith::ConstantOp>(
      loc, regType, DenseElementsAttr::get(regType, values));
}

/// Rewrite a sequence of tensor ops into register ops, in order.
///
/// `insertBeforeEachOp` is for the entry block, where the originals stay in place
/// and are erased by the caller; a rebuilt loop body appends instead.
static LogicalResult rewriteSequence(OpBuilder &builder,
                                     ArrayRef<Operation *> ops,
                                     IRMapping &registers,
                                     bool insertBeforeEachOp);

/// Rewrite an `scf.for` whose `iter_args` may be registers.
///
/// The loop is rebuilt rather than mutated: the iter_arg and result types change,
/// so the region has to be re-created. The body is rewritten by the same sequence
/// logic, one level down, with loop-local names bound in a copy of the map so
/// that live-ins stay visible and loop-locals do not leak out.
static LogicalResult lowerFor(OpBuilder &builder, scf::ForOp forOp,
                              IRMapping &registers) {
  SmallVector<Value> inits;
  for (Value init : forOp.getInitArgs()) {
    if (isa<RankedTensorType>(init.getType())) {
      Value mapped = registers.lookupOrNull(init);
      if (!mapped)
        return forOp.emitOpError()
               << "loop-carried tensor is not register-resident; bring it in "
                  "with tle.vload";
      inits.push_back(mapped);
    } else {
      inits.push_back(init);
    }
  }

  bool ok = true;
  auto newFor = builder.create<scf::ForOp>(
      forOp.getLoc(), forOp.getLowerBound(), forOp.getUpperBound(),
      forOp.getStep(), inits,
      [&](OpBuilder &bodyBuilder, Location, Value inductionVar,
          ValueRange iterArgs) {
        IRMapping inner = registers;
        inner.map(forOp.getInductionVar(), inductionVar);
        for (auto [oldArg, newArg] :
             llvm::zip(forOp.getRegionIterArgs(), iterArgs))
          inner.map(oldArg, newArg);

        SmallVector<Operation *> bodyOps;
        for (Operation &bodyOp : forOp.getBody()->without_terminator())
          bodyOps.push_back(&bodyOp);
        bodyBuilder.setInsertionPointToEnd(bodyBuilder.getBlock());
        if (failed(rewriteSequence(bodyBuilder, bodyOps, inner,
                                   /*insertBeforeEachOp=*/false))) {
          ok = false;
          return;
        }
        insertStoreLoadBarriers(*bodyBuilder.getBlock(), bodyBuilder);
        bodyBuilder.setInsertionPointToEnd(bodyBuilder.getBlock());

        auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        SmallVector<Value> yields;
        for (Value operand : yield.getResults()) {
          if (!isa<RankedTensorType>(operand.getType())) {
            yields.push_back(operand);
            continue;
          }
          Value mapped = inner.lookupOrNull(operand);
          if (!mapped) {
            yield.emitOpError("yields a tensor that is not register-resident");
            ok = false;
            return;
          }
          yields.push_back(mapped);
        }
        bodyBuilder.create<scf::YieldOp>(yield.getLoc(), yields);
      });
  if (!ok)
    return failure();
  for (auto [from, to] : llvm::zip(forOp.getResults(), newFor.getResults()))
    registers.map(from, to);
  return success();
}

static LogicalResult rewriteSequence(OpBuilder &builder,
                                     ArrayRef<Operation *> ops,
                                     IRMapping &registers,
                                     bool insertBeforeEachOp) {
  for (Operation *op : ops) {
    if (isa<scope::ReturnOp, scf::YieldOp>(op))
      continue;
    if (insertBeforeEachOp)
      builder.setInsertionPoint(op);
    Location loc = op->getLoc();

    // Ops that carry no tensor value are left alone: address arithmetic, views
    // and scalar constants. `tile.vstore` is the one no-result op we rewrite.
    bool hasTensorResult = llvm::any_of(op->getResultTypes(), [](Type type) {
      return isa<RankedTensorType>(type);
    });
    if (!hasTensorResult && !isa<tile::VStoreOp>(op)) {
      if (isa<memref::SubViewOp, memref::CastOp, memref::ReinterpretCastOp,
              arith::ConstantOp, arith::IndexCastOp, arith::AddIOp,
              arith::MulIOp, arith::SubIOp, arith::DivUIOp, arith::RemUIOp>(op))
        continue;
      return op->emitOpError("unsupported operation in a SIMD scope: it produces "
                             "no tensor and is not address arithmetic");
    }

    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      if (failed(lowerFor(builder, forOp, registers)))
        return failure();
      continue;
    }

    if (auto load = dyn_cast<tile::VLoadOp>(op)) {
      // The buffer operand is already a memref here (TileAllocToMemRef ran
      // earlier), so the ODS accessor, which casts to BufType, must not be used.
      Value tile = op->getOperand(0);
      if (failed(checkTile(op, tile)))
        return failure();
      auto tensor = dyn_cast<RankedTensorType>(load.getResult().getType());
      if (!tensor)
        return op->emitOpError("expects a ranked tensor result");
      VectorType regType = toRegisterType(tensor);
      Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
      Value padding = builder.create<arith::ConstantOp>(
          loc, builder.getZeroAttr(tensor.getElementType()));
      static const bool kInBounds[] = {true};
      auto read = builder.create<vector::TransferReadOp>(
          loc, regType, tile, ValueRange{zero}, padding,
          ArrayRef<bool>(kInBounds, 1));
      // The hint is carried for dumps; honouring it needs an AVE-side rewrite
      // because the vector dialect has no distribution attribute.
      if (auto dist = load.getDistAttr())
        read->setAttr("tile.dist", dist);
      registers.map(load.getResult(), read.getResult());
      continue;
    }

    if (auto store = dyn_cast<tile::VStoreOp>(op)) {
      // See VLoadOp: the destination is a memref by now, not a BufType.
      Value tile = op->getOperand(0);
      if (failed(checkTile(op, tile)))
        return failure();
      Value value = registers.lookupOrNull(store.getValue());
      if (!value)
        return op->emitOpError("stores a value that is not register-resident; "
                               "bring it in with tle.vload");
      Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
      static const bool kInBounds[] = {true};
      auto write = builder.create<vector::TransferWriteOp>(
          loc, value, tile, ValueRange{zero}, ArrayRef<bool>(kInBounds, 1));
      if (auto dist = store.getDistAttr())
        write->setAttr("tile.dist", dist);
      continue;
    }

    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      // A tensor constant inside the region is a splat of register lanes.
      if (!isa<RankedTensorType>(constant.getType()))
        continue; // scalar/index constant, leave it
      Value materialized = materializeRegisterConstant(builder, loc, constant);
      if (!materialized)
        return op->emitOpError("expects a dense tensor constant");
      registers.map(constant.getResult(), materialized);
      continue;
    }

    if (!isRegisterElementwise(op))
      return op->emitOpError("unsupported operation in a SIMD scope");

    SmallVector<Value> operands;
    operands.reserve(op->getNumOperands());
    for (Value operand : op->getOperands()) {
      if (isa<RankedTensorType>(operand.getType())) {
        Value mapped = registers.lookupOrNull(operand);
        if (!mapped) {
          // A hoisted tensor constant is a legal live-in: it costs nothing to
          // rebuild in the register.
          if (auto constant = operand.getDefiningOp<arith::ConstantOp>()) {
            mapped = materializeRegisterConstant(builder, loc, constant);
            if (mapped)
              registers.map(operand, mapped);
          }
        }
        if (!mapped)
          return op->emitOpError()
                 << "operates on a tensor defined outside the SIMD region; bring "
                    "it in with tle.vload (operand defined by '"
                 << operand.getDefiningOp()->getName() << "')";
        operands.push_back(mapped);
      } else {
        operands.push_back(operand);
      }
    }
    Operation *clone = op->clone();
    clone->setOperands(operands);
    for (Value result : clone->getResults()) {
      if (auto tensor = dyn_cast<RankedTensorType>(result.getType()))
        result.setType(toRegisterType(tensor));
    }
    builder.insert(clone);
    for (auto [from, to] : llvm::zip(op->getResults(), clone->getResults()))
      registers.map(from, to);
  }
  return success();
}

/// Rewrite the region in place: tensor ops become vector ops, the two boundary
/// ops become transfer ops.
static LogicalResult lowerBody(scope::ScopeOp vf) {
  Block &block = vf.getRegion().front();
  IRMapping registers; // logical tensor -> register vector
  SmallVector<Operation *> original;
  for (Operation &op : block)
    original.push_back(&op);

  OpBuilder builder(&block, block.begin());
  if (failed(rewriteSequence(builder, original, registers,
                             /*insertBeforeEachOp=*/true)))
    return failure();

  for (Operation *op : llvm::reverse(original))
    if (!isa<scope::ReturnOp>(op))
      op->erase();

  insertStoreLoadBarriers(block, builder);
  return success();
}

static LogicalResult lowerScope(scope::ScopeOp vf) {
  // Registers do not escape: the region must not yield values. The frontend
  // already rejects this; keep it as a hard invariant.
  if (vf.getNumResults() != 0)
    return vf.emitError("a SIMD scope cannot yield values; "
                        "write them out with tle.vstore");
  if (failed(lowerBody(vf)))
    return failure();
  markVectorFunction(vf);
  return success();
}
} // namespace

LogicalResult lowerTileSimdScopes(ModuleOp module) {
  SmallVector<scope::ScopeOp> scopes;
  module.walk([&](scope::ScopeOp scope) {
    if (isSimdScope(scope))
      scopes.push_back(scope);
  });
  for (auto scope : scopes)
    if (failed(lowerScope(scope)))
      return failure();
  return success();
}
} // namespace mlir::triton
