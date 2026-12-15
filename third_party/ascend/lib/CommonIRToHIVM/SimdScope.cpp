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
#include "mlir/IR/SymbolTable.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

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
/// Arithmetic happens on this flat form, whatever the tile's rank.
static VectorType toRegisterType(RankedTensorType tensor) {
  return VectorType::get({tensor.getNumElements()}, tensor.getElementType());
}

/// A vector with the tile's own shape, for the transfer ops. They require the
/// vector rank to be no greater than the memref's, and the strided-store
/// detection keys on the shape, so the boundary keeps the tile's rank and
/// shape-casts to the flat register form for the arithmetic.
static VectorType toTileVectorType(MemRefType memref) {
  return VectorType::get(memref.getShape(), memref.getElementType());
}

/// Ops that are elementwise in the register and lower through
/// convert-arith-to-hivmave. Anything else is rejected rather than silently
/// miscompiled.
static bool isRegisterElementwise(Operation *op) {
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::MaximumFOp, arith::MinimumFOp, arith::NegFOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::DivUIOp, arith::RemSIOp, arith::RemUIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
             arith::ShRSIOp, arith::ExtFOp, arith::TruncFOp,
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


/// A contiguous load reads a whole register even when the tile is narrower: the
/// backend coerces the vector to VL_BITS / elemBits lanes before emitting `vlds`,
/// and a load has no predicate to gate the extra bytes. A sub-register tile is
/// therefore only safe when one whole register is readable behind its base. That
/// is provable when the tile offset and the root allocation are static; a dynamic
/// offset stays a documented contract (rule V4b).
static LogicalResult checkRegisterReadable(Operation *op, Value tile,
                                           MemRefType tileType) {
  int64_t tileBits = tileType.getNumElements() * tileType.getElementTypeBitWidth();
  if (tileBits >= kVectorRegisterBits)
    return success();
  SmallVector<int64_t> tileStrides;
  int64_t tileOffset = 0;
  if (failed(tileType.getStridesAndOffset(tileStrides, tileOffset)) ||
      ShapedType::isDynamic(tileOffset) || tileOffset < 0)
    return success();
  Value root = getRootBuffer(tile);
  auto rootType = dyn_cast<MemRefType>(root.getType());
  if (!rootType || !rootType.hasStaticShape())
    return success();
  SmallVector<int64_t> rootStrides;
  int64_t rootOffset = 0;
  if (failed(rootType.getStridesAndOffset(rootStrides, rootOffset)) ||
      rootOffset != 0)
    return success();
  int64_t remainingBits =
      (rootType.getNumElements() - tileOffset) * tileType.getElementTypeBitWidth();
  if (remainingBits >= kVectorRegisterBits)
    return success();
  return op->emitOpError()
         << "reads a whole " << kVectorRegisterBits << "-bit register from a "
         << tileBits << "-bit tile, but only " << remainingBits
         << " readable bits remain behind its base in the "
         << rootType.getNumElements()
         << "-element allocation; pad the UB buffer to at least "
         << (kVectorRegisterBits / 8) << " bytes";
}

/// A tile the register boundary can read or write: a static UB view whose extent
/// fits one register. Any rank is allowed; a rank-2 tile is what makes a
/// block-strided store (`vsstb`) expressible downstream.
static FailureOr<MemRefType> getTileType(Operation *op, Value tile) {
  auto memref = dyn_cast<MemRefType>(tile.getType());
  if (!memref) {
    op->emitOpError("expects a memref tile; the buffer was not materialised");
    return failure();
  }
  if (!memref.hasStaticShape()) {
    op->emitOpError("expects a static tile");
    return failure();
  }
  auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(memref.getMemorySpace());
  if (!space || space.getAddressSpace() != hivm::AddressSpace::UB) {
    op->emitOpError("expects a UB tile");
    return failure();
  }
  int64_t bits = memref.getNumElements() * memref.getElementTypeBitWidth();
  if (bits > kVectorRegisterBits) {
    op->emitOpError() << "tile is " << bits << " bits, but one SIMD register "
                      << "holds " << kVectorRegisterBits;
    return failure();
  }
  return memref;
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

/// The register combining kind for a reduction's combiner op, or nothing.
static std::optional<vector::CombiningKind> getCombiningKind(Operation *combiner) {
  if (isa<arith::AddFOp, arith::AddIOp>(combiner))
    return vector::CombiningKind::ADD;
  if (isa<arith::MulFOp, arith::MulIOp>(combiner))
    return vector::CombiningKind::MUL;
  if (isa<arith::MaxNumFOp>(combiner))
    return vector::CombiningKind::MAXNUMF;
  if (isa<arith::MinNumFOp>(combiner))
    return vector::CombiningKind::MINNUMF;
  if (isa<arith::MaximumFOp>(combiner))
    return vector::CombiningKind::MAXIMUMF;
  if (isa<arith::MinimumFOp>(combiner))
    return vector::CombiningKind::MINIMUMF;
  if (isa<arith::MaxSIOp>(combiner))
    return vector::CombiningKind::MAXSI;
  if (isa<arith::MaxUIOp>(combiner))
    return vector::CombiningKind::MAXUI;
  if (isa<arith::MinSIOp>(combiner))
    return vector::CombiningKind::MINSI;
  if (isa<arith::MinUIOp>(combiner))
    return vector::CombiningKind::MINUI;
  if (isa<arith::AndIOp>(combiner))
    return vector::CombiningKind::AND;
  if (isa<arith::OrIOp>(combiner))
    return vector::CombiningKind::OR;
  if (isa<arith::XOrIOp>(combiner))
    return vector::CombiningKind::XOR;
  return std::nullopt;
}

/// Inline the calls the frontend leaves inside the region.
///
/// `tl.max`/`tl.sum`/... are `@triton.jit` helpers, so a reduction arrives as a
/// call to an outlined `tt.func`, and the combining op sits inside the resulting
/// `tt.reduce` region as a second call. MLIR's inliner does not rewrite calls
/// inside a nested region here, so the region is inlined by hand until no call is
/// left; the reduce is then visible.
///
/// The helpers are straight-line: Triton's standard library adds a second,
/// unreachable block (`ub.poison`) after the real body, which is allowed, but a
/// callee with real control flow is refused rather than spliced unsoundly.
static LogicalResult inlineCallSite(triton::CallOp call) {
  auto callee = dyn_cast_or_null<triton::FuncOp>(
      SymbolTable::lookupNearestSymbolFrom(call, call.getCalleeAttr()));
  if (!callee)
    return call.emitOpError("callee is not a tt.func");
  Region &body = callee.getBody();
  Block &entry = body.front();
  for (Block &block : llvm::drop_begin(body))
    if (!block.hasNoPredecessors())
      return call.emitOpError("cannot inline a callee with control flow");
  auto ret = dyn_cast<triton::ReturnOp>(entry.getTerminator());
  if (!ret || ret.getNumOperands() != call.getNumResults())
    return call.emitOpError("callee does not return the call's results");

  IRMapping mapping;
  for (auto [argument, operand] :
       llvm::zip(entry.getArguments(), call.getOperands()))
    mapping.map(argument, operand);
  OpBuilder builder(call);
  for (Operation &op : entry.without_terminator())
    builder.clone(op, mapping);
  for (auto [from, to] : llvm::zip(ret.getOperands(), call.getResults()))
    to.replaceAllUsesWith(mapping.lookupOrDefault(from));
  call.erase();
  return success();
}

static LogicalResult inlineCallsInScope(scope::ScopeOp vf) {
  while (true) {
    SmallVector<triton::CallOp> calls;
    vf.walk([&](triton::CallOp call) { calls.push_back(call); });
    if (calls.empty())
      return success();
    for (triton::CallOp call : calls)
      if (failed(inlineCallSite(call)))
        return failure();
  }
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
  // Only the ops we actually replaced are erased. Address arithmetic and views
  // that a rewritten op still consumes must survive.
  SmallVector<Operation *> replaced;
  for (Operation *op : ops) {
    if (isa<scope::ReturnOp, scf::YieldOp>(op))
      continue;
    if (insertBeforeEachOp)
      builder.setInsertionPoint(op);
    Location loc = op->getLoc();

    // Ops that carry no tensor value are left alone: address arithmetic, views
    // and scalar constants. A store has no result and a reduction produces a
    // scalar; both are rewritten below, so they are not "left alone".
    bool hasTensorResult = llvm::any_of(op->getResultTypes(), [](Type type) {
      return isa<RankedTensorType>(type);
    });
    if (!hasTensorResult && !isa<tile::VStoreOp, triton::ReduceOp>(op)) {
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
      replaced.push_back(op);
      continue;
    }

    if (auto load = dyn_cast<tile::VLoadOp>(op)) {
      // The buffer operand is already a memref here (TileAllocToMemRef ran
      // earlier), so the ODS accessor, which casts to BufType, must not be used.
      Value tile = op->getOperand(0);
      auto memref = getTileType(op, tile);
      if (failed(memref))
        return failure();
      auto tensor = dyn_cast<RankedTensorType>(load.getResult().getType());
      if (!tensor)
        return op->emitOpError("expects a ranked tensor result");
      if (memref->getRank() != tensor.getRank())
        return op->emitOpError()
               << "tile rank " << memref->getRank()
               << " does not match the tensor rank " << tensor.getRank()
               << "; a rank-reduced subview needs a permutation map, which is "
                  "not supported yet";
      VectorType regType = toRegisterType(tensor);
      VectorType tileVecType = toTileVectorType(*memref);
      Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
      // An indexed read is a gather: one element index per lane, so the tile is
      // not read contiguously. The passthrough is a zero splat, which is what the
      // AVE gather lowering accepts (anything else would need a select).
      if (Value logicalIndex = load.getIndex()) {
        Value indexVector = registers.lookupOrNull(logicalIndex);
        if (!indexVector)
          return op->emitOpError("gathers with an index that is not register-resident; "
                                 "bring it in with tle.vload");
        // A vector-shaped zero: the passthrough is a vector, so a scalar zero
        // attribute would not type-check.
        SmallVector<Attribute, 1> zeros{builder.getZeroAttr(tensor.getElementType())};
        Value passthrough = builder.create<arith::ConstantOp>(
            loc, DenseElementsAttr::get(regType, ArrayRef<Attribute>(zeros)));
        // The mask is a required operand here (vector.gather has no optional
        // mask), so pass an all-true one; the AVE lowering recognises it.
        SmallVector<int64_t, 1> maskSizes{regType.getNumElements()};
        Value mask = builder.create<vector::ConstantMaskOp>(
            loc, VectorType::get({regType.getNumElements()}, builder.getI1Type()),
            ArrayRef<int64_t>(maskSizes));
        Value gathered = builder.create<vector::GatherOp>(
            loc, regType, tile, ValueRange{zero}, indexVector, mask, passthrough);
        registers.map(load.getResult(), gathered);
        replaced.push_back(op);
        continue;
      }
      if (failed(checkRegisterReadable(op, tile, *memref)))
        return failure();
      Value padding = builder.create<arith::ConstantOp>(
          loc, builder.getZeroAttr(tensor.getElementType()));
      SmallVector<Value> indices(memref->getRank(), zero);
      // A `dist` hint is a request to force the hardware distribution, and the
      // vector dialect has nowhere to put one, so the hint path builds the AVE op
      // directly and bypasses the classifier. Without a hint the transfer op is
      // emitted and the AVE pipeline's layout solver picks the distribution.
      if (auto dist = load.getDistAttr()) {
        auto read = builder.create<VFLoadOp>(loc, regType, tile, zero);
        auto pattern = symbolizeLoadDist(dist.getValue());
        if (!pattern)
          return op->emitOpError() << "unknown dist hint '" << dist.getValue() << "'";
        read.setPattern(*pattern);
        registers.map(load.getResult(), read.getResult(0));
        replaced.push_back(op);
        continue;
      }
      SmallVector<bool> inBounds(tileVecType.getRank(), true);
      auto read = builder.create<vector::TransferReadOp>(
          loc, tileVecType, tile, indices, padding, ArrayRef<bool>(inBounds));
      Value registerValue = read.getResult();
      if (tileVecType != regType)
        registerValue = builder.create<vector::ShapeCastOp>(loc, regType, registerValue);
      registers.map(load.getResult(), registerValue);
      replaced.push_back(op);
      continue;
    }

    if (auto store = dyn_cast<tile::VStoreOp>(op)) {
      // See VLoadOp: the destination is a memref by now, not a BufType.
      Value tile = op->getOperand(0);
      auto memref = getTileType(op, tile);
      if (failed(memref))
        return failure();
      Value logical = store.getValue();
      Value value = registers.lookupOrNull(logical);
      if (!value) {
        // A scalar that was never inside the region (a kernel argument) is fine;
        // anything tensor-shaped must have come through tle.vload.
        if (isa<RankedTensorType>(logical.getType()))
          return op->emitOpError("stores a value that is not register-resident; "
                                 "bring it in with tle.vload");
        value = logical;
      }
      VectorType tileVecType = toTileVectorType(*memref);
      // The flat register form: what the AVE ops take, and what the masked store
      // path shape-casts away from.
      Value flatValue = value;
      if (!isa<VectorType>(value.getType())) {
        // A scalar into a one-element tile: the ONEPT store, and how a reduced
        // value is written back.
        flatValue = builder.create<vector::BroadcastOp>(
            loc, VectorType::get({1}, memref->getElementType()), value);
        value = builder.create<vector::BroadcastOp>(loc, tileVecType, value);
      } else if (value.getType() != tileVecType) {
        value = builder.create<vector::ShapeCastOp>(loc, tileVecType, value);
      }
      // An optional mask writes the active lanes only: this is where a tail is
      // stored. It is a real operand of the transfer, not a select, so the
      // inactive lanes leave the buffer untouched.
      Value mask;
      if (Value logical = store.getMask()) {
        mask = registers.lookupOrNull(logical);
        if (!mask)
          return op->emitOpError("masked store needs a register-resident mask");
        if (mask.getType() != tileVecType.clone(builder.getI1Type()))
          mask = builder.create<vector::ShapeCastOp>(
              loc, VectorType::get(tileVecType.getShape(), builder.getI1Type()), mask);
      }
      Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
      SmallVector<Value> indices(memref->getRank(), zero);
      // An indexed store is a scatter: value lane i goes to element index[i],
      // through the AVE op because the vector dialect's scatter has no lowering.
      if (Value logicalIndex = store.getIndex()) {
        if (store.getDistAttr())
          return op->emitOpError("a dist hint cannot be combined with an indexed store");
        Value indexVector = registers.lookupOrNull(logicalIndex);
        if (!indexVector)
          return op->emitOpError("scatters with an index that is not register-resident; "
                                 "bring it in with tle.vload");
        auto flatType = dyn_cast<VectorType>(flatValue.getType());
        if (!flatType || flatType.getElementTypeBitWidth() != 32)
          return op->emitOpError("scatter supports 32-bit element types on Ascend 950");
        int64_t laneCount = flatType.getNumElements();
        if (laneCount * 32 != kVectorRegisterBits)
          return op->emitOpError("scatter requires a full register of data");
        VectorType predicateType = VectorType::get({laneCount}, builder.getI1Type());
        if (indexVector.getType() != VectorType::get({laneCount}, builder.getI32Type()))
          return op->emitOpError("scatter expects i32 lane indices for a 32-bit element");
        Value predicate = mask;
        if (!predicate)
          predicate = builder.create<VFPgeOp>(
              loc, predicateType, PgePatternAttr::get(builder.getContext(), PgePattern::ALL));
        else if (predicate.getType() != predicateType)
          predicate = builder.create<vector::ShapeCastOp>(loc, predicateType, predicate);
        builder.create<VFScatterOp>(loc, tile, indices, indexVector, predicate, flatValue);
        replaced.push_back(op);
        continue;
      }
      SmallVector<bool> inBounds(tileVecType.getRank(), true);
      // A `dist` hint forces the hardware distribution, so the AVE op is built
      // directly (the vector dialect has nowhere to put one) with the flat
      // register value, which is what the AVE ops take.
      if (auto dist = store.getDistAttr()) {
        auto pattern = symbolizeStoreDist(dist.getValue());
        if (!pattern)
          return op->emitOpError() << "unknown dist hint '" << dist.getValue() << "'";
        int64_t laneCount = cast<VectorType>(flatValue.getType()).getNumElements();
        Value predicate = mask;
        if (!predicate)
          predicate = builder.create<VFPgeOp>(
              loc, VectorType::get({laneCount}, builder.getI1Type()),
              PgePatternAttr::get(builder.getContext(), PgePattern::ALL));
        auto masked =
            builder.create<VFMaskedStoreOp>(loc, tile, ValueRange{zero}, predicate, flatValue);
        masked.setPattern(*pattern);
        replaced.push_back(op);
        continue;
      }
      vector::TransferWriteOp write =
          mask ? builder.create<vector::TransferWriteOp>(
                     loc, value, tile, indices,
                     AffineMapAttr::get(AffineMap::getMinorIdentityMap(
                         memref->getRank(), tileVecType.getRank(),
                         builder.getContext())),
                     mask, builder.getBoolArrayAttr(inBounds))
               : builder.create<vector::TransferWriteOp>(
                     loc, value, tile, indices, ArrayRef<bool>(inBounds));
      if (auto dist = store.getDistAttr())
        write->setAttr("tile.dist", dist);
      replaced.push_back(op);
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
      replaced.push_back(op);
      continue;
    }

    // A lane-index vector. The identity form is what the AVE pipeline folds
    // into the hardware index generator (vci); a non-zero start is one splat add.
    if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
      auto tensor = dyn_cast<RankedTensorType>(range.getType());
      if (!tensor)
        return op->emitOpError("expects a ranked tensor result");
      VectorType regType = toRegisterType(tensor);
      SmallVector<Attribute> values;
      int64_t count = range.getEnd() - range.getStart();
      if (count != regType.getNumElements())
        return op->emitOpError("expects a lane count matching the range extent");
      for (int64_t i = 0; i < count; ++i)
        values.push_back(builder.getI32IntegerAttr(i));
      Value indexVector = builder.create<arith::ConstantOp>(
          loc, regType, DenseElementsAttr::get(regType, values));
      if (range.getStart() != 0) {
        Value start = builder.create<arith::ConstantOp>(
            loc, builder.getI32IntegerAttr(range.getStart()));
        Value splat = builder.create<vector::BroadcastOp>(loc, regType, start);
        indexVector = builder.create<arith::AddIOp>(loc, regType, indexVector, splat);
      }
      registers.map(range.getResult(), indexVector);
      replaced.push_back(op);
      continue;
    }

    // A scalar parameter broadcast over the lanes.
    if (auto splat = dyn_cast<triton::SplatOp>(op)) {
      auto tensor = dyn_cast<RankedTensorType>(splat.getType());
      if (!tensor)
        return op->emitOpError("expects a ranked tensor result");
      Value broadcast = builder.create<vector::BroadcastOp>(
          loc, toRegisterType(tensor), splat.getSrc());
      registers.map(splat.getResult(), broadcast);
      replaced.push_back(op);
      continue;
    }

    // A whole-register reduction to a scalar. The lane count changes, so this is
    // a real translation rather than a retype.
    if (auto reduce = dyn_cast<triton::ReduceOp>(op)) {
      if (reduce->getNumOperands() != 1 || reduce->getNumResults() != 1)
        return op->emitOpError("only a single-operand, single-result reduction is "
                               "supported");
      Value input = registers.lookupOrNull(reduce->getOperand(0));
      if (!input)
        return op->emitOpError("reduces a tensor that is not register-resident; "
                               "bring it in with tle.vload");
      auto vectorType = dyn_cast<VectorType>(input.getType());
      if (!vectorType || vectorType.getRank() != 1 || reduce.getAxis() != 0)
        return op->emitOpError("only a full reduction of a rank-one register is "
                               "supported");
      auto combining = getCombiningKind(reduce.getSingleCombiner());
      if (!combining)
        return op->emitOpError("unsupported reduction; expected add/mul/max/min/"
                               "and/or/xor");
      Value reduced = builder.create<vector::ReductionOp>(loc, *combining, input);
      registers.map(reduce->getResult(0), reduced);
      replaced.push_back(op);
      continue;
    }

    // tl.interleave is tl.join + reshape; on the flat register the join *is* the
    // interleave (the joined minor dimension is already lane order) and the
    // reshape is a shape-only change.
    if (auto join = dyn_cast<triton::JoinOp>(op)) {
      Value lhs = registers.lookupOrNull(join.getLhs());
      Value rhs = registers.lookupOrNull(join.getRhs());
      if (!lhs || !rhs)
        return op->emitOpError("joins a tensor that is not register-resident");
      registers.map(join.getResult(),
                    builder.create<vector::InterleaveOp>(loc, lhs, rhs));
      replaced.push_back(op);
      continue;
    }

    if (auto split = dyn_cast<triton::SplitOp>(op)) {
      Value src = registers.lookupOrNull(split.getSrc());
      if (!src)
        return op->emitOpError("splits a tensor that is not register-resident");
      auto deinterleaved = builder.create<vector::DeinterleaveOp>(loc, src);
      registers.map(split.getOutLHS(), deinterleaved.getResult(0));
      registers.map(split.getOutRHS(), deinterleaved.getResult(1));
      replaced.push_back(op);
      continue;
    }

    // A unit dimension or a reshape is a shape change, not a data movement: the
    // flat register form is identical, so neither needs an instruction.
    if (auto expand = dyn_cast<triton::ExpandDimsOp>(op)) {
      Value src = registers.lookupOrNull(expand.getSrc());
      if (!src)
        return op->emitOpError("expands a tensor that is not register-resident");
      registers.map(expand.getResult(), src);
      replaced.push_back(op);
      continue;
    }
    if (auto reshape = dyn_cast<triton::ReshapeOp>(op)) {
      Value src = registers.lookupOrNull(reshape.getSrc());
      if (!src)
        return op->emitOpError("reshapes a tensor that is not register-resident");
      registers.map(reshape.getResult(), src);
      replaced.push_back(op);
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
    replaced.push_back(op);
  }

  // A rebuilt loop body is owned by the old loop op, which the caller erases
  // together with everything in it, so only the entry block erases here.
  if (insertBeforeEachOp)
    for (Operation *op : llvm::reverse(replaced))
      op->erase();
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

  insertStoreLoadBarriers(block, builder);
  return success();
}

static LogicalResult lowerScope(scope::ScopeOp vf) {
  // Registers do not escape: the region must not yield values. The frontend
  // already rejects this; keep it as a hard invariant.
  if (vf.getNumResults() != 0)
    return vf.emitError("a SIMD scope cannot yield values; "
                        "write them out with tle.vstore");
  if (failed(inlineCallsInScope(vf)))
    return failure();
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
