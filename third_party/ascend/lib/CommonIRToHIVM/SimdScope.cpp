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
// convert-hivmave-to-ave-intrin emits the hardware instructions. The pass emits
// ave.hir.* directly only where the vector dialect cannot express the intent:
// forced `dist` hints, element scatter (vector.scatter has no AVE pattern), and
// the VST->VLD memory barrier.
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton {
namespace {
using namespace mlir::hivmave;

/// Total bits of one SIMD vector register (hivm::util::VL_BITS).
constexpr int64_t kVectorRegisterBits = 2048;

/// True when `op` is a scope.scope carrying the frontend's SIMD marker pair.
static bool isSimdScope(scope::ScopeOp op) {
  auto core = op->getAttrOfType<hivm::TCoreTypeAttr>("hivm.tcore_type");
  auto mode = op->getAttrOfType<hivm::VFModeAttr>("hivm.vf_mode");
  return core && core.getTcoretype() == hivm::TCoreType::VECTOR &&
         mode && mode.getValue() == hivm::VFMode::SIMD;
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
             arith::CmpFOp, arith::CmpIOp, arith::MaxSIOp, arith::MaxUIOp,
             arith::MinSIOp, arith::MinUIOp>(op) ||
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


/// True when the memref's elements are laid out contiguously in row-major order
/// (the identity of the linear address space a flat register accesses). Size-1
/// dimensions are ignored because their stride does not affect the element set.
/// A dynamic stride on a non-unit dimension makes the layout unprovable.
static bool hasContiguousLayout(MemRefType type, int64_t *offsetOut = nullptr,
                                bool *offsetStaticOut = nullptr) {
  SmallVector<int64_t> strides;
  int64_t offset = 0;
  if (failed(type.getStridesAndOffset(strides, offset)))
    return false;
  bool offsetStatic = !ShapedType::isDynamic(offset);
  if (offsetOut)
    *offsetOut = offsetStatic ? offset : 0;
  if (offsetStaticOut)
    *offsetStaticOut = offsetStatic;
  int64_t expected = 1;
  for (int64_t i = type.getRank() - 1; i >= 0; --i) {
    int64_t size = type.getDimSize(i);
    if (size == 1)
      continue;
    if (ShapedType::isDynamic(strides[i]) || strides[i] != expected)
      return false;
    expected *= size;
  }
  return true;
}

/// Compute a tile's static element offset from its root buffer by following
/// memref subview/cast chains. Returns nullopt when any offset or non-unit
/// stride is dynamic.
static std::optional<int64_t> getStaticElementOffset(Value memref) {
  int64_t total = 0;
  Value current = memref;
  while (Operation *def = current.getDefiningOp()) {
    if (auto subview = dyn_cast<memref::SubViewOp>(def)) {
      auto sourceType = dyn_cast<MemRefType>(subview.getSource().getType());
      if (!sourceType)
        return std::nullopt;
      SmallVector<int64_t> sourceStrides;
      int64_t sourceOffset = 0;
      if (failed(sourceType.getStridesAndOffset(sourceStrides, sourceOffset)))
        return std::nullopt;
      auto offsets = subview.getMixedOffsets();
      if (offsets.size() != sourceStrides.size())
        return std::nullopt;
      for (auto [ofr, stride] : llvm::zip(offsets, sourceStrides)) {
        if (ShapedType::isDynamic(stride))
          return std::nullopt;
        auto constant = getConstantIntValue(ofr);
        if (!constant)
          return std::nullopt;
        total += *constant * stride;
      }
      current = subview.getSource();
      continue;
    }
    if (auto cast = dyn_cast<memref::CastOp>(def)) {
      current = cast.getSource();
      continue;
    }
    if (isa<memref::ReinterpretCastOp, memref::ViewOp>(def))
      return std::nullopt;
    break;
  }
  auto rootType = dyn_cast<MemRefType>(current.getType());
  auto tileType = dyn_cast<MemRefType>(memref.getType());
  if (!rootType || !tileType ||
      rootType.getElementType() != tileType.getElementType())
    return std::nullopt;
  SmallVector<int64_t> rootStrides;
  int64_t rootOffset = 0;
  if (failed(rootType.getStridesAndOffset(rootStrides, rootOffset)) ||
      ShapedType::isDynamic(rootOffset))
    return std::nullopt;
  return total + rootOffset;
}

/// Rule V4: the UB tile base must be 32-byte aligned and every non-unit stride
/// must be a multiple of the 32-byte hardware block. Check static layout/offset
/// information when it is provable; a dynamic tile offset remains the documented
/// contract (like V4b).
static LogicalResult checkTileAlignment(Operation *op, Value tile,
                                        MemRefType tileType) {
  constexpr int64_t kBlockBits = 32 * 8;
  int64_t elemBits = tileType.getElementTypeBitWidth();
  SmallVector<int64_t> strides;
  int64_t layoutOffset = 0;
  if (failed(tileType.getStridesAndOffset(strides, layoutOffset)))
    return op->emitOpError()
           << "cannot verify 32-byte tile alignment: layout is not strided "
              "(rule V4)";
  for (auto [dim, stride] : llvm::enumerate(strides)) {
    if (tileType.getDimSize(dim) == 1 || stride == 1)
      continue;
    if (ShapedType::isDynamic(stride))
      return op->emitOpError()
             << "non-unit tile stride is dynamic; 32-byte alignment cannot be "
                "proven (rule V4)";
    if ((stride * elemBits) % kBlockBits != 0)
      return op->emitOpError()
             << "tile stride " << stride << " elements ("
             << (stride * elemBits)
             << " bits) is not a multiple of 32 bytes (rule V4)";
  }
  int64_t offsetElems = 0;
  if (!ShapedType::isDynamic(layoutOffset)) {
    offsetElems = layoutOffset;
  } else if (auto staticOffset = getStaticElementOffset(tile)) {
    offsetElems = *staticOffset;
  } else {
    return success();
  }
  int64_t offsetBits = offsetElems * elemBits;
  if (offsetElems < 0 || offsetBits % kBlockBits != 0)
    return op->emitOpError()
           << "tile base offset " << offsetElems << " elements (" << offsetBits
           << " bits) is not 32-byte aligned (rule V4); pad the UB buffer or "
              "shift the subview";
  return success();
}

/// Load distributions the direct hint path knows how to emit and validate.
static bool isSupportedLoadHint(StringRef dist) {
  if (dist == "NORM" || dist == "BLK")
    return true;
  if (dist.starts_with("BRC_"))
    return true;
  if (dist == "E2B_B16" || dist == "E2B_B32")
    return true;
  return dist == "UNPK_B8" || dist == "UNPK_B16" || dist == "UNPK_B32" ||
         dist == "UNPK4_B8";
}

/// Store distributions the direct hint path knows how to emit and validate.
/// PK/INTLV/MRG patterns need layout normalization and are only produced by
/// the plain-store classifier path.
static bool isSupportedStoreHint(StringRef dist) {
  return dist.starts_with("NORM_B") || dist.starts_with("ONEPT_B");
}

/// Parse the element-width suffix of a distribution name (`_B8`, `_B16`,
/// `_B32`, `_B64`). Distributions without a width suffix return nullopt.
static std::optional<int64_t> distElementBits(StringRef dist) {
  if (dist.ends_with("_B8"))
    return 8;
  if (dist.ends_with("_B16"))
    return 16;
  if (dist.ends_with("_B32"))
    return 32;
  if (dist.ends_with("_B64"))
    return 64;
  return std::nullopt;
}

/// `DINTLV_*` loads produce two destination registers in AVE. The hint path
/// currently emits a single-result VFLoadOp, so these must be rejected rather
/// than handed to a lowering that reads res1.
static bool isMultiResultLoadDist(StringRef dist) {
  return dist == "DINTLV_B8" || dist == "DINTLV_B16" || dist == "DINTLV_B32";
}

/// Validate a load hint before building a direct AVE op. The hint path
/// bypasses the vector layout classifier, so at least the element-width and
/// obvious tile-shape contracts must be checked here.
static LogicalResult verifyLoadDistHint(Operation *op, MemRefType tileType,
                                        StringRef dist) {
  if (isMultiResultLoadDist(dist))
    return op->emitOpError()
           << "dist hint '" << dist << "' is a two-register deinterleaving "
              "load and is not supported by the single-result hint path; use "
              "NORM plus tl.split instead";
  if (!isSupportedLoadHint(dist))
    return op->emitOpError()
           << "dist hint '" << dist
           << "' is not supported by TLE's direct hint path; supported load "
              "hints are NORM, BRC_*, E2B_B16/B32, BLK, and UNPK_*";
  int64_t elemBits = tileType.getElementTypeBitWidth();
  if (auto bits = distElementBits(dist))
    if (*bits != elemBits)
      return op->emitOpError()
             << "dist hint '" << dist << "' requires " << *bits
             << "-bit elements, but the tile element type is " << elemBits
             << " bits";
  if (dist.starts_with("BRC_") && tileType.getNumElements() != 1)
    return op->emitOpError()
           << "dist hint '" << dist << "' requires a one-element tile";
  if (dist == "BLK" || dist.starts_with("E2B_")) {
    if (elemBits <= 0 || (32 * 8) % elemBits != 0)
      return op->emitOpError()
             << "dist hint '" << dist
             << "' requires an element width dividing a 32-byte block";
    int64_t blockElements = (32 * 8) / elemBits;
    int64_t totalElements = tileType.getNumElements();
    if (totalElements % blockElements != 0 ||
        totalElements / blockElements > 8)
      return op->emitOpError()
             << "dist hint '" << dist
             << "' requires a whole number of 32-byte blocks (at most 8)";
  }
  return success();
}

/// Validate a store hint before building a direct AVE op. ONEPT is a
/// one-element store, and the direct AVE store path is contiguous only.
static LogicalResult verifyStoreDistHint(Operation *op, MemRefType tileType,
                                         StringRef dist) {
  if (!isSupportedStoreHint(dist))
    return op->emitOpError()
           << "dist hint '" << dist
           << "' is not supported by TLE's direct hint path; supported store "
              "hints are NORM_B* and ONEPT_B*";
  int64_t elemBits = tileType.getElementTypeBitWidth();
  if (auto bits = distElementBits(dist))
    if (*bits != elemBits)
      return op->emitOpError()
             << "dist hint '" << dist << "' requires " << *bits
             << "-bit elements, but the tile element type is " << elemBits
             << " bits";
  if (dist.starts_with("ONEPT_") && tileType.getNumElements() != 1)
    return op->emitOpError()
           << "dist hint '" << dist << "' requires a one-element tile";
  if (!hasContiguousLayout(tileType))
    return op->emitOpError()
           << "dist-hinted stores are not supported on strided tiles; use a "
              "plain tle.vstore so the backend can choose a stride-aware store";
  return success();
}

/// How many bits a contiguous load must be able to read behind the tile base.
/// NORM reads a whole register; the smaller distributions read less (rule V4b,
/// design note §1.3 rule 5). Unknown or multi-register distributions stay
/// conservative.
static int64_t requiredLoadReadableBits(MemRefType tileType, StringAttr dist) {
  int64_t elemBits = tileType.getElementTypeBitWidth();
  if (dist) {
    StringRef value = dist.getValue();
    if (value.starts_with("BRC_")) {
      // One element; the suffix names its width, so use the wider of the tile
      // element width and the hint width (BRC_B64 needs 64 readable bits).
      int64_t distBits = distElementBits(value).value_or(elemBits);
      return std::max(elemBits, distBits);
    }
    if (value.starts_with("E2B_") || value == "BLK")
      return 32 * 8; // one 32-byte block
    if (value.starts_with("UNPK_"))
      return kVectorRegisterBits / 2; // 128 bytes
    if (value == "UNPK4_B8")
      return kVectorRegisterBits / 4; // 64 bytes
  }
  return kVectorRegisterBits;
}

/// A contiguous load reads a whole register even when the tile is narrower: the
/// backend coerces the vector to VL_BITS / elemBits lanes before emitting `vlds`,
/// and a load has no predicate to gate the extra bytes. A sub-register tile is
/// therefore only safe when the load's read extent is readable behind its base.
/// That is provable when the tile offset and the root allocation are static
/// contiguous layouts; a dynamic offset stays a documented contract (rule V4b).
static LogicalResult checkRegisterReadable(Operation *op, Value tile,
                                           MemRefType tileType, StringAttr dist) {
  int64_t tileBits = tileType.getNumElements() * tileType.getElementTypeBitWidth();
  if (tileBits >= kVectorRegisterBits)
    return success();
  int64_t requiredBits = requiredLoadReadableBits(tileType, dist);
  if (requiredBits <= 0 || tileBits >= requiredBits)
    return success();
  SmallVector<int64_t> tileStrides;
  int64_t tileOffset = 0;
  if (failed(tileType.getStridesAndOffset(tileStrides, tileOffset)))
    return success();
  if (ShapedType::isDynamic(tileOffset)) {
    auto staticOffset = getStaticElementOffset(tile);
    if (!staticOffset)
      return success();
    tileOffset = *staticOffset;
  }
  if (tileOffset < 0)
    return success();
  Value root = getRootBuffer(tile);
  auto rootType = dyn_cast<MemRefType>(root.getType());
  if (!rootType || !rootType.hasStaticShape() ||
      rootType.getElementType() != tileType.getElementType())
    return success();
  int64_t rootOffset = 0;
  bool rootOffsetStatic = false;
  // Without a contiguous, zero-based root layout the linear offset arithmetic
  // below is not meaningful; leave it to the dynamic contract.
  if (!hasContiguousLayout(rootType, &rootOffset, &rootOffsetStatic) ||
      !rootOffsetStatic || rootOffset != 0)
    return success();
  int64_t remainingBits = std::max<int64_t>(
      0, (rootType.getNumElements() - tileOffset) *
             tileType.getElementTypeBitWidth());
  if (remainingBits >= requiredBits)
    return success();
  int64_t tileOffsetBits =
      tileOffset * tileType.getElementTypeBitWidth();
  int64_t totalBytes = (tileOffsetBits + requiredBits + 7) / 8;
  return op->emitOpError()
         << "load needs " << requiredBits
         << " readable bits behind the tile base, but only " << remainingBits
         << " readable bits remain behind its base in the "
         << rootType.getNumElements()
         << "-element allocation; pad the UB buffer to at least "
         << totalBytes << " bytes";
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
  if (memref.getNumElements() <= 0) {
    op->emitOpError("expects a non-empty tile (zero-element tiles are invalid)");
    return failure();
  }
  int64_t bits = memref.getNumElements() * memref.getElementTypeBitWidth();
  if (bits > kVectorRegisterBits) {
    op->emitOpError() << "tile is " << bits << " bits, but one SIMD register "
                      << "holds " << kVectorRegisterBits;
    return failure();
  }
  if (failed(checkTileAlignment(op, tile, memref)))
    return failure();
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
static LogicalResult
inlineCallSite(triton::CallOp call, SmallVectorImpl<triton::CallOp> &worklist) {
  auto callee = dyn_cast_or_null<triton::FuncOp>(
      SymbolTable::lookupNearestSymbolFrom(call, call.getCalleeAttr()));
  if (!callee)
    return call.emitOpError("callee is not a tt.func");
  Region &body = callee.getBody();
  if (body.empty())
    return call.emitOpError("callee has no body to inline");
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
  for (Operation &op : entry.without_terminator()) {
    Operation *cloned = builder.clone(op, mapping);
    if (auto nestedCall = dyn_cast<triton::CallOp>(cloned))
      worklist.push_back(nestedCall);
  }
  for (auto [from, to] : llvm::zip(ret.getOperands(), call.getResults()))
    to.replaceAllUsesWith(mapping.lookupOrDefault(from));
  call.erase();
  return success();
}

static LogicalResult inlineCallsInScope(scope::ScopeOp vf) {
  SmallVector<triton::CallOp> worklist;
  vf.walk([&](triton::CallOp call) { worklist.push_back(call); });
  constexpr int kMaxInlinedCalls = 256;
  int inlined = 0;
  while (!worklist.empty()) {
    triton::CallOp call = worklist.pop_back_val();
    if (++inlined > kMaxInlinedCalls)
      return vf.emitError(
          "call inlining exceeded the limit inside a SIMD scope; recursive "
          "calls are not supported");
    if (failed(inlineCallSite(call, worklist)))
      return failure();
  }
  return success();
}

/// A vector-store followed by a vector-load of the same buffer needs an explicit
/// barrier: the vector pipe does not order UB traffic for us. `ave-process-membar`
/// only lowers barriers, it does not discover them, and a TLE user has no
/// vocabulary for VST_VLD, so the pass inserts it.
///
/// Both memory-op families count: the MLIR transfer/gather ops and the AVE ops
/// the pass builds directly (dist hints, scatter). The walk follows structured
/// control flow: writes before a loop reach loads in its body, writes in a loop
/// body reach the next iteration's loads (back-edge) and code after the loop,
/// and any other region-bearing op is treated conservatively as writing all
/// buffers touched in any of its regions.
struct UBAccess {
  Operation *op;
  Value root;
  bool isWrite;
};

static std::optional<UBAccess> getUBAccess(Operation *op) {
  Value base;
  bool isWrite = false;
  if (auto write = dyn_cast<vector::TransferWriteOp>(op)) {
    base = write.getBase();
    isWrite = true;
  } else if (auto read = dyn_cast<vector::TransferReadOp>(op)) {
    base = read.getBase();
  } else if (auto gather = dyn_cast<vector::GatherOp>(op)) {
    base = gather.getBase();
  } else if (auto load = dyn_cast<VFLoadOp>(op)) {
    base = load.getBase();
  } else if (auto store = dyn_cast<VFMaskedStoreOp>(op)) {
    base = store.getBase();
    isWrite = true;
  } else if (auto store = dyn_cast<VFScatterOp>(op)) {
    base = store.getBase();
    isWrite = true;
  } else if (auto store = dyn_cast<VFStoreWithStrideOp>(op)) {
    base = store.getBase();
    isWrite = true;
  } else {
    return std::nullopt;
  }
  return UBAccess{op, getRootBuffer(base), isWrite};
}

static void collectRegionWrites(Region &region,
                                SmallPtrSetImpl<Value> &writes) {
  region.walk([&](Operation *op) {
    if (auto access = getUBAccess(op))
      if (access->isWrite)
        writes.insert(access->root);
  });
}

static void insertBarriersInRegion(Region &region,
                                   SmallPtrSetImpl<Value> &written);

static void insertBarriersInBlock(Block &block,
                                  SmallPtrSetImpl<Value> &written) {
  for (Operation &op : llvm::make_early_inc_range(block)) {
    if (auto access = getUBAccess(&op)) {
      if (access->isWrite) {
        written.insert(access->root);
      } else if (written.contains(access->root)) {
        OpBuilder builder(&op);
        builder.setInsertionPoint(&op);
        auto kind = builder.create<arith::ConstantOp>(
            op.getLoc(), builder.getI32Type(),
            builder.getI32IntegerAttr(1 /* VST_VLD */));
        builder.create<VFMemBarOp>(op.getLoc(), kind);
        // One VST_VLD barrier orders all earlier vector stores against every
        // following vector load, so no root remains visibly stale after it.
        written.clear();
      }
    }
    if (op.getNumRegions() == 0)
      continue;
    if (auto forOp = dyn_cast<scf::ForOp>(&op)) {
      SmallPtrSet<Value, 8> bodyWrites;
      collectRegionWrites(forOp->getRegion(0), bodyWrites);
      // A write anywhere in the loop body may reach a read at the top of the
      // next iteration (or a read in a later iteration), so include the body's
      // writes in the incoming state while analysing the body.
      SmallPtrSet<Value, 8> bodyIncoming;
      for (Value value : written)
        bodyIncoming.insert(value);
      for (Value value : bodyWrites)
        bodyIncoming.insert(value);
      insertBarriersInRegion(forOp->getRegion(0), bodyIncoming);
      // Exiting the loop leaves any body write possibly done.
      for (Value value : bodyWrites)
        written.insert(value);
      continue;
    }
    // Branches / unknown structured control flow: conservatively assume a
    // write in any region may be visible in every region and after the op.
    SmallPtrSet<Value, 8> regionWrites;
    for (Region &region : op.getRegions())
      collectRegionWrites(region, regionWrites);
    for (Region &region : op.getRegions()) {
      SmallPtrSet<Value, 8> incoming;
      for (Value value : written)
        incoming.insert(value);
      for (Value value : regionWrites)
        incoming.insert(value);
      insertBarriersInRegion(region, incoming);
    }
    for (Value value : regionWrites)
      written.insert(value);
  }
}

static void insertBarriersInRegion(Region &region,
                                   SmallPtrSetImpl<Value> &written) {
  for (Block &block : region)
    insertBarriersInBlock(block, written);
}

static void insertStoreLoadBarriers(Block &block) {
  SmallPtrSet<Value, 8> written;
  insertBarriersInBlock(block, written);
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
    Value mapped = registers.lookupOrNull(init);
    if (isa<RankedTensorType>(init.getType())) {
      if (!mapped)
        return forOp.emitOpError()
               << "loop-carried tensor is not register-resident; bring it in "
                  "with tle.vload";
      inits.push_back(mapped);
    } else {
      inits.push_back(mapped ? mapped : init);
    }
  }

  bool ok = true;
  auto newFor = builder.create<scf::ForOp>(
      forOp.getLoc(), registers.lookupOrDefault(forOp.getLowerBound()),
      registers.lookupOrDefault(forOp.getUpperBound()),
      registers.lookupOrDefault(forOp.getStep()), inits,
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
        bodyBuilder.setInsertionPointToEnd(bodyBuilder.getBlock());

        auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        SmallVector<Value> yields;
        for (Value operand : yield.getResults()) {
          Value mapped = inner.lookupOrNull(operand);
          if (isa<RankedTensorType>(operand.getType())) {
            if (!mapped) {
              yield.emitOpError("yields a tensor that is not register-resident");
              ok = false;
              return;
            }
            yields.push_back(mapped);
          } else {
            yields.push_back(mapped ? mapped : operand);
          }
        }
        bodyBuilder.create<scf::YieldOp>(yield.getLoc(), yields);
      });
  if (!ok)
    return failure();
  // Keep loop attributes (e.g. unroll/pipeline hints) on the rebuilt op.
  newFor->setAttrs(forOp->getAttrs());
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
    // and scalar constants. A store has no result, a loop may have no result,
    // and a reduction produces a scalar; all are handled below, so they are not
    // "left alone".
    bool hasTensorResult = llvm::any_of(op->getResultTypes(), [](Type type) {
      return isa<RankedTensorType>(type);
    });
    bool isControlFlow = isa<scf::ForOp>(op);
    if (!hasTensorResult &&
        !isa<tile::VStoreOp, triton::ReduceOp>(op) && !isControlFlow) {
      // Keep pure scalar/address/view ops (scalar constants, arithmetic,
      // casts, comparisons, selects, bitwise ops, memref views). Reject
      // region/control-flow and side-effecting ops.
      bool isKeptScalar = op->getNumRegions() == 0 &&
                          op->getNumSuccessors() == 0 &&
                          isMemoryEffectFree(op);
      if (isKeptScalar) {
        // The entry block keeps its originals in place, but operand values
        // produced by rewritten ops (a reduction, a rebuilt loop) must be
        // remapped or these kept ops would reference erased values. A rebuilt
        // loop body is new, so its skipped ops are cloned and mapped instead.
        if (!insertBeforeEachOp) {
          Operation *clone = op->clone();
          SmallVector<Value> clonedOperands;
          clonedOperands.reserve(op->getNumOperands());
          for (Value operand : op->getOperands())
            clonedOperands.push_back(registers.lookupOrDefault(operand));
          clone->setOperands(clonedOperands);
          builder.insert(clone);
          for (auto [from, to] :
               llvm::zip(op->getResults(), clone->getResults()))
            registers.map(from, to);
        } else {
          SmallVector<Value> operands;
          operands.reserve(op->getNumOperands());
          for (Value operand : op->getOperands())
            operands.push_back(registers.lookupOrDefault(operand));
          op->setOperands(operands);
        }
        continue;
      }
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
      Value tile = registers.lookupOrDefault(op->getOperand(0));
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
        if (load.getDistAttr())
          return op->emitOpError("a dist hint cannot be combined with an indexed load");
        if (memref->getRank() != 1)
          return op->emitOpError(
              "indexed load (gather) requires a rank-1 tile; flatten the view first");
        if (!hasContiguousLayout(*memref))
          return op->emitOpError(
              "indexed load (gather) on a strided tile is not supported; use a "
              "contiguous tile instead");
        int64_t elemBits = memref->getElementTypeBitWidth();
        if (elemBits != 16 && elemBits != 32)
          return op->emitOpError(
              "gather supports 16- and 32-bit element types only");
        if (memref->getNumElements() * elemBits != kVectorRegisterBits)
          return op->emitOpError(
              "gather requires a full-register tile; sub-register gathers are "
              "not supported yet");
        Value indexVector = registers.lookupOrNull(logicalIndex);
        if (!indexVector)
          return op->emitOpError("gathers with an index that is not register-resident; "
                                 "bring it in with tle.vload");
        int64_t expectedIndexBits = elemBits == 16 ? 16 : 32;
        auto indexVecType = dyn_cast<VectorType>(indexVector.getType());
        if (!indexVecType || indexVecType.getRank() != 1 ||
            indexVecType.getElementTypeBitWidth() != expectedIndexBits ||
            indexVecType.getNumElements() != regType.getNumElements() ||
            indexVecType.getNumElements() * expectedIndexBits !=
                kVectorRegisterBits)
          return op->emitOpError()
                 << "gather requires a full-register i" << expectedIndexBits
                 << " index vector matching the tile lanes";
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
      if (!hasContiguousLayout(*memref))
        return op->emitOpError(
            "strided tile loads are not supported yet; copy the tile contiguously "
            "or express it as an explicit rank-1 gather");
      if (StringAttr dist = load.getDistAttr()) {
        auto pattern = symbolizeLoadDist(dist.getValue());
        if (!pattern)
          return op->emitOpError() << "unknown dist hint '" << dist.getValue() << "'";
        if (failed(verifyLoadDistHint(op, *memref, dist.getValue())))
          return failure();
      }
      if (failed(checkRegisterReadable(op, tile, *memref, load.getDistAttr())))
        return failure();
      Value padding = builder.create<arith::ConstantOp>(
          loc, builder.getZeroAttr(tensor.getElementType()));
      SmallVector<Value> indices(memref->getRank(), zero);
      // A `dist` hint is a request to force the hardware distribution, and the
      // vector dialect has nowhere to put one, so the hint path builds the AVE op
      // directly and bypasses the classifier. Without a hint the transfer op is
      // emitted and the AVE pipeline's layout solver picks the distribution.
      if (auto dist = load.getDistAttr()) {
        auto pattern = symbolizeLoadDist(dist.getValue());
        if (!pattern)
          return op->emitOpError() << "unknown dist hint '" << dist.getValue() << "'";
        auto read =
            builder.create<VFLoadOp>(loc, regType, tile, ValueRange(indices));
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
      Value tile = registers.lookupOrDefault(op->getOperand(0));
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
        value = registers.lookupOrDefault(logical);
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
        if (memref->getRank() != 1)
          return op->emitOpError(
              "indexed store (scatter) requires a rank-1 tile; flatten the view first");
        if (!hasContiguousLayout(*memref))
          return op->emitOpError(
              "indexed store (scatter) on a strided tile is not supported; use a "
              "contiguous tile instead");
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
        if (failed(verifyStoreDistHint(op, *memref, dist.getValue())))
          return failure();
        int64_t laneCount = cast<VectorType>(flatValue.getType()).getNumElements();
        VectorType flatMaskType = VectorType::get({laneCount}, builder.getI1Type());
        Value predicate = mask;
        if (!predicate)
          predicate = builder.create<VFPgeOp>(
              loc, flatMaskType,
              PgePatternAttr::get(builder.getContext(), PgePattern::ALL));
        else if (predicate.getType() != flatMaskType)
          predicate = builder.create<vector::ShapeCastOp>(loc, flatMaskType, predicate);
        auto masked = builder.create<VFMaskedStoreOp>(
            loc, tile, ValueRange(indices), predicate, flatValue);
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

    // Broadcasting a register tensor across unit dimensions (including the
    // 1-element BRC result). Keep the register in flat form but shape it to the
    // source tile for vector.broadcast, then cast the result back to flat.
    if (auto broadcast = dyn_cast<triton::BroadcastOp>(op)) {
      auto srcTensor = dyn_cast<RankedTensorType>(broadcast.getSrc().getType());
      auto dstTensor =
          dyn_cast<RankedTensorType>(broadcast.getResult().getType());
      if (!srcTensor || !dstTensor)
        return op->emitOpError("broadcast expects ranked tensor types");
      Value src = registers.lookupOrNull(broadcast.getSrc());
      if (!src)
        return op->emitOpError("broadcasts a tensor that is not register-resident; "
                               "bring it in with tle.vload");
      VectorType srcTile =
          VectorType::get(srcTensor.getShape(), srcTensor.getElementType());
      VectorType dstTile =
          VectorType::get(dstTensor.getShape(), dstTensor.getElementType());
      VectorType regType = toRegisterType(dstTensor);
      Value shapedSrc = src;
      if (shapedSrc.getType() != srcTile)
        shapedSrc = builder.create<vector::ShapeCastOp>(loc, srcTile, shapedSrc);
      Value broadcasted =
          builder.create<vector::BroadcastOp>(loc, dstTile, shapedSrc);
      Value flat = broadcasted;
      if (flat.getType() != regType)
        flat = builder.create<vector::ShapeCastOp>(loc, regType, flat);
      registers.map(broadcast.getResult(), flat);
      replaced.push_back(op);
      continue;
    }

    // A scalar parameter broadcast over the lanes.
    if (auto splat = dyn_cast<triton::SplatOp>(op)) {
      auto tensor = dyn_cast<RankedTensorType>(splat.getType());
      if (!tensor)
        return op->emitOpError("expects a ranked tensor result");
      Value broadcast = builder.create<vector::BroadcastOp>(
          loc, toRegisterType(tensor), registers.lookupOrDefault(splat.getSrc()));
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
      auto sourceTensor =
          dyn_cast<RankedTensorType>(reduce->getOperand(0).getType());
      Type resultType = reduce->getResult(0).getType();
      auto vectorType = dyn_cast<VectorType>(input.getType());
      if (!sourceTensor || sourceTensor.getRank() != 1 ||
          isa<RankedTensorType>(resultType) || reduce.getAxis() != 0 ||
          !vectorType || vectorType.getRank() != 1)
        return op->emitOpError(
            "only a full reduction of a rank-one tile to a scalar is "
            "supported; partial reductions are not implemented");
      auto combining = getCombiningKind(reduce.getSingleCombiner());
      if (!combining)
        return op->emitOpError(
            "unsupported reduction; expected add/max/min/xor (mul/and/or are "
            "not lowered by the AVE reduction pipeline)");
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

    if (isa<arith::MaxNumFOp, arith::MinNumFOp>(op))
      return op->emitOpError(
          "maxnumf/minnumf is not supported by the AVE register lowering; use "
          "tl.maximum/minimum(..., propagate_nan=tl.PropagateNan.ALL) or "
          "tl.where");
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
        if (!mapped) {
          InFlightDiagnostic diag =
              op->emitOpError()
              << "operates on a tensor defined outside the SIMD region; bring "
                 "it in with tle.vload";
          if (Operation *def = operand.getDefiningOp())
            diag << " (operand defined by '" << def->getName() << "')";
          else
            diag << " (operand has no defining op)";
          return diag;
        }
        operands.push_back(mapped);
      } else {
        operands.push_back(registers.lookupOrDefault(operand));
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
  if (!vf.getRegion().hasOneBlock())
    return vf.emitError("a SIMD scope must have a single block");
  Block &block = vf.getRegion().front();
  IRMapping registers; // logical tensor -> register vector
  SmallVector<Operation *> original;
  for (Operation &op : block)
    original.push_back(&op);

  OpBuilder builder(&block, block.begin());
  if (failed(rewriteSequence(builder, original, registers,
                             /*insertBeforeEachOp=*/true)))
    return failure();

  insertStoreLoadBarriers(block);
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
