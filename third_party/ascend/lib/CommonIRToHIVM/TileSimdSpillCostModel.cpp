//===- TileSimdSpillCostModel.cpp - Register-spill cost model -------------===//
//
// The only TLE-side decision that genuinely needs a cost comparison is what to
// do when the live vector registers of a SIMD scope exceed the register file:
// rematerialize a value (re-read a tile / re-materialize a constant at its use),
// spill it to a UB scratch slot and reload it, or leave it in a register. Every
// number below is a *placeholder* until measured on 950DT; override the table by
// pointing TLE_SIMD_COST_MODEL at a JSON file with the same keys (see
// TLE_TLA_SIMD_LOADSTORE_DESIGN.md §8).

#include "TileSimdSpillCostModel.h"
#include "TileSimdUtils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <cstdlib>
#include <limits>

namespace mlir::triton::simd_scope {
namespace {
using namespace mlir::hivmave;

struct SimdSpillCostModel {
  int64_t vectorRegisters = 32;       // architectural vector registers
  double spillStoreCost = 1.0;        // per spill: one 256 B store to UB
  double spillReloadCost = 1.0;       // per use: one 256 B load from UB
  double membarCost = 1.0;            // per reload: VST_VLD barrier
  double rematerializeLoadCost = 1.0; // per use: re-read the original tile
};

bool loadCostModel(Operation *anchor, SimdSpillCostModel &model) {
  const char *path = std::getenv("TLE_SIMD_COST_MODEL");
  if (!path || !*path)
    return true;
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer) {
    anchor->emitWarning() << "cannot read TLE_SIMD_COST_MODEL '" << path << "'";
    return false;
  }
  auto parsed = llvm::json::parse((*buffer)->getBuffer());
  if (!parsed) {
    anchor->emitWarning() << "cannot parse TLE_SIMD_COST_MODEL '" << path
                          << "': " << llvm::toString(parsed.takeError());
    return false;
  }
  const auto *object = parsed->getAsObject();
  if (!object) {
    anchor->emitWarning() << "TLE_SIMD_COST_MODEL must be a JSON object";
    return false;
  }
  if (auto value = object->getInteger("vectorRegisters"))
    model.vectorRegisters = std::max<int64_t>(1, *value);
  if (auto value = object->getNumber("spillStoreCost"))
    model.spillStoreCost = *value;
  if (auto value = object->getNumber("spillReloadCost"))
    model.spillReloadCost = *value;
  if (auto value = object->getNumber("membarCost"))
    model.membarCost = *value;
  if (auto value = object->getNumber("rematerializeLoadCost"))
    model.rematerializeLoadCost = *value;
  return true;
}

/// True when the RD between `from` (exclusive) and `to` (exclusive) writes the
/// same root buffer as `read`, so the read cannot be rematerialized at `to`.
bool bufferWrittenBetween(Block &block, int64_t from, int64_t to,
                          Value readTile) {
  Value root = getRootBuffer(readTile);
  int64_t index = 0;
  for (Operation &op : block) {
    if (index > from && index < to) {
      Value written;
      if (auto write = dyn_cast<vector::TransferWriteOp>(op))
        written = write.getBase();
      else if (auto store = dyn_cast<VFMaskedStoreOp>(op))
        written = store.getBase();
      else if (auto scatter = dyn_cast<VFScatterOp>(op))
        written = scatter.getBase();
      else if (auto store = dyn_cast<VFStoreWithStrideOp>(op))
        written = store.getBase();
      if (written && getRootBuffer(written) == root)
        return true;
    }
    ++index;
  }
  return false;
}

struct LiveInfo {
  DenseMap<Value, int64_t> defIndex;
  DenseMap<Value, int64_t> lastUse;
  int64_t peak = 0;
  int64_t peakCut = -1;
  bool hasNestedRegions = false;
};

LiveInfo computeLiveness(Block &block) {
  LiveInfo info;
  int64_t index = 0;
  for (Operation &op : block) {
    if (op.getNumRegions() != 0)
      info.hasNestedRegions = true;
    for (Value result : op.getResults())
      if (isa<VectorType>(result.getType()))
        info.defIndex[result] = index;
    for (Value operand : op.getOperands())
      if (isa<VectorType>(operand.getType()) && info.defIndex.count(operand))
        info.lastUse[operand] = index;
    ++index;
  }
  for (int64_t cut = 0; cut < index; ++cut) {
    int64_t live = 0;
    for (auto &entry : info.defIndex) {
      if (entry.second <= cut && info.lastUse.lookup(entry.first) > cut)
        ++live;
    }
    if (live > info.peak) {
      info.peak = live;
      info.peakCut = cut;
    }
  }
  return info;
}

/// The scratch allocation goes at the entry block of the enclosing function, so
/// the UB memory planner sees it where every other allocation lives.
memref::AllocOp createScratchAllocation(Operation *scopeOp, VectorType type) {
  Operation *parent = scopeOp->getParentOp();
  while (parent && !isa<triton::FuncOp, func::FuncOp>(parent))
    parent = parent->getParentOp();
  if (!parent)
    return nullptr;
  Block &entry = parent->getRegion(0).front();
  OpBuilder builder(&entry, entry.begin());
  auto *ctx = scopeOp->getContext();
  auto scratchType = MemRefType::get(
      {type.getNumElements()}, type.getElementType(),
      MemRefLayoutAttrInterface{},
      hivm::AddressSpaceAttr::get(ctx, hivm::AddressSpace::UB));
  return builder.create<memref::AllocOp>(scopeOp->getLoc(), scratchType);
}

void insertMembarBefore(OpBuilder &builder, Location loc) {
  auto kind = builder.create<arith::ConstantOp>(
      loc, builder.getI32Type(), builder.getI32IntegerAttr(1 /* VST_VLD */));
  builder.create<VFMemBarOp>(loc, kind);
}

} // namespace

/// Apply the spill model to a lowered SIMD scope and record what was decided on
/// the scope op. Returns after one action that does not lower the peak.
void applySpillModel(scope::ScopeOp vf) {
  OpBuilder attrBuilder(vf);
  auto setInt = [&](StringRef name, int64_t value) {
    vf->setAttr(name, attrBuilder.getI64IntegerAttr(value));
  };
  SimdSpillCostModel model;
  loadCostModel(vf, model);
  setInt("tle.simd.vectorRegisters", model.vectorRegisters);

  Block &block = vf.getRegion().front();
  LiveInfo live = computeLiveness(block);
  setInt("tle.simd.peakLiveBefore", live.peak);
  if (live.hasNestedRegions) {
    // Loops and nested regions are left alone: liveness across a loop-carried
    // value is a different analysis. Recorded so the decision is visible.
    setInt("tle.simd.peakLiveAfter", live.peak);
    vf->setAttr("tle.simd.spillStatus",
                attrBuilder.getStringAttr("skipped-nested"));
    return;
  }

  // A binary op inherently needs two live operands; a budget below that can
  // never be met and must not keep spilling in a loop.
  int64_t minimumNeeded = 1;
  for (Operation &op : block) {
    SmallVector<Value> seen;
    for (Value operand : op.getOperands())
      if (isa<VectorType>(operand.getType()) &&
          llvm::find(seen, operand) == seen.end())
        seen.push_back(operand);
    minimumNeeded = std::max<int64_t>(minimumNeeded, seen.size());
  }
  if (model.vectorRegisters < minimumNeeded) {
    setInt("tle.simd.peakLiveAfter", live.peak);
    vf->setAttr("tle.simd.spillStatus",
                attrBuilder.getStringAttr("budget-below-minimum"));
    return;
  }

  int64_t rematerialized = 0;
  int64_t spilled = 0;
  double totalCost = 0.0;
  const int64_t maxActions = 64;
  for (int64_t action = 0;
       action < maxActions && live.peak > model.vectorRegisters; ++action) {
    Value bestValue;
    Operation *bestDef = nullptr;
    bool bestIsRemat = false;
    double bestCost = std::numeric_limits<double>::max();
    int64_t bestRange = 0;

    for (auto &entry : live.defIndex) {
      Value value = entry.first;
      int64_t defIndex = entry.second;
      auto useIt = live.lastUse.find(value);
      if (useIt == live.lastUse.end())
        continue;
      int64_t lastUse = useIt->second;
      // The value needs to be live at the peak cut and have at least one cut
      // strictly inside its range, otherwise moving its load/store cannot lower
      // the peak at all (it would just move one live value next to another).
      if (!(defIndex < live.peakCut && live.peakCut < lastUse - 1))
        continue;
      Operation *def = value.getDefiningOp();
      if (!def || def->getNumResults() != 1)
        continue;
      int64_t uses = 0;
      for (OpOperand &use : value.getUses())
        if (use.getOwner() != nullptr)
          ++uses;
      if (uses == 0)
        continue;

      bool isRead = isa<vector::TransferReadOp>(def);
      bool isConstant = isa<arith::ConstantOp>(def);
      bool canRemat = false;
      double cost = 0.0;
      if (isRead &&
          !bufferWrittenBetween(block, defIndex, lastUse,
                                cast<vector::TransferReadOp>(def).getBase())) {
        canRemat = true;
        cost = uses * model.rematerializeLoadCost;
      } else if (isConstant) {
        canRemat = true;
        cost = 0.0;
      } else {
        // Only pure arithmetic can be spilled meaningfully; a value with side
        // effects is not a spill candidate.
        if (!isMemoryEffectFree(def))
          continue;
        cost = model.spillStoreCost +
               uses * (model.spillReloadCost + model.membarCost);
      }
      int64_t range = lastUse - defIndex;
      if (cost < bestCost || (cost == bestCost && range > bestRange)) {
        bestValue = value;
        bestDef = def;
        bestIsRemat = canRemat;
        bestCost = cost;
        bestRange = range;
      }
    }
    if (!bestValue)
      break;

    Location loc = bestDef->getLoc();
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : bestValue.getUses())
      uses.push_back(&use);

    if (bestIsRemat) {
      for (OpOperand *use : uses) {
        Operation *user = use->getOwner();
        OpBuilder builder(user);
        Operation *clone = bestDef->clone();
        builder.insert(clone);
        use->set(clone->getResult(0));
      }
      if (bestDef->use_empty())
        bestDef->erase();
      ++rematerialized;
    } else {
      auto vecType = cast<VectorType>(bestValue.getType());
      memref::AllocOp scratch =
          createScratchAllocation(vf.getOperation(), vecType);
      if (!scratch)
        break;
      // Store right after the definition, so the register dies there.
      OpBuilder afterDef(bestDef);
      afterDef.setInsertionPointAfter(bestDef);
      Value zero = afterDef.create<arith::ConstantIndexOp>(loc, 0);
      static const bool kInBounds[] = {true};
      afterDef.create<vector::TransferWriteOp>(
          loc, bestValue, scratch.getResult(), ValueRange{zero},
          ArrayRef<bool>(kInBounds, 1));
      // Reload immediately before each use, behind a VST->VLD barrier.
      auto *ctx = vf.getContext();
      Value padding = nullptr;
      for (OpOperand *use : uses) {
        Operation *user = use->getOwner();
        OpBuilder builder(user);
        Value zeroUse = builder.create<arith::ConstantIndexOp>(loc, 0);
        insertMembarBefore(builder, loc);
        if (!padding) {
          padding = builder.create<arith::ConstantOp>(
              loc, builder.getZeroAttr(vecType.getElementType()));
        }
        auto read = builder.create<vector::TransferReadOp>(
            loc, vecType, scratch.getResult(), ValueRange{zeroUse}, padding,
            ArrayRef<bool>(kInBounds, 1));
        use->set(read.getResult());
      }
      ++spilled;
    }
    totalCost += bestCost;
    live = computeLiveness(block);
  }

  setInt("tle.simd.peakLiveAfter", live.peak);
  setInt("tle.simd.rematerialized", rematerialized);
  setInt("tle.simd.spilled", spilled);
  if (live.peak > model.vectorRegisters)
    vf->setAttr("tle.simd.spillStatus",
                attrBuilder.getStringAttr("unmet"));
  else if (spilled + rematerialized > 0)
    vf->setAttr("tle.simd.spillStatus", attrBuilder.getStringAttr("ok"));
  vf->setAttr("tle.simd.spillCost",
              attrBuilder.getF64FloatAttr(totalCost));
}

} // namespace mlir::triton::simd_scope
