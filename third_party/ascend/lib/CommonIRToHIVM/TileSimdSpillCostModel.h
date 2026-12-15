//===- TileSimdSpillCostModel.h - Register-spill cost model ---*- C++ -*-===//

#ifndef TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_SPILL_COST_MODEL_H
#define TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_SPILL_COST_MODEL_H

#include "bishengir/Dialect/Scope/IR/Scope.h"

namespace mlir::triton::simd_scope {

/// Apply the register-spill/rematerialization cost model to a lowered SIMD
/// scope and record the decision as `tle.simd.*` attributes on the scope op.
void applySpillModel(scope::ScopeOp vf);

} // namespace mlir::triton::simd_scope

#endif // TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_SPILL_COST_MODEL_H
