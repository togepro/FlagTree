# TLE explicit SIMD regions

This branch is based on:

- `flagos-ai/flir` PR #100 (`tile.simd_scope`, `tile.simd_yield`,
  `tile.vload`, `tile.vstore`)
- `flagos-ai/FlagTree` PR #1936 (`tle.scope("simd")`, AVE lowering on 950)

It keeps that tensor-form design and adds only the SIMD arithmetic coverage and
tests that the PR does not yet include.

DMA is intentionally **not** extended with a new op or helper surface.  All DMA
usages stay on the existing unified primitives:

- `tle.dsa.copy` (GM↔UB, on-chip copies, and the buffer forms)
- `tl.load` / `tl.store`
- `tle.tile_load` / `tle.tile_store`

If a route is missing, it should be added inside that copy/load/store lowering,
not as a separate DMA IR surface.

## SIMD region design

A logical vector tile is a **builtin ranked tensor**, not a custom register
type:

```python
with tle.scope("simd"):
    av = tle.vload(tle.dsa.subview(a, (off,), (64,), (1,)))
    bv = tle.vload(tle.dsa.subview(b, (off,), (64,), (1,)))
    zv = ((av + bv) * av).to(tl.bfloat16)
    tle.vstore(tle.dsa.subview(z, (off,), (64,), (1,)), zv)
```

- `tile.vload` / `tile.vstore` are explicit UB snapshots; they are only valid
  inside `tile.simd_scope` and require a rank-1 static UB buffer whose shape and
  dtype match the tensor.
- Arithmetic is plain Triton/arith/math IR.  The Ascend pass
  (`CommonIRToHIVM/SimdScope.cpp`) recognises the whitelisted chain and emits
  AVE vector operations.
- The pipeline skips lane-vectorize and optional graph optimize for modules
  containing an explicit SIMD scope, runs `CommonIRToHIVM` early, and outlines
  marked scopes before the 950 binary stage.
- The explicit SIMD region requires Ascend 950 (`compile_on_910_95` and a
  non-SIMT compile mode).

## Extended arithmetic coverage

The PR handles `arith.addf`, `arith.mulf`, and FP32→BF16 `arith.truncf`.  This
branch extends the whitelist with:

| Triton/arith op | AVE op |
| --- | --- |
| `arith.addf` | `ave.hir.vadd` |
| `arith.subf` | `ave.hir.vsub` |
| `arith.mulf` | `ave.hir.vmul` |
| `arith.divf` | `ave.hir.vdiv` |
| `arith.maximumf` / `maxnumf` | `ave.hir.vmax` |
| `arith.minimumf` / `minnumf` | `ave.hir.vmin` |
| `arith.negf` | `ave.hir.vneg` |
| `math.absf` | `ave.hir.vabs` |
| `math.sqrt` | `ave.hir.vsqrt` |

Still restricted to 64-lane FP32 tiles (plus the BF16 store path) and no
loop-carried values, matching the PR’s conservative contract.  Scalar-immediate
forms (a splat such as `x + 3.0`) are not yet in the whitelist; use a tensor
operand for now.

## Validation

- `python/test/tle/integration/test_tle_simd_primitives.py`:
  - 950-only, skipped on 910;
  - checks the tensor chain numerically;
  - checks that the `ttadapter` stage contains `ave.hir.vload`,
    `ave.hir.vadd`, `ave.hir.vmul`, and `ave.hir.masked_store`;
  - includes an extended-arithmetic case for sub/div/max/abs/sqrt.
- Existing `tle.dsa` bridge/arith/slice tests remain the regression baseline on
  910/950.

## Build notes

- PR #1936 bumps the AscendNPU-IR pin to
  `f76cedc689d798ad4ce209a12764c68ebc252d52`; use that upstream commit.
- `TRITON_BUILD_NPUIR=OFF` uses the system CANN `bishengir-compile`; a
  self-contained wheel should use `TRITON_BUILD_NPUIR=ON` so the dialect
  libraries and compiler are pinned together.
- Do not put `$LLVM_SYSPATH/bin` on `PATH` when running kernels; its `ld.lld`
  does not support the CANN `aicorelinux` emulation.
