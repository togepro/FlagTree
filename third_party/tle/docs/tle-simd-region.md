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
| `arith.addf` / `addi` | `ave.hir.vadd` |
| `arith.subf` / `subi` | `ave.hir.vsub` |
| `arith.mulf` / `muli` | `ave.hir.vmul` |
| `arith.divf` / `divsi` / `divui` | `ave.hir.vdiv` |
| `arith.maxnumf` / `maxsi` | `ave.hir.vmax` |
| `arith.maxui` | unsigned `vmax` |
| `arith.minnumf` / `minsi` | `ave.hir.vmin` |
| `arith.minui` | unsigned `vmin` |
| `arith.andi` / `ori` / `xori` | `ave.hir.vand` / `vor` / `vxor` |
| `arith.shli` / `shrsi` / `shrui` | `ave.hir.vshl` / `vshr` |
| `arith.negf` | `ave.hir.vneg` |
| `math.absf` | `ave.hir.vabs` |
| `math.sqrt` | `ave.hir.vsqrt` |
| `arith.cmpf` / `cmpi` | `ave.hir.vcmp` |
| `arith.select` | `ave.hir.vsel` |

`arith.maximumf` / `minimumf` (the IEEE propagate-NaN forms, requested with
`tl.maximum(..., propagate_nan=ALL)`) are rejected: the AVE `vmax`/`vmin`
machine ops follow the NaN-suppressing maxNum/minNum contract, so only the
`maxnumf`/`minnumf` forms are mapped.  Integer `maxsi`/`minsi` also use
`vmax`/`vmin`; unsigned integers use `vumax`/`vumin`.  Division follows
`AVE_VFDivOp` and requires `i16`/`i32`/`i64`/`f16`/`f32` lanes — `i8` and `bf16`
division is rejected rather than producing an op that fails the AVE verifier.

Scalar-immediate forms such as `x + 3.0`, `x * 2.0`, `x & 0xFF`, or `x << 2`
are handled by recognising the scalar `tt.splat` and materialising an AVE
scalar broadcast; the ordinary vector-vector pattern then applies.  A `tt.splat`
of a runtime scalar that was created before the `tle.scope` block is broadcast
at its use as well.

The element type and lane count are derived from the UB buffer/tensor: f32/i32
use 64 lanes, f16/bf16/i16 use 128, i8 uses 256, and i64 uses 64 (64-bit lanes
span 4096 bits).  A load must cover a whole register, because `vlds` fills one;
a store is an element-granular masked store and may be narrower (the bf16
narrowing path stores 64 of 128 lanes) but never wider.  The loop-carried-value
and nesting restrictions still match the PR.

## Masked and interleaved register access

- `tle.vload(buf, mask)` / `tle.vstore(buf, value, mask)` accept a rank-1
  static `i1` tensor.  Masked loads select the loaded vector against zero
  (`vsel`); masked stores use the AVE masked store.  The predicate can be
  produced inside the scope by `arith.cmpf` / `arith.cmpi`.
- `tle.vintlv(a, b)` / `tle.vdintlv(a, b)` return two tensors and lower to
  `ave.hir.vintlv` / `ave.hir.vdintlv` with `Layout_Change::SPARSE`.  These are
  explicit `tile.vintlv` / `tile.vdintlv` ops because the AVE intrinsic is
  two-register-in/two-register-out, unlike `tl.interleave`/`tl.split`.

Packed-bit predicates are reached through the same two entry points: an `int1`
buffer is a predicate register, so `tle.vload(pred_buf)` / `tle.vstore(pred_buf,
pred)` emit `pld` / `pst` (`ave.hir.vload` and `ave.hir.masked_store` with
`functionType = #ave.func_dist_type<pb*>`).  There is deliberately no
`tle.pld`/`tle.pst`.

| buffer | `tle.vload` | `tle.vstore` |
| --- | --- | --- |
| `f32/f16/bf16/i8/i16/i32/i64` | `vlds` (`+ vsel` with `mask=`) | `vsts` (`masked_store`) |
| `int1` | `pld`, 64/128/256 lanes → pb32/pb16/pb8 | `pst`, density from the predicate lanes |

Element type is the dispatch key because `i1` is not a data element in AVE,
while an `int8` buffer cannot be a predicate key (it is also the 256-lane data
type).  Consequences:

- the predicate buffer must be a whole rank-one allocation; sub-views are
  rejected, since `pld`/`pst` address the packed register from its base;
- `mask=` is meaningless on a predicate buffer and is rejected;
- `tle.dsa.copy`/DMA stays forbidden on `int1` buffers — those would read one
  byte per lane, while `pld`/`pst` touch `lanes/8` bytes;
- the Ascend memory planner sizes an `i1` allocation by bits
  (`constBits = numElements * elementBitWidth`, then bytes = `ceil(bits/8)`),
  so a 64/128/256-lane predicate reserves 8/16/32 bytes — the same window
  `pst` writes.  UB buffers are placed on 32-byte boundaries
  (`kUBAlignSizeInBits = 32 * 8`), which is also the 32-byte window `pld`
  reads from the base address.

## Validation

- `python/test/tle/integration/test_tle_simd_primitives.py`:
  - 950-only, skipped on 910;
  - checks the tensor chain numerically;
  - checks that the `ttadapter` stage contains `ave.hir.vload`,
    `ave.hir.vadd`, `ave.hir.vmul`, and `ave.hir.masked_store`;
  - includes extended arithmetic (sub/div/max/abs/sqrt), scalar immediates,
    integer/bitwise arithmetic, masked load/store, and an IR check for
    `ave.hir.vintlv` / `ave.hir.vdintlv`;
  - checks the `int1` predicate round-trip (`pst` then `pld`) numerically and
    asserts `func_dist_type<pb32/pb16/pb8>` for 64/128/256 lanes.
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
