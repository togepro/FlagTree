# TLE DMA primitives: unifying the TLA DMA surface under `tle.dsa.copy`

Status: design proposal
Scope: all Ascend DMA/MTE/fixpipe directions of `TLA` (`tla.load_gm_to_ub` … `tla.copy`),
expressed through the single TLE entry point `tle.dsa.copy` and one CommonIR op.
Companion to [`TLE_TLA原语兼容.md`](./TLE_TLA原语兼容.md) and
[`TLE_TLA_SIMD_LOADSTORE_DESIGN.md`](./TLE_TLA_SIMD_LOADSTORE_DESIGN.md).
中文版：[`TLE_TLA_DMA_COPY_DESIGN_cn.md`](./TLE_TLA_DMA_COPY_DESIGN_cn.md).

---

## 0. TL;DR (summary)

* TLA's 13 DMA primitives are one **(src space, dst space) route table** × a few
  parameters per route. The user surface is only `tle.dsa.copy(src, dst, ...)`; the
  direction is derived from the two endpoints' address spaces.
* Same principle as SIMD: **logical views decide layout, the compiler owns fractal/ND
  conversion**. Only hardware knobs that cannot be derived from the views (cache policy,
  fixpipe post-processing, L1→L0 transpose) are exposed explicitly.
* All multi-valued knobs are **enums** (`L2CachePolicy`, `ReluMode`, `FixpipeDMAMode`,
  `UBSplitMode`, `SubBlock`, `AtomicKind`); booleans are only real on/off switches
  (`mx_scale`, `transpose`, `split_channels`, `pad_c0`). Every `CopyParams` field defaults
  to `None`; `None` means derive, omit, or hardware default, and validation checks only
  explicitly non-`None` fields.
* `pre_quant` is **not a user parameter**; it is derived from the dtype pair and presence
  of `quant_scale`. `dma_mode` is derived by default from destination view rank/shape
  relative to the source logical shape, with an optional explicit override for ambiguous
  square 2-D views. `transpose` applies only to L1→L0A/B.
* GM views reuse the existing TensorView facility (`tv.tensor_view`, base/unencoded) that is
  now ported to main (`tle.make_tensor_view` / `tle.tile_load` / `tle.tile_store`); there is
  no new GM view type/op and no GM `tile.alloc`. Local endpoints remain `!tile.buf`.
* IR stays one `tile.copy` op; route is derived from endpoint types, and fixpipe options
  are grouped into one `#tile.fixpipe<...>` attribute instead of a dozen mutually
  exclusive optional attributes.
* Lowering is one `route → hivm op` switch: `hivm.load/store/nd2nz/load_scale/copy/
  l12ub/l12bt/l12l0/fixpipe`. Most builders already exist; CommonIR only fills parameters.
* `L1 → FB` has no backend op (TLA itself raises `NotImplementedError`): reserved in the
  route table, rejected with a clear diagnostic.

---

## 1. Inventory: what the 13 primitives actually are

Sources: `triton-ascend/third_party/ascend/language/tla/dma.py`,
`triton-ascend/.../tla/__init__.py`, `AscendNPU-IR/bishengir/python/npuir/tla/dma.py`,
`AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/IR/HIVMDMAOps.td`.

### 1.1 Routes

(TLA/HIVM names below; the TLE surface names are in §3.)

| # | TLA primitive | src → dst | HIVM op | engine/pipe | layout transform | TLA parameters |
|---|---|---|---|---|---|---|
| 1 | `load_gm_to_ub` | GM → UB | `hivm.load` | MTE2 | none | `l2_cache_ctrl` (eviction policy enum) |
| 2 | `store_ub_to_gm` | UB → GM | `hivm.store` | MTE3 | none (`atomic_kind` attr) | none (atomic set by `set_atomic`) |
| 3 | `load_gm_to_l1` | GM → L1 | `hivm.nd2nz` | MTE2 | ND → zN / nZ | `l2_cache_ctrl` (int 0..4), `mode` (must be ND2NZ) |
| 4 | `load_gm_to_l1_mx_scale` | GM → L1 | `hivm.load_scale` | MTE2 | ND → zZ / nN (MX scale fractal) | none (`is_transposed=false`) |
| 5 | `copy_ub_to_l1` | UB → L1 | `hivm.copy` | MTE3?/V | none | none |
| 6 | `copy_l1_to_ub` | L1 → UB | `hivm.l12ub` | MTE1 | NZ → ND | `sub_block_idx` (default 0) |
| 7 | `copy_l1_to_bt` | L1 → BT | `hivm.l12bt` | MTE1 | none | `n` (default `src.shape[-1]`) |
| 8 | `copy_l1_to_fb` | L1 → FB | **none** | — | — | reserved / `NotImplementedError` |
| 9 | `copy_l1_to_l0` | L1 → L0A / L0B | `hivm.l12l0` | MTE1 | zN→zN (A) / zN→nZ (B), optional transpose | `is_transpose` bool (+ partition attrs derived by builder) |
| 10 | `store_l0c_to_gm` | L0C → GM | `hivm.fixpipe` | FIX | `dma_mode` ∈ {NZ2NZ, NZ2ND, NZ2DN} + quant/relu | see 1.2 |
| 11 | `copy_l0c_to_ub` | L0C → UB | `hivm.fixpipe` | FIX | same + `dual_dst_mode`, `sub_block_idx` | see 1.2 |
| 12 | `copy_l0c_to_l1` | L0C → L1 | `hivm.fixpipe` | FIX | same + `channel_split`, `c0_pad_en` | see 1.2 |
| 13 | `tla.copy(src, dst, params=None)` | any of the above | route dispatch | — | — | parity wrapper only |

Notes:
* Route 3 and 4 share `(GM, L1)`; they differ in the destination view/dtype (ND2NZ data vs
  E8M0 scale, 4-D last dim 2, `int8/uint8`). Needs an explicit or clearly unambiguous switch (§3.4).
* `copy_ub_to_l1` on 950 is `hivm.copy`; on older targets UB→L1 may have no native op.
  Keep it as a route; the backend verifier is the authority on target support.
* `hivm.l12l0`'s convenience builder (`L12L0Op(src, dst, is_transposed)`) derives
  `k_part_idx=0, k_part=K, k_part_ceil=K, k_part_loop=1, k_part_actual=K, m=MN` from the
  rank-2 / rank-4 views. CommonIR does not need to carry the partition attrs.
* `hivm.fixpipe` has a shared builder with all fixpipe attrs; `quant_scale` is a Value
  operand, `unit_flag_mode/group_id` are optional attrs.

### 1.2 The fixpipe parameter set (routes 10–12)

| HIVM attr | TLA default | values |
|---|---|---|
| `dma_mode` | `NZ2NZ` | `NZ2NZ`, `NZ2ND`, `NZ2DN` |
| `pre_quant` | `NO_QUANT` | `NO_QUANT`, `F322F16`, `F322BF16`, `S322I8`, `QF322F16_PRE`, `QF322BF16_PRE`, `QF322F32_PRE` (TLA exposes all but `QF322F16_PRE`) |
| `pre_relu` | `NO_RELU` | `NO_RELU`, `NORMAL_RELU`, `LEAKY_RELU`, `P_RELU` |
| `quant_scale` | None | scalar f32 operand |
| `channel_split` | False | L0C→L1 only |
| `c0_pad_en` | True | L0C→L1 only |
| `dual_dst_mode` | `NO_DUAL` | L0C→UB only: `NO_DUAL`, `ROW_SPLIT`, `COLUMN_SPLIT` |
| `sub_block_idx` | `SUB_BLOCK_0` | L0C→UB only: `SUB_BLOCK_0`, `SUB_BLOCK_1` |
| `unit_flag_ctrl` / `group_id` | None | pipeline sync mode; compiler-managed later |

Complete `hivm.hir.fixpipe` signature (`HIVMDMAOps.td:372`) for reference: operands
`src`, `dst`, optional variadic `unit_flag_cond: i1` (enables unit-flag mode when a loop
must run at least once), optional `quant_scale: f32`; attributes `dma_mode`,
`dual_dst_mode`, `sub_block_idx`, `pre_quant`, `pre_relu`, `channel_split`, `c0_pad_en`,
`unit_flag_mode: #hivm.unit_flag[]`, `unit_flag_group_id: i64`. There are no other fixpipe
attributes: the "element-wise add / post-stage ReLU / post-stage quantization" in the op
description are not exposed as IR attributes, and `quant_pre_rnd` exists only in the C++
template call signatures (hard-wired `false`), not in this dialect. `set_atomic` / `set_ctrl`
are separate global `hivm.hir` state ops, not fixpipe attributes (fixpipe has no per-op
atomic attr; TLA's sticky `set_atomic` applies to it only through that global state).

Mapping into TLE: derived by default = `dma_mode` (explicit override allowed for ambiguous square 2-D destinations), `pre_quant`; TLE params = `relu` (`pre_relu`),
`quant_scale`, `split_channels` (`channel_split`), `pad_c0` (`c0_pad_en`), `ub_split`
(`dual_dst_mode`), `ub_sub_block` (`sub_block_idx`); deferred/compiler-managed = `unit_flag_*`
(all three).

### 1.3 Parameter notes (non-fixpipe routes + fixpipe semantics)

* `l2_cache` is **not a cache buffer or an L2 primitive**; the chip has an automatic hardware
  L2 in front of GM. It is only the per-transfer **cache-control field of the GM DMA
  descriptor**: `hivm.load` spells it as `eviction_policy` (`EvictFirst`/`EvictLast`, mapped
  to 0/1 at `HIVMToStandard.cpp:70`; no value 4), while `hivm.nd2nz` uses the raw
  `l2_cache_mode` i32 field (0..4). `cache_policy` therefore applies to GM→UB (`load`) and
  GM→L1 `nd2nz` only; `hivm.load_scale` has no cache field. `NO_ALLOCATE` is our semantic
  label for nd2nz raw value 4 (TLA exposes raw 0..4 and the MLA kernel passes 4 as `KV_L2`
  to avoid allocating streamed-once data in L2); its hardware meaning is not documented in
  the HIVM op/capability schema and must be confirmed on target hardware. Pure hint; default
  = omit (hardware 0).
* `n` (L1→BT): BT is the 4 KiB bias table read by `mmad_l0`. `hivm.l12bt` copies a bias vector
  of **`n` elements** from L1 into BT, converting f16/bf16→f32, f32→f32 or i32→i32. A5
  constraints: constant `n ∈ [1,1024]`, transfer count rounded up to a multiple of 16, L1
  source 32 B aligned, BT 64 B aligned. Default `src.shape[-1]`.
* `mx_scale` only exists on GM→L1 because the microscaling instruction
  `hivm.hir.mmadMxL1` (`mmad_mx`) reads A, B and the E8M0 scale factors **all directly from
  L1** and accumulates to L0C — the A5 ISA has no MX L0 variant (no `MmadMxL0`, no scale
  L0 buffer), so scales never cross the MTE1 edge. `l12l0` only handles f16/bf16/f32 data.
* `atomic` (UB→GM): a per-store **memory update mode** (`NONE/ADD/MAX/MIN`), not a data type.
  The element type/encoding comes from the value view. Hardware: `hivm.store` takes
  `atomic_kind` and lowers it to a descriptor argument (`HIVMToStandard.cpp:1737`); TLA
  instead exposes a global sticky `hivm.hir.set_atomic kind [type]` op that must be reset
  with `NONE`, whose `type` attribute exists only because the global control register needs
  an element-type encoding. TLE uses the per-op `tile.copy atomic` → `hivm.store
  atomic_kind`, so no global state leaks across control flow.
* `pre_quant` (+ `quant_scale`) and `pre_relu` are **independent pipeline stages and can be
  combined** (not mutually exclusive): `FixpipeOp` takes `pre_quant`, `quant_scale`,
  `pre_relu` together, and each capability row independently allows `NO_RELU`/`NORMAL_RELU`
  with any `pre_quant` row.
* `pre_quant` is only the pre-quantization stage mode; it does not require identical source
  and destination dtypes. Direct conversion pairs (`f32→i8/u8`, `i32→f16`, same dtype)
  use `NO_QUANT`; the destination dtype and matching library helper/overload perform the
  conversion. When `quant_scale` is present, TLE v1 derives only the `QF*` modes
  (f32→f16/bf16/f32); other scaled combinations are rejected in v1 (library/capability
  semantics not verified).
* `pre_relu`: the C310 (950) profile only has native rows for `NO_RELU` / `NORMAL_RELU`;
  `LEAKY_RELU` / `P_RELU` exist in the HIVM enum but have no C310 profile row (backend
  capability check governs).
* `quant_scale` presence is allowed on every C310 fixpipe row (`AnyValue<QuantScalePresent>`);
  our derivation still uses it to pick the `QF*_PRE` quantize-and-convert form.
* `channel_split` and `c0_pad_en` are **two independent booleans**, not mutually exclusive;
  both only apply to L0C→L1:
  * `channel_split=true`: inline f32 channel re-tiling (`shouldEnableChannelSplit`: dst f32
    and `elementsPerBlock*2 == 16`); profile restricts it to f32→f32 `NO_QUANT` /
    `QF322F32_PRE`.
  * `c0_pad_en` (default true): hardware C0 padding of the L1 fractal destination (e.g. int8
    channel-merge tail); forwarded only to cbuf cores — GM/UB accept and ignore it. An
    explicit `false` with `NZ2DN` is unconfirmed (capability query marks it a conflict).
* `dual_dst_mode` and `sub_block_idx` **are mutually exclusive**: `FixpipeOp::verify` rejects
  `sub_block_idx` set with `dual_dst_mode != NO_DUAL`. L0C→UB writes into the paired AIV
  sub-block UB(s): `sub_block_idx` picks which one for a single-destination copy; a dual
  mode (`ROW_SPLIT`/`COLUMN_SPLIT`) writes both sub-blocks from one fixpipe, so a single
  target index is meaningless.
* `pre_relu` ordering with `pre_quant`: the hardware fixpipe is a fixed function
  (pre-quant/scale → pre-relu → dst); TLE does not reorder.

### 1.4 What "layout conversion" means per route

The layout change is **part of the route**, not a free user parameter:

* GM→L1 data: ND → zN (or nZ if the consumer requires it). Done by the MTE2 engine in `nd2nz`.
* GM→L1 scale: ND → `SCALEA_zZ` / `SCALEB_nN`, done by `load_scale`.
* L1→UB: zN → ND, done by `l12ub`.
* L1→L0A/L0B: zN (or nZ with `is_transposed`) → zN/nZ; destination determines A vs B.
* L0C→*: `dma_mode` is the only route where **two or more layout outcomes are possible for
  the same (src, dst) pair**. Derive it from the destination view rank and shape relative
  to the source logical shape (§3.3); an explicit `dma_mode` override is accepted for
  ambiguous square 2-D views. `transpose` is not involved.

There is no `NZ2ZN`/`NZ2ZZ`-style enum to add: as established earlier, the destination
address space fixes L0A=zN / L0B=nZ; `is_transposed` is the only knob on L1→L0.

---

## 2. Design principles

1. **One entry point.** `tle.dsa.copy(src, dst, ...)` is the only DMA surface. The direction
   is the pair of buffer address spaces, not the function name.
2. **Views carry extents and logical shape.** No `shape` argument for buffer→buffer; the
   destination view defines the tile (same rule as TLA's `copy_l1_to_l0` and `copy`).
   `shape` is only kept for the legacy pointer-tensor form. GM views reuse the TensorView
   feature ported to main: a GM endpoint is a base unencoded `!tv.tensor_view`; local
   endpoints remain `!tile.buf`. No GM `tile.alloc` or second GM view type/op is
   introduced.
3. **Layout is derived, not passed.** Views are logical; `hivm-infer-data-layout` inserts the
   fractal conversion / chooses zN vs nZ from the consumer and the L1→L0 `transpose` bit.
   Fixpipe `dma_mode` is derived from destination view rank and shape relative to the source
   logical shape, with an optional `CopyParams.dma_mode` override for ambiguous square 2-D
   destinations. **`tle.dsa.alloc` keeps its signature** `(shape, dtype, space)` — no layout
   parameter; it is for local spaces only (no GM/BT/FB allocation promise in v1). A rank-2
   shape is a logical tile (the inference pass materializes the fractal); a rank-4 shape
   with inner `(16, C0)` is already a physical fractal view (`blockedFractalLayout` seeds
   `Fractal` for rank ≥ 4). The existing coarse `#tile.nd/#tile.nz` `layout` attr on
   `tile.alloc` is not used for these routes.
4. **Derive every parameter that can be derived from the views and dtypes** (§3.3), expose
   only the genuine hardware knobs (§3.2). Every multi-valued knob is an enum; booleans are
   only real on/off switches; names say what the knob does. Optional `dma_mode` is the
   escape hatch only for ambiguous/non-derivable fixpipe views.
5. **Verify in CommonIR.** Route/attribute legality and shape/dtype rules live in the
   `tile.copy` verifier, so every frontend (TLE-Struct, TLE-Lite, future CUDA/other) gets the
   same diagnostics. Strict DMA checks are gated to Ascend DMA endpoints (local `!tile.buf`
   spaces plus a base GM `!tv.tensor_view`); existing generic/masked `tile.copy` and pointer
   paths keep their current validation. The Python layer keeps cheap early checks for nicer
   error messages.
6. **Keep the pointer-tensor path.** `tle.dsa.copy(ptr_tensor, buf, shape)` and pointer
   `memref.copy` still lower as today; they are not one of the 13 DMA routes.

---

## 3. Frontend API

### 3.1 Signature

```python
# tle.dsa.copy (ascend backend)
@tl.builtin
def copy(src, dst, shape=None, *, params=None, _semantic=None): ...
```

(`shape` stays the third positional parameter so today's
`tle.dsa.copy(a_ptrs, a_smem, [XBLOCK, YBLOCK])` keeps working; everything new is
keyword-only.)

* `src`, `dst`: an on-chip `tle.dsa` `buffer` (`!tile.buf`) or a base unencoded
  TensorView `tv.tensor_view` for a GM endpoint, or the legacy pointer/pointer-tensor
  `tl.tensor` form. The route is derived from the endpoint spaces: `buffer.space`, with a
  `tv.tensor_view` endpoint meaning GM. The space is required for buffer endpoints.
* `shape`: legacy/compat only, meaningful only for the pointer-tensor path where no view
  carries the extents. Ignored for buffer/TensorView endpoints (the destination view
  defines the tile); passing it with two non-pointer endpoints emits a deprecation warning.
* `params`: optional `tle.dsa.ascend.CopyParams` dataclass (below). Every field defaults
  to `None`; `None` means derive/omit/hardware default.
* `_semantic`: injected by the Triton builtin wrapper, as on every `tle.dsa` primitive.
* `mask` / `other` are **deferred for v1**: they are not parameters of `tle.dsa.copy` until
  `lowerScatteredLoad` / `lowerScatteredStore` wire predication through. Existing generic
  masked `tile.copy` IR remains supported and validated as before.

`inter_no_alias` stays a `tle.dsa.hint(...)` context (existing), not a copy argument; if a
caller still passes the old `inter_no_alias=` keyword, accept it as a deprecated alias for
`tle.dsa.hint(inter_no_alias=...)` for one release. The existing `tle.dsa.tile_copy` stays
as a low-level raw helper that directly emits `tile.copy` with `shape` and
`inter_no_alias`; it is not the route-aware entry and does not grow `CopyParams` fields.

### 3.2 `tle.dsa.ascend.CopyParams` and its enums

The canonical public names are `tle.dsa.ascend.CopyParams` and its enums
(`L2CachePolicy`, `ReluMode`, `FixpipeDMAMode`, `UBSplitMode`, `SubBlock`, `AtomicKind`);
they are vendor-specific and are not re-exported from the vendor-neutral `tle.dsa`
namespace. All fields default to `None`. `None` means "not supplied": the frontend derives
the value, omits the attribute, or applies the hardware default. Route-aware validation
checks only explicitly non-`None` fields, so defaults never make a route fail applicability
checks.

```python
from triton.experimental.tle.language.dsa import ascend

# Canonical names: ascend.CopyParams, ascend.L2CachePolicy, ...
from enum import Enum

class L2CachePolicy(Enum):
    DEFAULT = "default"            # omit the field; hardware default (same encoding as EVICT_FIRST)
    EVICT_FIRST = "evict_first"    # streamed-once data: evict as soon as possible -> 0
    EVICT_LAST = "evict_last"      # reused data: keep it longest in L2       -> 1
    NO_ALLOCATE = "no_allocate"    # do not allocate a missing line in L2     -> 4 (GM->L1 nd2nz only)

class ReluMode(Enum):
    NONE = "none"
    RELU = "relu"                  # hardware NORMAL_RELU
    LEAKY_RELU = "leaky_relu"
    PRELU = "prelu"                # hardware P_RELU

class FixpipeDMAMode(Enum):
    NZ2NZ = "nz2nz"                # keep NZ fractal
    NZ2ND = "nz2nd"                # NZ -> row-major ND
    NZ2DN = "nz2dn"                # NZ -> transposed ND

class UBSplitMode(Enum):
    SINGLE = "single"              # write one AIV sub-block's UB (which: ub_sub_block)
    ROW_SPLIT = "row_split"        # one fixpipe writes both sub-blocks, split rows
    COLUMN_SPLIT = "column_split"  # one fixpipe writes both sub-blocks, split columns

class SubBlock(Enum):
    SUB0 = 0                       # hardware SUB_BLOCK_0
    SUB1 = 1                       # hardware SUB_BLOCK_1

class AtomicKind(Enum):
    NONE = "none"
    ADD = "add"
    MAX = "max"
    MIN = "min"


@dataclass(frozen=True)
class CopyParams:
    # --- GM -> UB / GM -> L1 ---
    cache_policy: L2CachePolicy | None = None
    mx_scale: bool | None = None         # GM->L1: True selects the E8M0 scale route

    # --- L1 -> L0A / L0B ---
    transpose: bool | None = None        # L1->L0A/B only

    # --- L1 -> BT ---
    bias_len: int | None = None          # static elements; None derives static src.shape[-1]

    # --- L0C -> GM / UB / L1 (fixpipe) ---
    dma_mode: FixpipeDMAMode | None = None  # None derives from destination view; explicit = override
    relu: ReluMode | None = None         # all modes exposed; backend capability rejects unsupported
    quant_scale: float | None = None     # None omits the optional f32 operand
    split_channels: bool | None = None   # L0C->L1 only
    pad_c0: bool | None = None           # L0C->L1 only; None keeps hardware default (True)
    ub_split: UBSplitMode | None = None  # L0C->UB only
    ub_sub_block: SubBlock | None = None # L0C->UB only; invalid with a split ub_split

    # --- UB -> GM ---
    atomic: AtomicKind | None = None
```

Validation is route-aware on explicitly set (`not None`) fields: setting a field that does
not apply to the selected route is an error (e.g. `split_channels` on GM→UB). Additional
rules:

* `mx_scale=True` and a non-`None` `cache_policy` conflict on GM→L1 (scale route has no
  cache field); `cache_policy=NO_ALLOCATE` is accepted only for GM→L1 `nd2nz` and rejected
  on GM→UB and `load_scale`. Its value-4 hardware meaning remains a verification item.
* `ub_sub_block` with `ub_split` set to `ROW_SPLIT`/`COLUMN_SPLIT` is rejected.
* `bias_len` must be a compile-time integer in v1 (no runtime tensor); `None` derives from a
  static `src.shape[-1]`; static range/dtype checks are also enforced by the backend.
* `quant_scale` is only valid on L0C fixpipe routes and, for v1, only when it derives one
  of the `QF*_PRE` modes (f32→f16/bf16/f32); other combinations are rejected early.
* `relu` exposes all `ReluMode` values; target capability (`hivm-verify-capability`) rejects
  unsupported modes (C310 profile has `NO_RELU`/`NORMAL_RELU`).
* `dma_mode=None` derives from destination view rank/shape; explicit `dma_mode` overrides
  derivation and is validated against destination rank/shape.

Field applicability:

| field | GM→UB | GM→L1 | UB→GM | UB↔L1 | L1→UB | L1→L0 | L1→BT | L0C→GM | L0C→UB | L0C→L1 |
|---|---|---|---|---|---|---|---|---|---|---|
| `cache_policy` | ✓ | ✓* | | | | | | | | |
| `mx_scale` | | ✓ | | | | | | | | |
| `transpose` | | | | | | ✓ | | | | |
| `bias_len` | | | | | | | ✓ | | | |
| `dma_mode` | | | | | | | | ✓ | ✓ | ✓ |
| `relu` / `quant_scale` | | | | | | | | ✓ | ✓ | ✓ |
| `split_channels` / `pad_c0` | | | | | | | | | | ✓ |
| `ub_split` / `ub_sub_block` | | | | | | | | | ✓ | |
| `atomic` | | | ✓ | | | | | | | |

* GM→L1 `cache_policy` applies only to `nd2nz`; `mx_scale=True` selects `load_scale` and
cannot be combined with `cache_policy`.

**Why `dma_mode` is derived by default and `pre_quant` is not a parameter.** `dma_mode` is
normally determined from the destination view: a rank-4 fractal destination gives `NZ2NZ`;
a rank-2 destination whose shape equals the source logical `[M, N]` gives `NZ2ND`; a rank-2
destination whose shape is the transposed `[N, M]` (non-square) gives `NZ2DN`. A square
rank-2 destination is ambiguous, so an explicit `CopyParams(dma_mode=...)` overrides the
derived mode; `transpose` is never used for fixpipe. `pre_quant` is derived from the dtype
pair and `quant_scale` presence; exposing it would create a second source of truth and force
users to learn hardware encodings. `dma_mode` override exists only because the destination
view can be genuinely ambiguous.

### 3.3 Parameter derivation (the compiler fills these in)

| Derived value | Rule |
|---|---|
| route / engine / pipe | `(src.space, dst.space)` with a GM `tv.tensor_view` counted as GM; pipe is fixed by the HIVM op (§1.1) |
| tile extents | local buffer shape and GM `tv.tensor_view` shape, compared logically; must agree |
| `dma_mode` (fixpipe) | explicit `params.dma_mode` if set; else dst rank 4 fractal → `NZ2NZ`; dst rank 2 with shape `src.logical[M,N]` → `NZ2ND`; dst rank 2 with shape `[N,M]` and non-square → `NZ2DN`; square/ambiguous or unavailable logical source shape → error (require explicit override) |
| `pre_quant` (fixpipe) | dtype pair + `quant_scale` presence. No scale: f32→f16 `F322F16`, f32→bf16 `F322BF16`, i32→i8 `S322I8`; direct-conversion pairs `NO_QUANT` mirroring the HIVM contract (f32→f32, i32→i32/i16/f16, f32→i8/u8); any other pair is rejected by frontend and verifier. With `quant_scale`: f32→f16 `QF322F16_PRE`, f32→bf16 `QF322BF16_PRE`, f32→f32 `QF322F32_PRE`; other pairs error and `QF*` requires the scale operand (v1 restriction). `QF322BF16_PRE` is GM-only in C310 profile |
| `bias_len` (l12bt) | static `src.shape[-1]` when `params.bias_len` is `None`; must be compile-time static in v1 (dynamic rejected) |
| `is_transposed` (l12l0) | `params.transpose` only (default false); no automatic mirrored-shape inference |
| `is_transposed` (load_scale) | always false (only supported value) |
| `dst_continuous` (nd2nz) | contiguous destination (default true) |
| `l2_cache_mode` / `eviction_policy` | `cache_policy`: `DEFAULT`/None omit for both; GM→UB: `EVICT_FIRST`→`EvictFirst` (0), `EVICT_LAST`→`EvictLast` (1), `NO_ALLOCATE` rejected; GM→L1 nd2nz: `EVICT_FIRST`→0, `EVICT_LAST`→1, `NO_ALLOCATE`→4; load_scale has no cache attr and conflicts with non-None `cache_policy` |
| `src_layout` / `dst_layout` | not carried; derived by `hivm-infer-data-layout` from views + L1→L0 `transpose` |

### 3.4 Route disambiguation

Only `(GM, L1)` has two backends. Rules, in order:

1. `params.mx_scale=True` → `hivm.load_scale` (route 4).
2. Otherwise `hivm.nd2nz` (route 3).

Auto-detecting route 4 from `dst.dtype ∈ {int8, uint8}` + 4-D view with last dim 2 is
possible but an explicit flag is safer and makes the IR self-describing. v1 does not
auto-detect.

L1→L0A vs L0B needs no flag: it is the destination address space (`L0A`/`L0B`).
L0C→GM vs UB vs L1 is the destination address space.
L1→BT vs FB is the destination address space (`BT` is added to `MemorySpace`, `FB` is
reserved and rejected with `NotImplementedError`).

### 3.5 Errors

* unknown endpoint spaces or a non-DMA combination → list the supported routes;
* GM endpoint is not a base unencoded `tv.tensor_view` (e.g. an encoded partition/strided/
  gather-scatter view, pointer treated as DMA endpoint, or GM `tile.alloc`) → diagnostic
  naming TensorView base-view requirement;
* `L1→FB` → "no backend operation; deferred";
* dtype/shape constraint violation per route → names the constraint (see appendix B);
* wrong `CopyParams` field for the route → names the field and its allowed routes;
* `mx_scale=True` with non-`None` `cache_policy`, `ub_sub_block` with split `ub_split`, or
  `NO_ALLOCATE` on GM→UB/`load_scale`;
* explicit `cache_policy` on GM→L1 `nd2nz` supported; `quant_scale` outside v1 QF*
  combinations rejected;
* `bias_len` runtime tensor rejected in v1; static range/dtype diagnostics;
* ambiguous square rank-2 fixpipe destination without explicit `dma_mode` → error;
* missing `shape` with pointer-tensor path → ask for a view or `shape`.

### 3.6 Backwards compatibility

Existing `tle.dsa.copy(slot, buf, [BLOCK])` (pointer/pointer-tensor source/target) keeps
working: when an endpoint is a `tl.tensor` pointer/pointer-tensor block, the legacy path is
taken. When endpoints are local buffers / base `tv.tensor_view` / GM view, the new route
table applies. `shape` is ignored for non-pointer endpoints (with a deprecation warning if
passed). Existing `tle.dsa.tile_copy` remains a low-level raw helper that emits `tile.copy`
directly with `shape` and `inter_no_alias`; it does not perform route derivation or accept
`CopyParams`. `mask`/`other` are not exposed on `tle.dsa.copy` in v1; existing generic
masked `tile.copy` IR remains unchanged.

---

## 4. CommonIR representation

### 4.1 One op, route from types

Keep a single `tile.copy` op (`CommonIROps.td`). The route is derived from the endpoint
types — no `direction` attribute:

```mlir
tile.copy %src -> %dst {attrs} : type($src), type($dst)
```

* Local endpoints are `!tile.buf<..., space>` for L1/UB/L0A/L0B/L0C/BT/FB.
* A GM endpoint is a **base unencoded** `!tv.tensor_view<shape, elem, strides>` (the GM
  view facility reused from TensorView; encoded partition/strided/gather-scatter views are
  for `tile.load`/`tile.store`, not DMA copy in v1). TensorView is ported to main.
* Legacy operands remain pointer / pointer-tensor (`!tt.ptr` or tensor of pointers) plus the
  existing `predication` mask/fill operands; GM `tile.alloc` is not used or accepted.
* The route is `(src.space, dst.space)` with a base `tv.tensor_view` counted as GM. If both
  endpoints are local buffers, spaces must differ for the new DMA routes (same-space
  `UB→UB` may map to `hivm.copy` only if explicitly supported; otherwise rejected).

### 4.2 New attributes (same semantic names as `CopyParams`)

```tablegen
// CommonIRAttrDefs.td
def CommonIR_L2CachePolicy  : ...  // default | evict_first | evict_last | no_allocate
def CommonIR_DmaMode        : ...  // nz2nz | nz2nd | nz2dn
def CommonIR_PreQuantMode   : ...  // no_quant | f322f16 | f322bf16 | s322i8 |
                                   // qf322f16_pre | qf322bf16_pre | qf322f32_pre
def CommonIR_ReluMode       : ...  // none | relu | leaky_relu | prelu
def CommonIR_UBSplitMode    : ...  // single | row_split | column_split
def CommonIR_SubBlock       : ...  // sub0 | sub1
def CommonIR_AtomicKind     : ...  // none | add | max | min

def CommonIR_FixpipeParamsAttr : CommonIR_Attr<"FixpipeParams", "fixpipe"> {
  let parameters = (ins
      OptionalParameter<"DmaModeAttr">:$dma_mode,
      OptionalParameter<"PreQuantModeAttr">:$pre_quant,
      OptionalParameter<"ReluModeAttr">:$relu,
      OptionalParameter<"BoolAttr">:$split_channels,
      OptionalParameter<"BoolAttr">:$pad_c0,
      OptionalParameter<"UBSplitModeAttr">:$ub_split,
      OptionalParameter<"SubBlockAttr">:$ub_sub_block);
  let assemblyFormat = "...";
}
```

`quant_scale` cannot live inside an attribute (it may be a runtime scalar, as in TLA), so it
is an **optional `f32` operand** on `tile.copy` (only fixpipe routes). `bias_len` stays a
static `i64` attribute in v1; a runtime value is deferred.

`tile.copy` attributes after this change:

| attr | used by | note |
|---|---|---|
| `engine` | all (optional) | informational; derived from route if absent |
| `transpose` | L1→L0A/B only | existing UnitAttr; no fixpipe use |
| `cache_policy` | GM→UB, GM→L1 nd2nz | `CommonIR_L2CachePolicy`; default omitted (`DEFAULT`); `NO_ALLOCATE` nd2nz only |
| `mx_scale` | GM→L1 | UnitAttr (route 4); conflicts with `cache_policy` |
| `bias_len` | L1→BT | static i64 attr (compile-time only in v1); frontend fills static `src.shape[-1]` default |
| `atomic` | UB→GM | `CommonIR_AtomicKind` → `hivm.store atomic_kind` |
| `fixpipe` | L0C→{GM,UB,L1} | `#tile.fixpipe<...>` includes derived or explicit `dma_mode` |
| `quant_scale` | L0C→{GM,UB,L1} | **optional f32 operand**, not an attr; fixpipe only |
| `src_layout`, `dst_nz_layout` | legacy | keep optional, do not require; layout comes from `hivm-infer-data-layout` |
| `comment` | all | existing |
| `inter_no_alias` | all | existing hint |

Rationale for grouping fixpipe params: they are fixpipe-only attributes that never apply to
any other route; a typed sub-attribute keeps `tile.copy`'s verifier readable and lets the
lowering map it 1:1 to `hivm.fixpipe`'s builder. One op keeps "one copy primitive" in
CommonIR and one lowering switch.

#### 4.2.1 Exact `tile.copy` operand/parser schema and compatibility

* `CopyOp` keeps one unfragmented variadic trailing operand group (`extra`) rather than
  `AttrSizedOperandSegments`. This preserves pre-existing generic two-operand
  `"tile.copy"` IR without requiring `operandSegmentSizes`; predication operands are ranked
  tensors and an optional trailing `f32` operand is the fixpipe `quant_scale`.
  `getPredication()` / `getQuantScale()` slice that group, while `getMask()` / `getOther()`
  keep their old semantics.
* Custom parser/printer keeps the current `src -> dst` form and legacy `mask`/`other`
  predication form; it additionally accepts/prints an optional `quant_scale(%q : f32)` group
  for fixpipe routes. The parser reads attributes into a `NamedAttrList`, validates inherent
  attributes through the generated `setPropertiesFromAttr` conversion (rejecting invalid
  enum/type/unit values with a parser diagnostic), preserves discardable attributes, and
  rejects duplicate `#tile.fixpipe` parameter keys.
* `bias_len` is an `i64` static attr (not an operand) in v1; `dma_mode` lives inside
  `#tile.fixpipe<dma_mode=...>`.
* The CommonIRToHIVM pass guard checks `getPredication()` / `getQuantScale()` explicitly, so
  a valid fixpipe `quant_scale` operand is not reported as a masked copy.
* Verifier gating: strict route/dtype/shape checks run only for Ascend DMA endpoints
  (on-chip `!tile.buf` spaces plus a base unencoded GM `!tv.tensor_view`, with no legacy
  pointer/predication). Any encoded `!tv.tensor_view` endpoint is rejected explicitly by the
  verifier, Python frontend, and lowering. Generic/masked CUDA-style `tile.copy` on non-Ascend
  buffer spaces and legacy pointer paths keep their existing validation; DMA-only
  attrs/operands (`fixpipe`, `mx_scale`, `cache_policy`, `atomic`, `bias_len`, `quant_scale`,
  etc.) on a legacy pointer path are rejected.

### 4.3 Verifier rules (in `CopyOp::verify`)

Route-independent (for DMA endpoints):
* endpoint shapes are `!tile.buf` (local) and/or a base unencoded `!tv.tensor_view` (GM);
  legacy pointer/pointer-tensor forms are separate and do not mix with DMA-only attrs;
  static TensorView shape dimensions must be positive (rejected by frontend, verifier, and
  lowering);
* `src.dtype == dst.dtype` except fixpipe destination conversions where the dtype pair must
  be legal for the derived/selected `pre_quant` (or same dtype with `NO_QUANT`);
* `src.space != dst.space` for DMA routes (same-space copies are UB→UB `hivm.copy` or
  rejected);
* TensorView endpoints may not mix with legacy pointer/pointer-tensor endpoints;
* `quant_scale` present only on L0C fixpipe routes and only for v1-supported QF* derivations;
* `bias_len` static attr with compile-time `1..1024`; `dma_mode`, if explicit, consistent
  with destination rank/shape; `NO_ALLOCATE` only with GM→L1 nd2nz; `mx_scale` and
  `cache_policy` mutually exclusive;
* UB→UB local copies follow the same shape check; mixed DMA/non-on-chip buffer endpoints and
  same-space non-Ascend buffer copies are rejected (generic cross-space non-Ascend copies and
  legacy pointer/pointer-tensor paths stay on the legacy validation path).

Route-specific (mirrors TLA's frontend checks; see appendix B):
* GM→UB / UB→GM: matching logical shape; last-dimension stride must be 1 for all ranks
  (including rank-1); 32-byte burst alignment (UB side). Static stride constants carried by
  `tv.make_tensor_view` are validated in the verifier and frontend.
* GM→L1 `nd2nz`: `dst.space == L1`; GM base view rank 2 with contiguous last dim; dst either
  logical rank 2 (layout pass materializes fractal) or physical rank 4 `[*,*,16,C0]` with
  `C0 = 8` for f32, `16` for f16/bf16, `32` for fp8; dtype ∈ {f16, bf16, f32} (+ fp8
  experimental); f32 32B alignment.
* GM→L1 `load_scale`: `mx_scale` set; no `cache_policy`; `int8/uint8`; src logical
  `(rows, K//32)`, dst 4-D `(rows//16, (K//32+1)//2, 16, 2)` (or accepted logical shape);
  contiguous K.
* UB→L1: matching dtype (950: f16/bf16/f32), contiguous last dim, 32B alignment.
* L1→UB: f16/bf16/f32; dst ND contiguous last dim; 32B alignment; L1 blocks non-overlapping.
* L1→BT: dtype check; static `bias_len` present (frontend fills static default).
* L1→L0A/B: matching dtype ∈ {f16, bf16, f32}; K, M/N multiples of 16; rank 2 or physical
  rank 4 with inner `(16, C0)`; L0A logical `[M,K]`, L0B logical `[K,N]`;
  `transpose` only here.
* L0C→{GM,UB,L1}: `src.space == L0C`; source shape rank-2 positive or rank-4 fractal ending
  in `16x16` (validated regardless of explicit `dma_mode`); `fixpipe` attr present when needed;
  `dma_mode` derived from dst rank/shape (explicit override allowed, validated consistent);
  rank-2 destination: shape equals source logical `[M,N]` → `NZ2ND`, transposed `[N,M]`
  non-square → `NZ2DN`; rank-4 fractal destination → `NZ2NZ`; square ambiguous requires
  explicit override. `ub_sub_block` rejected when `ub_split != SINGLE`;
  `split_channels`/`pad_c0` only L0C→L1; NZ2NZ destination block stride ≤ 65535 elements;
  `relu`/`quant_scale` passed through capability checks.

Adding `BT` to `CommonIR_MemorySpace` (`bt`), plus `FB` (`fb`, reserved) is required for the
route to be nameable; `mapMemSpaceToHIVM` maps them to `hivm::AddressSpace::BiasBUF` /
`FixBUF`. The Python `AddressSpace` binding in `ascend_ir.cc` and `tle.dsa.ascend` constants
must expose them too, and `attrToMemSpace` in `tle_ir.cc` must not silently fall back to UB
for unknown spaces. `tile.alloc` in GM/BT/FB is not promised in v1: use base TensorView for
GM and typed buffer/view arguments for BT/FB until allocation lowering is verified on a
C310/A5 target (Ascend950 or Ascend910_95). Current available validation hardware is
C220/Ascend910B only, which is a different family and cannot validate A5-only paths; keep
those paths covered by IR/build-level tests until a C310/A5 machine is available.

**Verification split — who checks what.** The `tile.copy` verifier and the TLE frontend only
check **target-independent** contracts: route legality from address spaces, attribute
legality, dtype/shape/alignment-relation consistency. **Architecture support is owned by the
backend (AscendNPU-IR)**, which has the target context:
* target-independent op verifiers (`FixpipeOp::verify`, …);
* the target-dependent capability pass `hivm-verify-capability` (`VerifyCapabilityOpInterface`
  + `Target/.../*CapabilityProfile.td` tables, e.g. `Target/NPU/DMA/Fixpipe/`) reading
  `#hacc.target` from the module;
* conversion-time target checks (`hacc::utils::isAscend950` in `HIVMToStandard` — e.g.
  `L12L0OpToLibraryCallPattern` rejects non-A5 targets, `L12BTOp` likewise);
* `hivm-infer-data-layout` for layout-conversion legality.

Do not duplicate the capability tables in TLE/CommonIR: `tile.copy` IR carries no target, and
the backend profiles are maintained together with the hardware. The frontend may keep a cheap
early gate where the compile options are visible at trace time (as the SIMD scope does with
`compile_on_910_95`), but it must not be the authority.

### 4.4 Relationship to `tile.load` / `tile.store` and TensorView

TensorView is the shared GM view layer: `tile.load` / `tile.store` remain the
tensor-producing GM↔local API (used by `tle.tile_load` / `tile.store` with base/encoded
`tensor_view` and indices), while DMA `tile.copy` consumes the unencoded base view. The
TensorView feature is ported to main; do not introduce a parallel GM view type. Verifiers
check that load/store payload shape/dtype and index count/kinds match the view tile,
partition/strided `dim_map` is a full permutation, and static metadata on
`make_tensor_view` agrees with its size/stride operands; `CommonIRToHIVM` fails if any
view-backed `tile.load`/`tile.store` remains unlowered.

In v1, keep `tile.load` / `tile.store` lowering unchanged and share only a
route-classification/dispatch helper with `TileCopyToHIVM`; do not rewrite them into
`tile.copy`. `tile.load` GM→L1 via the nd2nz route and `tile.store` L0C→GM migration remain
deferred and should reuse the helper when done.

---

## 5. Lowering path

### 5.1 Stage map

```
frontend:  tle.dsa.copy(src, dst, params=...)         (route/derive/validate)
   │       → tile.copy %src -> %dst {cache_policy, mx_scale, transpose, bias_len,
   │                                  atomic, fixpipe<...>} [quant_scale operand]
   │         GM endpoint is a base !tv.tensor_view; local endpoints are !tile.buf
   ▼
CommonIR:  tile.alloc / tile.subview → memref alloc / subview (existing)
   │       TensorView base view → GM memref (reuse TensorView legalization)
   │       tile.copy verifier (per-route rules, strict Ascend gating)
   ▼
lowering:  CommonIRToHIVM::TileCopyToHIVM  — dispatch on endpoint spaces
   │       → hivm.load | hivm.store | hivm.nd2nz | hivm.load_scale | hivm.copy
   │         | hivm.l12ub | hivm.l12bt | hivm.l12l0 | hivm.fixpipe
   ▼
HIVM:      hivm-infer-data-layout  → fractal shapes, zN/nZ, insert nd2nz/convert_layout
           hivm-plan-memory / flatten / convert-hivm-to-std → library calls
```

### 5.2 Per-route lowering

| route | builder call in `TileCopyToHIVM` | notes |
|---|---|---|
| GM→UB | `hivm::LoadOp(res, srcMem, dstMem)` + set `eviction_policy` | GM endpoint from base `tv.tensor_view`; `cache_policy` → `EvictionPolicyAttr` (`EVICT_FIRST`→EvictFirst, `EVICT_LAST`→EvictLast; `DEFAULT` omit; `NO_ALLOCATE` rejected) |
| UB→GM | `hivm::StoreOp(res, srcMem, dstMem)` + set `atomic_kind` | GM endpoint from base `tv.tensor_view` |
| GM→L1 | `hivm::ND2NZOp(res, srcMem, dstMem, dst_continuous)`; set `l2_cache_mode`, `init_out_buffer` as needed | `cache_policy` → `l2_cache_mode` (0/1/4); `dst_continuous` default unit; `mx_scale=True` + `cache_policy` error |
| GM→L1 scale | `hivm::LoadMXScaleOp(TypeRange{}, srcMem, dstMem, is_transposed=false)` | no cache attr |
| UB→L1 | `hivm::CopyOp(res, srcMem, dstMem)` | |
| L1→UB | `hivm::L12UBOp(res, srcMem, dstMem, sub_block_idx=0)` | sub_block default |
| L1→BT | `hivm::L12BTOp(res, srcMem, dstMem, bias_len_const)` | static `bias_len` attr materialized as constant `index` operand; dynamic rejected v1 |
| L1→L0A/B | `hivm::L12L0Op(srcMem, dstMem, is_transposed)` (convenience builder) | builder computes `k_part_*`, `m`; only route using `params.transpose` |
| L0C→{GM,UB,L1} | `hivm::FixpipeOp(res, srcMem, dstMem, dma_mode, dual_dst_mode, sub_block_idx, pre_quant, pre_relu, channel_split, c0_pad_en, quant_scale)` | `dma_mode` derived from dst rank/shape or explicit override; map `relu`→`pre_relu`, `split_channels`→`channel_split`, `pad_c0`→`c0_pad_en`, `ub_split`→`dual_dst_mode`, `ub_sub_block`→`sub_block_idx`; omit `sub_block_idx` attr when dual != NO_DUAL; fill only attrs for that dst space |
| ptr → buf / buf → ptr | `memref.copy` (existing) | legacy pointer path unchanged |
| ptr tensor ↔ buf | `triton::load/store` (existing) | legacy pointer-tensor path unchanged |

Pointers / lowered operands:
* `getAsMemRef` converts `!tile.buf` with `mapMemSpaceToHIVM`. A base `tv.tensor_view` GM
  operand lowers through the shared TensorView pointer legalization
  (`commonir-tv-ptr-legalize`); its runtime sizes/strides are materialized into a concrete GM
  memref with `memref.reinterpret_cast`, then dead `tv.make_*_view` ops are erased. Encoded
  views are rejected rather than treated as dense GM views.
* Dense/payload DMA lowering guards zero-length transfers (`scf.if` over positive valid
  lengths) and clips each dimension to the intersection with `[0, extent)`, carrying
  per-dimension tile offsets so negative-origin strided views retain their in-bounds suffix
  and empty tiles pad/skip instead of issuing negative-offset or zero-length HIVM DMA.
* `CommonIRToHIVM` diagnoses/signals pass failure for residual view-backed load/store and
  tile.copy ops (or generic non-on-chip buffer operations) rather than aborting later.
* Extend `mapMemSpaceToHIVM` for `BT`/`FB` (`BiasBUF`/`FixBUF`) and expose them in
  `ascend_ir.cc` / `tle_ir.cc`; do not allocate GM/BT/FB via `tile.alloc` in v1 (BT/FB
  allocation lowering unverified; tests may use typed buffer arguments/views).
* For `L12L0Op`, the convenience builder requires static rank-2 or rank-4 memrefs and the
  HIVM address spaces (`cbuf`, `ca`, `cb`); the rank-2 logical form is accepted and the
  layout pass converts later. (Verify with `l12l0-layout.mlir`-style tests.)
* `fixpipe` attrs: build only applicable attrs; omit `sub_block_idx` when `dual_dst_mode !=
  NO_DUAL`; if `dma_mode` was derived, materialize it explicitly or rely only after checking
  builder defaults; `pad_c0=None` leaves hardware default true; `relu`/`quant_scale` passed
  through; builder/capability verifies target support.

### 5.3 Layout inference is the only place that knows fractals

Do **not** translate `dma_mode` into physical shapes in CommonIR. Emit logical views and
let `hivm-infer-data-layout` map:
* `L12L0Op` declares target layouts: src = `is_transposed ? nZ : zN`, dst = `L0A ? zN : nZ`.
* `ND2NZOp` is the ND→zN/nZ producer.
* `L12UBOp` / `fixpipe` are handled by their own op semantics / layout interfaces.
* `tile.copy` must not force `src_layout`/`dst_nz_layout`; the old `#tile.nd/#tile.nz` enum
  is too coarse to describe `zN/nZ/zZ/nN` anyway.

**Which op anchors the L1 layout** (checked against the op interfaces):
* `MmadL1Op` / `BatchMmadL1Op` / `MmadMxL1Op` implement `OpLayoutInterface`
  (`getOperandsTargetLayout`: A = `transpose_a ? nZ : zN`, B = `transpose_b ? nZ : zN`,
  C = zN). For the direct-from-L1 dot flow the **dot op** anchors the L1 layout and the pass
  rewrites the producing GM→L1 copy into nd2nz accordingly; there is no L1→L0 copy in this flow.
* `MmadL0Op` is **not** an `OpLayoutInterface` anchor: it fixes physical L0A zN / L0B nZ and
  carries no operand-layout requirement. The anchor at the L0 edge is `L12L0Op` itself
  (`getOperandsTargetLayout`: src = `is_transposed ? nZ : zN`, dst = `L0A ? zN : nZ`), and the
  L1 target layout is propagated backwards from there. So in an L1→L0→mmad_l0 flow the L1
  layout comes from the **copy's `transpose` bit** (which a `tl.dot` lowering sets from its
  `transpose_a/b`, or the user sets via `CopyParams(transpose=...)`; there is no automatic
  mirrored-shape inference), not from `mmad_l0`.

### 5.4 Synchronization and core placement

* Copy ops do not insert synchronization. `tle.dsa.pipe` / `tile.set_flag/wait_flag` handle
  cross-engine dependencies; `unit_flag_ctrl` (fixpipe) is a future compiler-managed
  pipeline optimization, not a v1 user knob.
* Routes 3–13 execute on the cube/MTE1/MTE2/FIX engines. Where the operation sits in
  `tle.scope` (cube vs vector) must match TLA's rules (`tla.scope.cube()` for cube routes).
  The existing `engine` attr can carry the intended engine for diagnostics; the HIVM op's
  `OpPipeTrait` is the source of truth for the pipe.

---

## 6. Parameter summary: derived vs explicit vs deferred

All `CopyParams` fields default to `None`; `None` means derive/omit/hardware default.

| category | parameters |
|---|---|
| **always derived** (no API) | route, pipe/engine, tile extents, `pre_quant` (dtype pair + `quant_scale` presence; direct pairs `NO_QUANT`), `bias_len` static default (from static src shape), `is_transposed` for load_scale, layouts (zN/nZ/zZ/nN), `dst_continuous` |
| **derived by default, explicit override** | `dma_mode` (fixpipe; derived from destination rank/shape; override required/available for ambiguous square 2-D) |
| **explicit, semantic** | `transpose` (L1→L0 only), `mx_scale` (GM→L1), `atomic` (UB→GM), `bias_len` static override (L1→BT), `dma_mode` override |
| **explicit, tuning/fusion** | `cache_policy`, `relu` (all modes exposed; backend capability filters), `quant_scale` (v1 QF* derivations only), `split_channels`, `pad_c0`, `ub_split`, `ub_sub_block` |
| **deferred** | `unit_flag_ctrl`/`unit_flag_group_id` (compiler-managed with pipe scheduling), L1→FB, non-NORM nd2nz modes, dynamic/runtime `bias_len`, `mask`/`other` on `tle.dsa.copy`, GM→UB `NO_ALLOCATE` (backend `hivm.load` extension), `tile.load`/`tile.store` migration to DMA routes, GM/BT/FB `tile.alloc` |

What we deliberately do **not** copy from TLA:
* per-route Python functions (`load_gm_to_l1`, `store_l0c_to_gm`, …) — one `tle.dsa.copy`;
* the 8 `*Params` classes — one `CopyParams` dataclass with route-aware validation;
* `tla.set_atomic` global state — a per-copy `atomic` attribute (hardware `hivm.store` has
  `atomic_kind`; `set_atomic` can remain as compatibility hook if needed);
* `tla.set_ctrl` — hardware control bits, out of scope (keep raw op if needed).

---

## 7. Milestones, risks, open questions

### 7.1 Milestones

| M | content | exit |
|---|---|---|
| **M0 (done)** | Port/reuse TensorView base GM views to main; define base unencoded `tv.tensor_view` as GM DMA endpoint; no new GM view op | base GM view lowering / legalization tests |
| **M1** | CommonIR: add `BT`/`FB` to `MemorySpace`, fixpipe attrs, `tile.copy` operand/parser schema and verifier (with strict Ascend gating); frontend `CopyParams` all-`None` fields + enums + route derivation/validation for routes 1, 2, 5, 6, 9; lowering switch/builders | GM↔UB, UB↔L1, L1→UB, L1→L0A/B tests; legacy pointer tests unchanged; `l12l0` transpose test |
| **M2** | routes 3, 4, 7, 10–12 (`nd2nz`, `load_scale`, static `l12bt`, fixpipe with derived/explicit `dma_mode` and `pre_quant` incl. direct `NO_QUANT` pairs) | per-route unit tests; fixpipe L0C→GM NZ2ND + f32→bf16; static bias_len ranges; `NO_ALLOCATE` only nd2nz |
| **M3** | tuning/fusion knobs (`cache_policy`, `relu`, `quant_scale`, `split_channels`, `pad_c0`, `ub_split`, `ub_sub_block`), route-aware diagnostics; full route matrix; keep `tile.load/store` unchanged and share route-classification helper | full route matrix covered; capability/IR tests pass on A5 target if available |
| **M4** | `unit_flag` with pipe scheduling; `L1→FB`; `NO_ALLOCATE` on GM→UB; dynamic `bias_len` (requires upstream backend change); `mask`/`other` pointer path; migration of `tile.load/store` GM→L1 / L0C→GM | deferred |

### 7.2 Risks

1. **TensorView port dependency (resolved on main).** GM DMA endpoints reuse the ported
   TensorView dialect/frontend/lowering (`commonir-tv-ptr-legalize`). Do not add a parallel
   GM view.
2. **`tile.load`/`tile.store` duplication.** They currently lower straight to
   `hivm.load/store` and ignore the route table. v1 keeps them unchanged and shares only a
   route-classification/dispatch helper; migration is deferred so semantics do not change.
3. **Layout inference for cube/950 routes.** `l12l0-layout.mlir` verifies logical rank-2 →
   physical rank-4 on A5; ensure the flagtree pipeline runs `hivm-infer-data-layout` after
   CommonIR lowering (it runs inside the regbase pipeline on 950 already; verify ordering
   with the `tile.*` → `hivm.*` pass). Target validation requires a C310/A5 machine
   (Ascend950 or Ascend910_95). The currently available C220/Ascend910B machine is a
   different family and cannot validate A5-only lowering; use IR/build-level tests and
   C220-supported subsets until C310/A5 hardware is available.
4. **`fixpipe` verifier/derivation constraints**: NZ2NZ 4-D destination, block stride ≤ 65535,
   square 2-D ambiguity, quant_scale restriction, and direct `NO_QUANT` pairs; mirror cheap
   checks in CommonIR and let capability profile own the rest.
5. **`dma_mode` default differs from TLA's default `NZ2NZ`**: derived model chooses
   `NZ2ND` for matching 2-D destination and `NZ2NZ` for 4-D fractal destination; explicit
   override covers ambiguous/forced modes. Document in migration note.
6. **`cache_policy` encoding and `NO_ALLOCATE`:** `hivm.load eviction_policy` has only
   0/1; `hivm.nd2nz l2_cache_mode` is raw 0..4. `NO_ALLOCATE` (value 4) is exposed but only
   for GM→L1 nd2nz; its hardware meaning is unverified pending A5 validation.
7. **BT/FB allocation semantics**: `BiasBUF`/`FixBUF` address spaces are annotation/ABI
   sensitive; do not promise GM/BT/FB `tile.alloc` in v1. Verify BT buffer construction and
   lowering on A5 hardware/IR tests before exposing allocation.

### 7.3 Open questions and resolved decisions

Resolved in this revision:
1. GM operand representation: reuse TensorView base `tv.tensor_view` (ported to main);
   no GM buffer allocation/new view op; legacy pointer paths remain.
2. `CopyParams` fields: all default `None`; validation checks only explicitly set fields.
3. `tle.dsa.copy` `shape`: optional third positional arg kept for legacy; ignored with
   deprecation warning for buffer/TensorView endpoints.
4. `dma_mode`: derived from destination rank/shape; optional explicit override for
   ambiguity; `transpose` L1→L0A/B only; no auto-transpose.
5. `pre_quant`: derived, including direct `NO_QUANT` pairs; `quant_scale` restricted to QF*
   derivations in v1; `relu` exposes all values (backend capability filters).
6. `bias_len`: static/compile-time in v1; range `1..1024`; dynamic deferred.
7. `cache_policy`/`mx_scale`: cache only GM→UB and GM→L1 nd2nz; conflicts with mx_scale on
   GM→L1; `NO_ALLOCATE` exposed only for nd2nz.
8. `tle.dsa.tile_copy`: kept as low-level raw helper emitting `tile.copy`; not route-aware.
9. `mask`/`other`: deferred for `tle.dsa.copy`; existing generic masked `tile.copy` IR stays.
10. `tile.load`/`tile.store`: unchanged lowering in v1; share dispatch helper only.

Still deferred / verification-dependent: `unit_flag`, L1→FB, `NO_ALLOCATE` semantics,
dynamic `bias_len` (upstream backend), mask/other lowering, GM/BT/FB allocation, TensorView
port availability, and C310/A5 hardware validation (currently only C220/Ascend910B is
available, so A5-only routes are validated at IR/build level and C220 subsets only).

---

## Appendix A — route table (copy/paste reference)

GM endpoints are base unencoded `!tv.tensor_view`; local endpoints are `!tile.buf`.

| src | dst | HIVM op | CommonIR attr set | derived by |
|---|---|---|---|---|
| GM view | UB | `hivm.load` | `cache_policy?` | route |
| UB | GM view | `hivm.store` | `atomic?` | route |
| GM view | L1 | `hivm.nd2nz` | `cache_policy?` | route, dst view; conflicts with `mx_scale` |
| GM view | L1 (scale) | `hivm.load_scale` | `mx_scale` only | route, dtype/shape; no cache attr |
| UB | L1 | `hivm.copy` | – | route |
| L1 | UB | `hivm.l12ub` | – | route |
| L1 | BT | `hivm.l12bt` | `bias_len?` static | route, static src shape |
| L1 | FB | none | – | rejected |
| L1 | L0A | `hivm.l12l0` | `transpose?` | route; explicit only |
| L1 | L0B | `hivm.l12l0` | `transpose?` | route; explicit only |
| L0C | GM view | `hivm.fixpipe` | `fixpipe<...>` (+ `quant_scale` operand?) | route, dst rank/shape, dtype pair |
| L0C | UB | `hivm.fixpipe` | `fixpipe<...>` (+ `quant_scale` operand?) | route, dst rank/shape, dtype pair |
| L0C | L1 | `hivm.fixpipe` | `fixpipe<...>` (+ `quant_scale` operand?) | route, dst rank/shape, dtype pair |
| GM ptr | UB | `memref.copy` | legacy | existing |
| UB | GM ptr | `memref.copy` | legacy | existing |
| ptr tensor | UB | `triton.load` + `hivm.copy` | predication (mask/other) | existing |
| UB | ptr tensor | `triton.store` | predication | existing |

## Appendix B — per-route frontend constraints (from TLA docstrings, to mirror in the verifier)

* **GM→UB**: same dtype; destination burst 32B aligned; view shapes compatible.
* **UB→GM**: same dtype; use `atomic` for atomic add/max/min.
* **GM→L1 ND2NZ**: f16/bf16/f32 (fp8 experimental); GM base view ND with contiguous last
  dim; f32 effective addresses / row stride / width 32B aligned; dst L1 in NZ, physical
  `(N/C, M/16, 16, C)` with C=8 f32, 16 f16/bf16, 32 fp8. `cache_policy` maps to
  `l2_cache_mode`; `NO_ALLOCATE` allowed only here on nd2nz; conflicts with `mx_scale=True`.
* **GM→L1 scale**: dst dtype int8/uint8; src logical `(rows, K//32)` contiguous in K; dst
  4-D `(rows//16, (K//32+1)//2, 16, 2)`; no cache config.
* **UB→L1** (950): matching f16/bf16/f32; compatible physical layouts; contiguous last dim;
  32B-aligned addresses/width/stride.
* **L1→UB**: matching f16/bf16/f32; NZ src contiguous `(16, C)` blocks, non-overlapping;
  ND dst contiguous last dim; 32B alignment.
* **L1→BT**: static `bias_len` defaults to `src.shape[-1]`; runtime value rejected in v1;
  backend checks dtype/layout and static `1..1024`.
* **L1→L0A/B**: matching f16/bf16/f32; logical L0A `[M,K]`, L0B `[K,N]`; physical `(16, C0)`
  inner, C0 = 16 f16/bf16, 8 f32; K and M/N multiples of 16; no rounding/zero-fill.
* **L0C→GM/UB/L1**: L0C src f32/i32; `dma_mode` derived from destination rank/shape
  (NZ2NZ rank-4 fractal; NZ2ND matching 2-D shape; NZ2DN transposed non-square 2-D;
  square ambiguous needs explicit override); `pre_quant` derived, including direct
  `NO_QUANT` pairs f32→i8/u8, i32→f16, same dtype; `quant_scale` only v1 QF*
  derivations; `relu` all modes exposed with capability filtering; L0C→UB NZ2NZ requires
  4-D blocked destination and block stride ≤ 65535; `split_channels`/`pad_c0` only L0C→L1;
  `ub_split`/`ub_sub_block` only L0C→UB; omit `sub_block_idx` when dual split.

## Appendix C — file/symbol index

| symbol | path |
|---|---|
| TLA DMA frontend (docs + checks) | `triton-ascend/third_party/ascend/language/tla/dma.py` |
| TLA DMA op mapping | `AscendNPU-IR/bishengir/python/npuir/tla/dma.py` |
| HIVM DMA ops | `AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/IR/HIVMDMAOps.td` |
| `L12L0Op` builder / layout interface | `.../lib/Dialect/HIVM/IR/HIVMMacroOps.cpp:2152`, `:2225` |
| `l12l0` lowering / layout test | `.../lib/Conversion/HIVMToStandard/regbase/HIVMToStandard.cpp:395`, `.../test/Dialect/HIVM/l12l0-layout.mlir` |
| Fixpipe capability profile | `.../include/bishengir/Target/NPU/DMA/Fixpipe/FixpipeCapabilityProfile.td` |
| `hivm-verify-capability` pass | `.../include/bishengir/Dialect/HIVM/Transforms/Passes.td:2167` |
| CommonIR copy op | `flagtree/third_party/flir/include/mlir-ext/Dialect/CommonIR/IR/CommonIROps.td:239` |
| CommonIR copy verifier | `flagtree/third_party/flir/lib/Dialect/CommonIR/IR/CommonIROps.cpp:162` |
| CommonIR → HIVM lowering | `flagtree/third_party/ascend/lib/CommonIRToHIVM/CommonIRToHIVM.cpp:362` |
| TensorView dialect / base GM view | `flagtree/third_party/flir/include/triton-shared/Dialect/TensorView/IR/` |
| TensorView pointer legalization | `commonir-tv-ptr-legalize` / TensorView conversion passes |
| TLE frontend copy / params | `flagtree/python/triton/experimental/tle/language/dsa/ascend/{compat,semantic}.py` |
| TLE frontend builder binding | `flagtree/third_party/ascend/tle_dsa/tle_ir.cc:525` (also `attrToMemSpace`) |
| Python address-space binding | `flagtree/third_party/ascend/ascend_ir.cc` (AddressSpace enum) |
| memory-space mapping | `CommonIRToHIVM.cpp:100` (`mapMemSpaceToHIVM`) |
| TensorView port | `python/triton/experimental/tle/language/{tile.py,dsa/ascend/{compat,semantic}.py}`, `third_party/ascend/lib/CommonIRToHIVM/TensorView*.cpp`, ported to main |
