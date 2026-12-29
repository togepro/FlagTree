# TLE DMA 原语：用 `tle.dsa.copy` 统一覆盖 TLA 的 DMA 接口

状态：设计提案
范围：TLA 的全部 Ascend DMA/MTE/fixpipe 方向（`tla.load_gm_to_ub` … `tla.copy`），
统一通过 `tle.dsa.copy` 一个入口和一个 CommonIR op 表达。
配套文档：[`TLE_TLA原语兼容.md`](./TLE_TLA原语兼容.md)、
[`TLE_TLA_SIMD_LOADSTORE_DESIGN.md`](./TLE_TLA_SIMD_LOADSTORE_DESIGN.md)。
英文版：[`TLE_TLA_DMA_COPY_DESIGN.md`](./TLE_TLA_DMA_COPY_DESIGN.md)。

---

## 0. 摘要

* TLA 的 13 个 DMA 原语 = 一张 **(src space, dst space) 路由表** × 每条路由少量参数。
  用户侧只需要一个 `tle.dsa.copy(src, dst, ...)`，方向由两侧端点的地址空间推导。
* 设计原则与 SIMD 保持一致：**逻辑视图决定布局，编译器负责 fractal/ND 转换**；
  只有真正无法从视图推导的硬件旋钮（cache 策略、fixpipe 后处理、L1→L0 transpose）
  才暴露为显式参数。
* 所有"几选一"的旋钮都用**枚举**（`L2CachePolicy`、`ReluMode`、`FixpipeDMAMode`、
  `UBSplitMode`、`SubBlock`、`AtomicKind`），布尔量只留给真正的 on/off 开关
  （`mx_scale`、`transpose`、`split_channels`、`pad_c0`）。`CopyParams` 所有字段默认
  为 `None`；`None` 表示推导、省略或硬件默认值，校验只检查显式非 `None` 的字段。
* `pre_quant` **不作为用户参数**，由 dtype 对和是否提供 `quant_scale` 推导。
  `dma_mode` 默认由目标视图 rank 和相对源逻辑形状的 shape 推导，方形 2-D 视图等
  有歧义时允许显式覆盖；`transpose` 仅用于 L1→L0A/B。
* GM 视图复用已 port 到 main 的 TensorView（`tv.tensor_view`，base/unencoded；
  前端 `tle.make_tensor_view` / `tle.tile_load` / `tle.tile_store`）；不引入新的 GM
  view 类型/op，也不在 GM 上 `tile.alloc`。本地端仍是 `!tile.buf`。
* IR 侧保持一个 `tile.copy` op；路由从端点类型推导；fixpipe 参数收敛成一个
  `#tile.fixpipe<...>` 属性，避免给 `tile.copy` 挂十几个互斥的可选属性。
* lowering 是一张 `route → hivm op` 的 switch：`hivm.load/store/nd2nz/load_scale/copy/
  l12ub/l12bt/l12l0/fixpipe`。绝大多数已有 C++ builder，CommonIR 只负责填参数。
* `L1 → FB` 后端没有对应 op（TLA 本身也是 `NotImplementedError`），路由表里留位并
  给出清晰诊断后拒绝。

---

## 1. 盘点：这 13 个原语到底是什么

依据：`triton-ascend/third_party/ascend/language/tla/dma.py`、
`triton-ascend/.../tla/__init__.py`、`AscendNPU-IR/bishengir/python/npuir/tla/dma.py`、
`AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/IR/HIVMDMAOps.td`。

### 1.1 路由表

（下表是 TLA/HIVM 名称；TLE 侧名称见 §3。）

| # | TLA 原语 | src → dst | HIVM op | 引擎/pipe | 布局变换 | TLA 参数 |
|---|---|---|---|---|---|---|
| 1 | `load_gm_to_ub` | GM → UB | `hivm.load` | MTE2 | 无 | `l2_cache_ctrl`（eviction policy 枚举） |
| 2 | `store_ub_to_gm` | UB → GM | `hivm.store` | MTE3 | 无（`atomic_kind` 属性） | 无（atomic 通过 `set_atomic` 设置） |
| 3 | `load_gm_to_l1` | GM → L1 | `hivm.nd2nz` | MTE2 | ND → zN / nZ | `l2_cache_ctrl`（int 0..4）、`mode`（必须 ND2NZ） |
| 4 | `load_gm_to_l1_mx_scale` | GM → L1 | `hivm.load_scale` | MTE2 | ND → zZ / nN（MX scale fractal） | 无（`is_transposed=false`） |
| 5 | `copy_ub_to_l1` | UB → L1 | `hivm.copy` | MTE3?/V | 无 | 无 |
| 6 | `copy_l1_to_ub` | L1 → UB | `hivm.l12ub` | MTE1 | NZ → ND | `sub_block_idx`（默认 0） |
| 7 | `copy_l1_to_bt` | L1 → BT | `hivm.l12bt` | MTE1 | 无 | `n`（默认 `src.shape[-1]`） |
| 8 | `copy_l1_to_fb` | L1 → FB | **无** | — | — | 预留 / `NotImplementedError` |
| 9 | `copy_l1_to_l0` | L1 → L0A / L0B | `hivm.l12l0` | MTE1 | zN→zN (A) / zN→nZ (B)，可选 transpose | `is_transpose` 布尔（+ builder 自动推导的 partition 属性） |
| 10 | `store_l0c_to_gm` | L0C → GM | `hivm.fixpipe` | FIX | `dma_mode` ∈ {NZ2NZ, NZ2ND, NZ2DN} + quant/relu | 见 1.2 |
| 11 | `copy_l0c_to_ub` | L0C → UB | `hivm.fixpipe` | FIX | 同上 + `dual_dst_mode`、`sub_block_idx` | 见 1.2 |
| 12 | `copy_l0c_to_l1` | L0C → L1 | `hivm.fixpipe` | FIX | 同上 + `channel_split`、`c0_pad_en` | 见 1.2 |
| 13 | `tla.copy(src, dst, params=None)` | 上述任意方向 | 路由分发 | — | — | 仅是等价包装 |

说明：

* 路由 3 和 4 共享 `(GM, L1)`，区别在目标视图/dtype（ND2NZ 数据 vs E8M0 scale：4-D 且最后
  一维为 2、`int8/uint8`）。需要一个显式或明确无歧义的开关（§3.4）。
* 950 上 `copy_ub_to_l1` 是 `hivm.copy`；老架构上 UB→L1 可能没有原生 op。保留该路由，目标
  支持与否以后端 verifier 为准。
* `hivm.l12l0` 的 convenience builder（`L12L0Op(src, dst, is_transposed)`）从 rank-2 / rank-4
  视图自动推导 `k_part_idx=0, k_part=K, k_part_ceil=K, k_part_loop=1, k_part_actual=K, m=MN`。
  CommonIR 不需要携带这些 partition 属性。
* `hivm.fixpipe` 有一个共享 builder 覆盖所有 fixpipe 属性；`quant_scale` 是 Value 操作数，
  `unit_flag_mode/group_id` 是可选属性。

### 1.2 fixpipe 参数集（路由 10–12）

| HIVM 属性 | TLA 默认值 | 取值 |
|---|---|---|
| `dma_mode` | `NZ2NZ` | `NZ2NZ`、`NZ2ND`、`NZ2DN` |
| `pre_quant` | `NO_QUANT` | `NO_QUANT`、`F322F16`、`F322BF16`、`S322I8`、`QF322F16_PRE`、`QF322BF16_PRE`、`QF322F32_PRE`（TLA 暴露了除 `QF322F16_PRE` 外的全部） |
| `pre_relu` | `NO_RELU` | `NO_RELU`、`NORMAL_RELU`、`LEAKY_RELU`、`P_RELU` |
| `quant_scale` | None | 标量 f32 操作数 |
| `channel_split` | False | 仅 L0C→L1 |
| `c0_pad_en` | True | 仅 L0C→L1 |
| `dual_dst_mode` | `NO_DUAL` | 仅 L0C→UB：`NO_DUAL`、`ROW_SPLIT`、`COLUMN_SPLIT` |
| `sub_block_idx` | `SUB_BLOCK_0` | 仅 L0C→UB：`SUB_BLOCK_0`、`SUB_BLOCK_1` |
| `unit_flag_ctrl` / `group_id` | None | 流水线同步模式；后续由编译器管理 |

参考：`hivm.hir.fixpipe` 的完整签名（`HIVMDMAOps.td:372`）——操作数 `src`、`dst`、可选可变的
`unit_flag_cond: i1`（当循环至少执行一次时用来启用 unit-flag 模式）、可选 `quant_scale: f32`；
属性 `dma_mode`、`dual_dst_mode`、`sub_block_idx`、`pre_quant`、`pre_relu`、`channel_split`、
`c0_pad_en`、`unit_flag_mode: #hivm.unit_flag[]`、`unit_flag_group_id: i64`。除这些外没有
其它 fixpipe 属性：op 描述里的 "element-wise add / post-stage ReLU / post-stage quantization"
并未暴露为 IR 属性，`quant_pre_rnd` 只存在于 C++ 模板调用签名中（固定为 `false`），不在该
dialect 里。`set_atomic` / `set_ctrl` 是独立的全局 `hivm.hir` 状态 op，不是 fixpipe 属性
（fixpipe 没有 per-op atomic 属性；TLA 粘滞的 `set_atomic` 只是通过那个全局状态作用于它）。

映射到 TLE：默认推导 = `dma_mode`（方形 2-D 等歧义目标允许显式覆盖）、`pre_quant`；TLE 参数 = `relu`（`pre_relu`）、`quant_scale`、
`split_channels`（`channel_split`）、`pad_c0`（`c0_pad_en`）、`ub_split`（`dual_dst_mode`）、
`ub_sub_block`（`sub_block_idx`）；暂缓/编译器管理 = `unit_flag_*`（三者）。

### 1.3 参数说明（非 fixpipe 路由 + fixpipe 语义）

* `l2_cache` **不是 L2 缓存缓冲区，也不是 L2 原语**：芯片在 GM 前面有自动工作的硬件 L2。
  它只是 GM DMA 描述符里的**每次传输缓存控制字段**：`hivm.load` 用 `eviction_policy` 表达
  （`EvictFirst`/`EvictLast`，在 `HIVMToStandard.cpp:70` 映射为 0/1，没有值 4）；
  `hivm.nd2nz` 使用原始 `l2_cache_mode` i32 字段（0..4）。因此 `cache_policy` 只适用于
  GM→UB（`load`）和 GM→L1 `nd2nz`；`hivm.load_scale` 没有 cache 字段。
  `NO_ALLOCATE` 是我们给 nd2nz 原始值 4 起的语义名（TLA 暴露原始 0..4，MLA kernel 把
  4 作为 `KV_L2` 以避免流式只读数据在 L2 分配）；它的硬件语义未在 HIVM op/capability
  schema 中定义，需要在目标硬件上确认。纯提示，默认省略（硬件 0）。
* `n`（L1→BT）：BT 是 `mmad_l0` 读取的 4 KiB bias table。`hivm.l12bt` 把长度为 **`n` 个
  元素**的 bias 向量从 L1 拷进 BT，并支持 f16/bf16→f32、f32→f32、i32→i32。A5 约束：
  `n` 为常量且 ∈ [1,1024]，传输元素数按 16 向上取整，L1 源 32B 对齐，BT 64B 对齐。
  默认 `src.shape[-1]`。
* `mx_scale` 只出现在 GM→L1，是因为 microscaling 指令 `hivm.hir.mmadMxL1`（`mmad_mx`）
  直接从 **L1** 读取 A、B 和 E8M0 scale，累加到 L0C——A5 ISA 没有 MX 的 L0 版本（没有
  `MmadMxL0`，也没有 scale 的 L0 缓冲），所以 scale 不经过 MTE1 边。`l12l0` 只处理
  f16/bf16/f32 数据。
* `atomic`（UB→GM）：每次 store 的**内存更新模式**（`NONE/ADD/MAX/MIN`），不是数据类型；
  元素类型/编码来自 value 视图。硬件上 `hivm.store` 有 `atomic_kind` 属性并 lower 成描述符
  参数（`HIVMToStandard.cpp:1737`）；TLA 则暴露全局粘滞的 `hivm.hir.set_atomic kind [type]`
  并在结束后用 `NONE` 复位，其 `type` 属性只是因为全局控制寄存器需要元素类型编码。TLE 用
  每次 op 的 `tile.copy atomic` → `hivm.store atomic_kind`，不会让全局状态跨控制流泄漏。
* `pre_quant`（+ `quant_scale`）和 `pre_relu` 是**两个独立的流水线阶段，可以同时使用**
  （不是互斥）：`FixpipeOp` 同时接受 `pre_quant`、`quant_scale`、`pre_relu`，每条 capability
  行也独立允许 `NO_RELU`/`NORMAL_RELU` 与任意 `pre_quant` 组合。
* `pre_quant` 只是 pre-quant 阶段模式，不代表源/目标 dtype 必须相同。直接转换 pair
  （`f32→i8/u8`、`i32→f16`、同 dtype）使用 `NO_QUANT`；实际转换由目标 dtype 和
  对应的库 helper/重载完成。带 `quant_scale` 时 TLE v1 只推导 `QF*` 模式
  （f32→f16/bf16/f32）；其它 scale 组合在 v1 拒绝（库/capability 语义未验证）。
* `pre_relu`：C310（950）profile 只有 `NO_RELU`/`NORMAL_RELU` 的原生行；`LEAKY_RELU`/
  `P_RELU` 存在于 HIVM 枚举但 C310 没有对应 profile 行（以后端 capability 检查为准）。
* `quant_scale` 在每个 C310 fixpipe 行上都是允许出现的（`AnyValue<QuantScalePresent>`）；
  我们的推导仍用它来选 `QF*_PRE` 量化转换形式。
* `channel_split` 和 `c0_pad_en` 是**两个独立的布尔量**，不是互斥关系；都只适用于 L0C→L1：
  * `channel_split=true`：内联 f32 channel 重排（`shouldEnableChannelSplit`：目标 f32 且
    `elementsPerBlock*2 == 16`）；profile 限制为仅 f32→f32 `NO_QUANT`/`QF322F32_PRE`。
  * `c0_pad_en`（默认 true）：目标 L1 fractal 的硬件 C0 padding（例如 int8 channel merge
    的尾部）；只转发给 cbuf 目标——GM/UB 接受但忽略。显式 `false` 配合 `NZ2DN` 为未确认
    （capability query 视为冲突）。
* `dual_dst_mode` 和 `sub_block_idx` **互斥**：`FixpipeOp::verify` 拒绝在
  `dual_dst_mode != NO_DUAL` 时设置 `sub_block_idx`。L0C→UB 会写到配对的 AIV sub-block UB：
  单目标时 `sub_block_idx` 选择哪一个；dual 模式（`ROW_SPLIT`/`COLUMN_SPLIT`）一次 fixpipe
  同时写两个 sub-block，此时单目标索引没有意义。
* `pre_relu` 与 `pre_quant` 的顺序：硬件 fixpipe 是固定功能（pre-quant/scale → pre-relu →
  目标），TLE 不重排。

### 1.4 每条路由里"布局转换"的含义

布局变化是**路由的一部分**，不是用户的自由参数：

* GM→L1 数据：ND → zN（消费者要求时也可以是 nZ），由 MTE2 引擎在 `nd2nz` 中完成。
* GM→L1 scale：ND → `SCALEA_zZ` / `SCALEB_nN`，由 `load_scale` 完成。
* L1→UB：zN → ND，由 `l12ub` 完成。
* L1→L0A/L0B：zN（或 `is_transposed` 时的 nZ）→ zN/nZ；A/B 由目标地址空间决定。
* L0C→*：`dma_mode` 是**同一条 (src, dst) 路由存在多种布局结果**的唯一情形。由目标视图
  rank 和相对源逻辑形状的 shape 推导（§3.3）；对方形 2-D 等歧义视图允许显式
  `dma_mode` 覆盖。`transpose` 不参与此推导。

不存在需要新增的 `NZ2ZN`/`NZ2ZZ` 风格枚举：目标地址空间固定了 L0A=zN / L0B=nZ；
`is_transposed` 是 L1→L0 上唯一的旋钮。

---

## 2. 设计原则

1. **单一入口。** `tle.dsa.copy(src, dst, ...)` 是唯一的 DMA 接口。方向由两个端点的地址
   空间决定，而不是由函数名决定。
2. **视图携带 extent 和逻辑形状。** buffer→buffer 不再需要 `shape` 参数，目标视图定义 tile
   （与 TLA 的 `copy_l1_to_l0` 和 `copy` 规则一致）。`shape` 只保留给旧的 pointer-tensor
   形式。GM 视图复用已 port 到 main 的 TensorView：GM 端是 base unencoded
   `!tv.tensor_view`；本地端保持 `!tile.buf`，不引入 GM `tile.alloc` 或第二个 GM view 类型/op。
3. **布局推导，不手工传递。** 视图是逻辑的；`hivm-infer-data-layout` 根据消费者和
   L1→L0 `transpose` 位插入 fractal 转换 / 选择 zN 还是 nZ。fixpipe 的 `dma_mode` 由
   目标视图 rank 和相对源逻辑形状的 shape 推导，方形 2-D 等歧义视图可显式覆盖
   `CopyParams.dma_mode`。**`tle.dsa.alloc` 保持签名不变** `(shape, dtype, space)`，
   不加 layout 参数；v1 它只承诺本地空间（不承诺 GM/BT/FB 分配）。rank-2 形状是逻辑
   tile（由布局推导 pass 物化 fractal），rank-4 且内维为 `(16, C0)` 的形状本身就是物理
   fractal 视图（`blockedFractalLayout` 对 rank ≥ 4 以 `Fractal` 作为初始布局）。旧的
   粗糙 `#tile.nd/#tile.nz` `layout` 属性不用于这些路由。
4. **能推导的参数全部推导**（§3.3），只暴露真正的硬件旋钮（§3.2）。每个多选旋钮都是
   枚举；布尔量只表示真正的开关；命名表达其语义。可选 `dma_mode` 仅作为歧义/无法推导的
   fixpipe 视图的逃生口。
5. **在 CommonIR 中校验。** 路由/属性合法性和 shape/dtype 规则放在 `tile.copy` verifier
   里，这样所有前端（TLE-Struct、TLE-Lite、未来的 CUDA 等）得到一致的诊断。严格的 DMA
   校验只对 Ascend DMA 端点（本地 `!tile.buf` 空间 + base GM `!tv.tensor_view`）生效；
   现有通用/带 mask 的 `tile.copy` 和 pointer 路径保持原有校验。Python 层保留廉价的
   早期检查以提供更好的报错信息。
6. **保留 pointer-tensor 路径。** `tle.dsa.copy(ptr_tensor, buf, shape)` 和指针形式的
   `memref.copy` 仍按现状 lower；它们不属于这 13 条 DMA 路由。

---

## 3. 前端 API

### 3.1 签名

```python
# tle.dsa.copy (ascend backend)
@tl.builtin
def copy(src, dst, shape=None, *, params=None, _semantic=None): ...
```

（`shape` 保持第三个位置参数，这样现有的
`tle.dsa.copy(a_ptrs, a_smem, [XBLOCK, YBLOCK])` 继续可用；新增参数全部 keyword-only。）

* `src`、`dst`：本地 `tle.dsa` 的 `buffer`（`!tile.buf`）、GM 端的 base unencoded
  TensorView `tv.tensor_view`，或旧的 pointer/pointer-tensor `tl.tensor` 形式。
  路由由端点空间推导：`buffer.space`，`tv.tensor_view` 端点表示 GM；buffer 端点必须
  提供 space。
* `shape`：仅兼容旧用法，只对没有视图携带 extent 的 pointer-tensor 路径有意义。
  buffer/TensorView 端点时被忽略（目标视图定义 tile）；两侧都不是 pointer 且传了
  `shape` 时给出弃用告警。
* `params`：可选的 `tle.dsa.ascend.CopyParams` dataclass（见下）。所有字段默认
  `None`；`None` 表示推导/省略/硬件默认。
* `_semantic`：与其它 `tle.dsa` 原语一样由 Triton builtin 包装注入。
* `mask` / `other` **在 v1 暂缓**：在 `lowerScatteredLoad`/`lowerScatteredStore` 接通
  predication 之前，不作为 `tle.dsa.copy` 参数。现有通用 masked `tile.copy` IR 保持
  原有支持和校验。

`inter_no_alias` 继续通过 `tle.dsa.hint(...)` 上下文提供，不作为 copy 参数；如有旧代码
传入 `inter_no_alias=` 关键字，可在下一个版本内作为 `tle.dsa.hint(inter_no_alias=...)`
的弃用别名。现有 `tle.dsa.tile_copy` 保留为底层 raw helper，直接带 `shape` 和
`inter_no_alias` 发出 `tile.copy`；它不是 route-aware 入口，也不增加 `CopyParams` 字段。

### 3.2 `tle.dsa.ascend.CopyParams` 及其枚举

公开的规范名称是 `tle.dsa.ascend.CopyParams` 及其枚举（`L2CachePolicy`、`ReluMode`、
`FixpipeDMAMode`、`UBSplitMode`、`SubBlock`、`AtomicKind`）；它们是厂商私有类型，
不从与厂商无关的 `tle.dsa` 命名空间再次导出。所有字段默认 `None`。`None` 表示
"未提供"：由前端推导、省略属性或使用硬件默认值。按路由校验时只检查显式非 `None`
字段，所以默认值不会触发不适用路由的报错。

```python
from triton.experimental.tle.language.dsa import ascend

# 规范名称：ascend.CopyParams、ascend.L2CachePolicy、...
from enum import Enum

class L2CachePolicy(Enum):
    DEFAULT = "default"            # 省略字段；硬件默认（与 EVICT_FIRST 同一编码）
    EVICT_FIRST = "evict_first"    # 只读一次的数据：尽快驱逐 -> 0
    EVICT_LAST = "evict_last"      # 会被复用的数据：尽量留在 L2 -> 1
    NO_ALLOCATE = "no_allocate"    # miss 时不在 L2 分配新行 -> 4（仅 GM->L1 nd2nz）

class ReluMode(Enum):
    NONE = "none"
    RELU = "relu"                  # 硬件 NORMAL_RELU
    LEAKY_RELU = "leaky_relu"
    PRELU = "prelu"                # 硬件 P_RELU

class FixpipeDMAMode(Enum):
    NZ2NZ = "nz2nz"                # 保持 NZ fractal
    NZ2ND = "nz2nd"                # NZ -> 行主序 ND
    NZ2DN = "nz2dn"                # NZ -> 转置 ND

class UBSplitMode(Enum):
    SINGLE = "single"              # 只写一个 AIV sub-block 的 UB（哪一个见 ub_sub_block）
    ROW_SPLIT = "row_split"        # 一次 fixpipe 写两个 sub-block，按行切分
    COLUMN_SPLIT = "column_split"  # 一次 fixpipe 写两个 sub-block，按列切分

class SubBlock(Enum):
    SUB0 = 0                       # 硬件 SUB_BLOCK_0
    SUB1 = 1                       # 硬件 SUB_BLOCK_1

class AtomicKind(Enum):
    NONE = "none"
    ADD = "add"
    MAX = "max"
    MIN = "min"


@dataclass(frozen=True)
class CopyParams:
    # --- GM -> UB / GM -> L1 ---
    cache_policy: L2CachePolicy | None = None
    mx_scale: bool | None = None         # GM->L1：True 选择 E8M0 scale 路由

    # --- L1 -> L0A / L0B ---
    transpose: bool | None = None        # 仅 L1->L0A/B

    # --- L1 -> BT ---
    bias_len: int | None = None          # 静态元素个数；None 取静态 src.shape[-1]

    # --- L0C -> GM / UB / L1（fixpipe）---
    dma_mode: FixpipeDMAMode | None = None  # None 由目标视图推导；显式值 = 覆盖
    relu: ReluMode | None = None         # 暴露全部模式；后端 capability 过滤不支持的
    quant_scale: float | None = None     # None 省略可选 f32 操作数
    split_channels: bool | None = None   # 仅 L0C->L1
    pad_c0: bool | None = None           # 仅 L0C->L1；None 使用硬件默认值 True
    ub_split: UBSplitMode | None = None  # 仅 L0C->UB
    ub_sub_block: SubBlock | None = None # 仅 L0C->UB；ub_split 为 split 模式时非法

    # --- UB -> GM ---
    atomic: AtomicKind | None = None
```

校验按路由区分，只检查显式（`not None`）字段：给不适用的路由设置字段会报错（例如
GM→UB 上设置 `split_channels`）。额外规则：

* GM→L1 上 `mx_scale=True` 与非 `None` 的 `cache_policy` 冲突（scale 路由没有 cache
  字段）；`cache_policy=NO_ALLOCATE` 仅在 GM→L1 `nd2nz` 接受，GM→UB 和 `load_scale`
  上拒绝。value 4 的硬件语义仍是待验证项。
* `ub_split` 为 `ROW_SPLIT`/`COLUMN_SPLIT` 时设置 `ub_sub_block` 会报错。
* v1 中 `bias_len` 必须是编译期整数（不允许 runtime tensor）；`None` 从静态
  `src.shape[-1]` 推导；静态范围和 dtype 仍由后端检查。
* `quant_scale` 只对 L0C fixpipe 路由有效，且 v1 只接受能推导 `QF*_PRE` 的组合
  （f32→f16/bf16/f32）；其它组合提前拒绝。
* `relu` 暴露全部 `ReluMode` 值；目标 capability（`hivm-verify-capability`）拒绝不支持
  的模式（C310 profile 有 `NO_RELU`/`NORMAL_RELU`）。
* `dma_mode=None` 由目标视图 rank/shape 推导；显式 `dma_mode` 覆盖推导并按目标视图
  rank/shape 校验。

字段适用性：

| 字段 | GM→UB | GM→L1 | UB→GM | UB↔L1 | L1→UB | L1→L0 | L1→BT | L0C→GM | L0C→UB | L0C→L1 |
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

* GM→L1 的 `cache_policy` 只适用于 `nd2nz`；`mx_scale=True` 选择 `load_scale`，不能与
`cache_policy` 同时设置。

**为什么默认推导 `dma_mode`、而 `pre_quant` 不作为参数。** `dma_mode` 通常由目标视图
决定：目标 rank 4 fractal → `NZ2NZ`；目标 rank 2 且 shape 等于源逻辑 `[M, N]` →
`NZ2ND`；目标 rank 2 且 shape 为转置 `[N, M]`（非方阵）→ `NZ2DN`。方形 rank-2 目标
有歧义，因此允许显式 `CopyParams(dma_mode=...)` 覆盖推导；fixpipe 永远不使用
`transpose`。`pre_quant` 由 dtype 对和是否提供 `quant_scale` 推导；暴露它会制造第二个
事实来源并强迫用户学习硬件编码。`dma_mode` 覆盖仅因为目标视图确实可能歧义。

### 3.3 参数推导规则（由编译器填充）

| 推导项 | 规则 |
|---|---|
| route / engine / pipe | `(src.space, dst.space)`，GM `tv.tensor_view` 计为 GM；pipe 由 HIVM op 固定（§1.1） |
| tile extent | 本地 buffer shape 与 GM `tv.tensor_view` shape 按逻辑一致比较 |
| `dma_mode`（fixpipe） | 显式 `params.dma_mode` 优先；否则目标 rank 4 fractal → `NZ2NZ`；目标 rank 2 且 shape 为 `src.logical[M,N]` → `NZ2ND`；目标 rank 2 且 shape 为 `[N,M]` 且非方阵 → `NZ2DN`；方阵/有歧义/无法取得源逻辑 shape → 报错（要求显式覆盖） |
| `pre_quant`（fixpipe） | dtype 对 + 是否提供 `quant_scale`。无 scale：f32→f16 `F322F16`、f32→bf16 `F322BF16`、i32→i8 `S322I8`；直接转换 pair 用 `NO_QUANT` 并镜像 HIVM 契约（f32→f32、i32→i32/i16/f16、f32→i8/u8）；其它 pair 由前端和 verifier 拒绝。带 `quant_scale`：f32→f16 `QF322F16_PRE`、f32→bf16 `QF322BF16_PRE`、f32→f32 `QF322F32_PRE`；其它 pair 报错且 `QF*` 必须带 scale 操作数（v1 限制）。C310 profile 中 `QF322BF16_PRE` 仅 GM |
| `bias_len`（l12bt） | `params.bias_len` 为 `None` 时取静态 `src.shape[-1]`；v1 必须编译期静态（runtime 拒绝） |
| `is_transposed`（l12l0） | 仅 `params.transpose`（默认 false）；不做自动 mirrored-shape 推导 |
| `is_transposed`（load_scale） | 恒为 false（唯一支持值） |
| `dst_continuous`（nd2nz） | 目标连续（默认 true） |
| `l2_cache_mode` / `eviction_policy` | `cache_policy`：`DEFAULT`/None 两者都省略；GM→UB：`EVICT_FIRST`→`EvictFirst`（0）、`EVICT_LAST`→`EvictLast`（1）、拒绝 `NO_ALLOCATE`；GM→L1 nd2nz：`EVICT_FIRST`→0、`EVICT_LAST`→1、`NO_ALLOCATE`→4；load_scale 无 cache 属性，非 None `cache_policy` 冲突 |
| `src_layout` / `dst_layout` | 不携带；由 `hivm-infer-data-layout` 从视图 + L1→L0 `transpose` 推导 |

### 3.4 路由消歧

只有 `(GM, L1)` 有两种后端。按顺序判定：

1. `params.mx_scale=True` → `hivm.load_scale`（路由 4）。
2. 否则 `hivm.nd2nz`（路由 3）。

根据 `dst.dtype ∈ {int8, uint8}` + 4-D 视图且最后一维为 2 自动识别路由 4 也可行，但显式
flag 更安全，也让 IR 自描述。v1 不做自动识别。

L1→L0A 还是 L0B 不需要 flag：由目标地址空间（`L0A`/`L0B`）决定。
L0C→GM/UB/L1 由目标地址空间决定。
L1→BT 还是 FB 由目标地址空间决定（`BT` 加入 `MemorySpace`；`FB` 预留并以
`NotImplementedError` 拒绝）。

### 3.5 错误诊断

* 未知端点空间或非 DMA 组合 → 列出支持的路由；
* GM 端点不是 base unencoded `tv.tensor_view`（例如 encoded partition/strided/
  gather-scatter 视图、把 pointer 当作 DMA 端点、或 GM `tile.alloc`）→ 提示需要
  TensorView base 视图；
* `L1→FB` → "无后端操作，暂缓"；
* 违反某条路由的 dtype/shape 约束 → 指出具体约束（见附录 B）；
* `CopyParams` 字段不适用于该路由 → 指出字段名和允许的路由；
* `mx_scale=True` 与非 `None` `cache_policy`、`ub_sub_block` 与 split `ub_split`、
  或 GM→UB/`load_scale` 上的 `NO_ALLOCATE`；
* GM→L1 `nd2nz` 支持显式 `cache_policy`；v1 QF* 之外的 `quant_scale` 拒绝；
* v1 拒绝 runtime `bias_len`；给出静态范围/dtype 诊断；
* 方形 rank-2 fixpipe 目标且未显式提供 `dma_mode` → 报错；
* pointer-tensor 路径缺少 `shape` → 提示提供视图或 `shape`。

### 3.6 向后兼容

现有 `tle.dsa.copy(slot, buf, [BLOCK])`（pointer/pointer-tensor 源/目标）继续可用：端点
为 `tl.tensor` pointer/pointer-tensor 时走旧路径；端点为本地 buffer / base
`tv.tensor_view` / GM 视图时使用新的路由表。非 pointer 端点忽略 `shape`（传入时给弃用
告警）。现有 `tle.dsa.tile_copy` 保留为底层 raw helper，直接带 `shape` 和
`inter_no_alias` 发出 `tile.copy`；它不做路由推导也不接受 `CopyParams`。v1 不在
`tle.dsa.copy` 暴露 `mask`/`other`；现有通用 masked `tile.copy` IR 保持不变。

---

## 4. CommonIR 表达

### 4.1 单个 op，路由从类型推导

保留单个 `tile.copy` op（`CommonIROps.td`）。路由从端点类型推导，不加 `direction` 属性：

```mlir
tile.copy %src -> %dst {attrs} : type($src), type($dst)
```

* 本地端是 L1/UB/L0A/L0B/L0C/BT/FB 的 `!tile.buf<..., space>`。
* GM 端是 **base unencoded** `!tv.tensor_view<shape, elem, strides>`（复用 TensorView
  的 GM 视图设施；encoded partition/strided/gather-scatter 视图留给 `tile.load`/
  `tile.store`，不在 DMA copy v1 使用）。TensorView 已 port 到 main。
* 旧操作数保持 pointer / pointer-tensor（`!tt.ptr` 或 pointer tensor）以及已有的
  `predication` mask/fill 操作数；不使用也不接受 GM `tile.alloc`。
* 路由是 `(src.space, dst.space)`，base `tv.tensor_view` 计为 GM。两侧都是本地 buffer
  时，新 DMA 路由要求 space 不同（同空间 `UB→UB` 只有在显式支持时才映射到 `hivm.copy`，
  否则拒绝）。

### 4.2 新增属性（语义名称与 `CopyParams` 一致）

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

`quant_scale` 不能放进属性（和 TLA 一样可能是运行期标量），因此是 `tile.copy` 上的
**可选 `f32` 操作数**（仅 fixpipe 路由）。`bias_len` 在 v1 保持静态 `i64` 属性；运行期值
暂缓。

修改后 `tile.copy` 的属性：

| 属性 | 用于 | 说明 |
|---|---|---|
| `engine` | 全部（可选） | 信息性；缺省时由路由推导 |
| `transpose` | 仅 L1→L0A/B | 已有 UnitAttr；不用于 fixpipe |
| `cache_policy` | GM→UB、GM→L1 nd2nz | `CommonIR_L2CachePolicy`；默认省略（`DEFAULT`）；`NO_ALLOCATE` 仅 nd2nz |
| `mx_scale` | GM→L1 | UnitAttr（路由 4）；与 `cache_policy` 冲突 |
| `bias_len` | L1→BT | 静态 i64 属性（v1 编译期）；前端按静态 `src.shape[-1]` 填默认 |
| `atomic` | UB→GM | `CommonIR_AtomicKind` → `hivm.store atomic_kind` |
| `fixpipe` | L0C→{GM,UB,L1} | `#tile.fixpipe<...>`，其中包含推导或显式的 `dma_mode` |
| `quant_scale` | L0C→{GM,UB,L1} | **可选 f32 操作数**，不是属性；仅 fixpipe |
| `src_layout`、`dst_nz_layout` | 旧用法 | 保留为可选，不强制；布局来自 `hivm-infer-data-layout` |
| `comment` | 全部 | 已有 |
| `inter_no_alias` | 全部 | 已有提示 |

把 fixpipe 参数打包的理由：它们是 fixpipe 专用属性，永远不会用于其它路由；一个带类型的
子属性让 `tile.copy` 的 verifier 保持可读，并让 lowering 可以 1:1 映射到 `hivm.fixpipe`
的 builder。单个 op 保持了 CommonIR 中"一个 copy 原语"和 lowering 中一个 switch。

#### 4.2.1 `tile.copy` 操作数/parser 的具体 schema 与兼容性

* `CopyOp` 使用单个未分段的尾部变长操作数组合（`extra`），而不是
  `AttrSizedOperandSegments`，从而保持已有 generic 两操作数 `"tile.copy"` IR 无需
  `operandSegmentSizes` 也可解析/验证。predication 操作数为 ranked tensor，尾部可选
  `f32` 操作数是 fixpipe `quant_scale`；`getPredication()` / `getQuantScale()` 从该组切分，
  `getMask()` / `getOther()` 语义不变。
* 自定义 parser/printer 保持现有 `src -> dst` 形式和 `mask`/`other` predication 形式；
  另外为 fixpipe 路由接受/打印可选的 `quant_scale(%q : f32)` 组。Parser 先将属性读入
  `NamedAttrList`，再通过生成的 `setPropertiesFromAttr` 校验 inherent 属性（非法枚举/类型/
  unit 值给出 parser 诊断），保留 discardable 属性，并拒绝重复的 `#tile.fixpipe` 参数键。
* v1 中 `bias_len` 是 `i64` 静态属性（不是操作数）；`dma_mode` 放在
  `#tile.fixpipe<dma_mode=...>` 内。
* CommonIRToHIVM pass 显式检查 `getPredication()` / `getQuantScale()`，避免合法的
  fixpipe `quant_scale` 操作数被误报为 masked copy。
* Verifier gating：严格路由/dtype/shape 校验只对 Ascend DMA 端点（本地 `!tile.buf`
  空间 + base unencoded GM `!tv.tensor_view`，且无旧 pointer/predication）生效。任何
  encoded `!tv.tensor_view` 端点都会被 verifier、Python 前端和 lowering 明确拒绝。
  非 Ascend 空间上的通用/masked CUDA 风格 `tile.copy` 和旧 pointer 路径保持原有校验；
  在旧 pointer 路径上带 DMA 专用属性/操作数（`fixpipe`、`mx_scale`、`cache_policy`、
  `atomic`、`bias_len`、`quant_scale` 等）会被拒绝。

### 4.3 verifier 规则（在 `CopyOp::verify`）

与路由无关（针对 DMA 端点）：
* 端点是本地 `!tile.buf` 和/或 base unencoded GM `!tv.tensor_view`；旧 pointer/
  pointer-tensor 形式单独处理，不与 DMA 专用属性混用；TensorView 静态 shape 维度必须
  为正（前端、verifier 和 lowering 都会拒绝非正常量）；
* `src.dtype == dst.dtype`，除非 fixpipe 目标转换路由且 dtype 对匹配推导/选定的
  `pre_quant`（或同 dtype + `NO_QUANT`）；
* DMA 路由要求 `src.space != dst.space`（同空间 copy 是 UB→UB 的 `hivm.copy` 或被拒绝）；
* TensorView 端点不能与旧 pointer/pointer-tensor 端点混用；
* `quant_scale` 仅用于 L0C fixpipe 路由，且 v1 只支持 QF* 推导；
* `bias_len` 为静态属性且编译期 `1..1024`；显式 `dma_mode` 与目标 rank/shape 一致；
  `NO_ALLOCATE` 仅 GM→L1 nd2nz；`mx_scale` 与 `cache_policy` 互斥；
* UB→UB 本地 copy 同样校验 shape；DMA 与非 on-chip buffer 混合端点以及同空间非 Ascend
  buffer copy 被拒绝（通用跨空间非 Ascend copy 和旧 pointer/pointer-tensor 路径继续走
  旧校验路径）。

与路由相关（对应 TLA 前端检查；见附录 B）：
* GM→UB / UB→GM：逻辑 shape 一致；所有 rank（含 rank-1）的最后一维 stride 必须为 1；
  UB 侧 32 字节 burst 对齐；`tv.make_tensor_view` 携带的静态 stride 常量会在 verifier 和前端校验。
* GM→L1 `nd2nz`：`dst.space == L1`；GM base view 为 rank 2 且最后一维连续；dst 可以是
  逻辑 rank 2（布局 pass 物化 fractal）或物理 rank 4 `[*,*,16,C0]`，其中 f32 的 `C0 = 8`、
  f16/bf16 的 `C0 = 16`、fp8 的 `C0 = 32`；dtype ∈ {f16, bf16, f32}（+ 实验性 fp8）；
  f32 需要 32B 对齐。
* GM→L1 `load_scale`：设置 `mx_scale`；无 `cache_policy`；`int8/uint8`；src 逻辑
  `(rows, K//32)`，dst 4-D `(rows//16, (K//32+1)//2, 16, 2)`（或等效逻辑形状）；K 连续。
* UB→L1：dtype 匹配（950：f16/bf16/f32），最后一维连续，32B 对齐。
* L1→UB：f16/bf16/f32；dst ND 最后一维连续；32B 对齐；L1 block 不重叠。
* L1→BT：dtype 检查；静态 `bias_len` 存在（前端填静态默认值）。
* L1→L0A/B：dtype 匹配且 ∈ {f16, bf16, f32}；K、M/N 为 16 的倍数；rank 2 或物理
  rank 4 且内维 `(16, C0)`；L0A 逻辑 `[M,K]`，L0B 逻辑 `[K,N]`；`transpose` 仅用于此处。
* L0C→{GM,UB,L1}：`src.space == L0C`；源 shape 必须为正能量 rank-2 或以 `16x16` 结尾的
  rank-4 fractal（无论是否显式给出 `dma_mode` 都校验）；需要时存在 `fixpipe` 属性；
  `dma_mode` 由目标 rank/shape 推导（允许显式覆盖并校验一致）；rank-2 目标 shape 等于源逻辑 `[M,N]` →
  `NZ2ND`，转置 `[N,M]` 非方阵 → `NZ2DN`；rank-4 fractal 目标 → `NZ2NZ`；方阵歧义需要
  显式覆盖。`ub_split != SINGLE` 时拒绝 `ub_sub_block`；`split_channels`/`pad_c0` 仅
  L0C→L1；NZ2NZ 目标 block stride ≤ 65535 个元素；`relu`/`quant_scale` 交由 capability
  检查。

为让路由可命名，需要给 `CommonIR_MemorySpace` 增加 `BT`（`bt`）和 `FB`（`fb`，预留）；
`mapMemSpaceToHIVM` 分别映射到 `hivm::AddressSpace::BiasBUF` / `FixBUF`。`ascend_ir.cc`
的 Python `AddressSpace` 绑定和 `tle.dsa.ascend` 常量也要暴露它们；`tle_ir.cc` 的
`attrToMemSpace` 不能对未知空间静默回退到 UB。v1 不承诺 GM/BT/FB 上的 `tile.alloc`：
GM 用 base TensorView，BT/FB 暂用显式 buffer/view 参数，直到在 C310/A5 目标（Ascend950
或 Ascend910_95）上验证分配 lowering。当前可用的验证硬件只有 C220/Ascend910B，属于不同
代际，不能验证 A5-only 路径；在拿到 C310/A5 机器前，这些路径保持 IR/编译级测试覆盖。

**校验职责划分——谁来校验什么。** `tile.copy` verifier 与 TLE 前端只检查**与目标无关**的
契约：地址空间决定的路由合法性、属性合法性、dtype/shape/对齐关系一致性。**架构支持由
后端（AscendNPU-IR）负责**，因为只有它持有目标上下文：
* 与目标无关的 op verifier（`FixpipeOp::verify` 等）；
* 依赖目标的 capability pass `hivm-verify-capability`（`VerifyCapabilityOpInterface` +
  `Target/.../*CapabilityProfile.td` 表，如 `Target/NPU/DMA/Fixpipe/`），它从 module 上
  读取 `#hacc.target`；
* 转换期的目标检查（`HIVMToStandard` 中的 `hacc::utils::isAscend950`——例如
  `L12L0OpToLibraryCallPattern` 拒绝非 A5 目标，`L12BTOp` 同理）；
* 布局转换合法性由 `hivm-infer-data-layout` 校验。

不要在 TLE/CommonIR 中复制 capability 表：`tile.copy` IR 不携带 target，而后端 profile 是
跟着硬件一起维护的。前端可以在能拿到编译选项时做廉价的早期拦截（就像 SIMD scope 检查
`compile_on_910_95` 那样），但不能作为权威。

### 4.4 与 `tile.load` / `tile.store` 及 TensorView 的关系

TensorView 是共享的 GM 视图层：`tile.load` / `tile.store` 保留为返回 tensor 的
GM↔local API（供 `tle.tile_load` / `tile_store` 使用 base/encoded `tensor_view` 和
indices），DMA `tile.copy` 只消费 unencoded base 视图。TensorView 特性已 port 到 main；
不引入新的 GM 视图类型。verifier 会检查 load/store 的 payload shape/dtype 与 index
数量/类型是否匹配 view tile，partition/strided 的 `dim_map` 是否为完整排列，
`make_tensor_view` 的静态元数据是否与 size/stride 操作数一致；`CommonIRToHIVM` 若仍
残留 view-backed `tile.load`/`tile.store` 会直接报错失败。

v1 保持 `tile.load` / `tile.store` lowering 不变，仅与 `TileCopyToHIVM` 共享一个路由分类/
分发 helper；不把它们改写为 `tile.copy`。`tile.load` GM→L1 走 nd2nz 路由和
`tile.store` L0C→GM 迁移暂缓，后续复用该 helper。

---

## 5. Lowering 路径

### 5.1 阶段图

```
frontend:  tle.dsa.copy(src, dst, params=...)         (路由/推导/校验)
   │       → tile.copy %src -> %dst {cache_policy, mx_scale, transpose, bias_len,
   │                                  atomic, fixpipe<...>} [quant_scale 操作数]
   │         GM 端是 base !tv.tensor_view；本地端是 !tile.buf
   ▼
CommonIR:  tile.alloc / tile.subview → memref alloc / subview（已有）
   │       TensorView base view → GM memref（复用 TensorView 合法化）
   │       tile.copy verifier（按路由校验，严格限定 Ascend 端点）
   ▼
lowering:  CommonIRToHIVM::TileCopyToHIVM  — 按端点空间分发
   │       → hivm.load | hivm.store | hivm.nd2nz | hivm.load_scale | hivm.copy
   │         | hivm.l12ub | hivm.l12bt | hivm.l12l0 | hivm.fixpipe
   ▼
HIVM:      hivm-infer-data-layout  → fractal shape、zN/nZ、插入 nd2nz/convert_layout
           hivm-plan-memory / flatten / convert-hivm-to-std → library calls
```

### 5.2 各路由 lowering

| 路由 | `TileCopyToHIVM` 中的 builder 调用 | 备注 |
|---|---|---|
| GM→UB | `hivm::LoadOp(res, srcMem, dstMem)` + 设置 `eviction_policy` | GM 端来自 base `tv.tensor_view`；`cache_policy` → `EvictionPolicyAttr`（`EVICT_FIRST`→EvictFirst、`EVICT_LAST`→EvictLast；`DEFAULT` 省略；拒绝 `NO_ALLOCATE`） |
| UB→GM | `hivm::StoreOp(res, srcMem, dstMem)` + 设置 `atomic_kind` | GM 端来自 base `tv.tensor_view` |
| GM→L1 | `hivm::ND2NZOp(res, srcMem, dstMem, dst_continuous)`；按需设置 `l2_cache_mode`、`init_out_buffer` | `cache_policy` → `l2_cache_mode`（0/1/4）；`dst_continuous` 默认为 unit；`mx_scale=True` + `cache_policy` 报错 |
| GM→L1 scale | `hivm::LoadMXScaleOp(TypeRange{}, srcMem, dstMem, is_transposed=false)` | 无 cache 属性 |
| UB→L1 | `hivm::CopyOp(res, srcMem, dstMem)` | |
| L1→UB | `hivm::L12UBOp(res, srcMem, dstMem, sub_block_idx=0)` | sub_block 默认值 |
| L1→BT | `hivm::L12BTOp(res, srcMem, dstMem, bias_len_const)` | 静态 `bias_len` 属性物化为常量 `index` 操作数；v1 拒绝动态值 |
| L1→L0A/B | `hivm::L12L0Op(srcMem, dstMem, is_transposed)`（convenience builder） | builder 计算 `k_part_*`、`m`；唯一使用 `params.transpose` 的路由 |
| L0C→{GM,UB,L1} | `hivm::FixpipeOp(res, srcMem, dstMem, dma_mode, dual_dst_mode, sub_block_idx, pre_quant, pre_relu, channel_split, c0_pad_en, quant_scale)` | `dma_mode` 由目标 rank/shape 推导或显式覆盖；映射：`relu`→`pre_relu`、`split_channels`→`channel_split`、`pad_c0`→`c0_pad_en`、`ub_split`→`dual_dst_mode`、`ub_sub_block`→`sub_block_idx`；双目标（dual != NO_DUAL）时省略 `sub_block_idx` 属性；只为该目标空间填适用属性 |
| ptr → buf / buf → ptr | `memref.copy`（已有） | 旧 pointer 路径不变 |
| ptr tensor ↔ buf | `triton::load/store`（已有） | 旧 pointer-tensor 路径不变 |

要点：

* `getAsMemRef` 用 `mapMemSpaceToHIVM` 转换 `!tile.buf`。base `tv.tensor_view` GM 操作数
  通过共享的 TensorView 指针合法化（`commonir-tv-ptr-legalize`）处理；其运行期 sizes/strides
  用 `memref.reinterpret_cast` 物化为具体 GM memref，随后清理已死的 `tv.make_*_view` op。
  encoded 视图会被明确拒绝，而不是当作 dense GM 视图处理。
* dense/payload DMA lowering 对空传输使用 `scf.if`（所有有效长度为正）保护，并把每个维度
  裁剪到与 `[0, extent)` 的交集、携带逐维 tile 偏移，使负起点 strided view 保留其界内后缀，
  空 tile 走 padding/skip，而不是发出负偏移或零长度 HIVM DMA。
* `CommonIRToHIVM` 对残留的 view-backed load/store、tile.copy（或通用非 on-chip buffer 操作）
  直接诊断并使 pass 失败，避免后续阶段 abort。
* 给 `mapMemSpaceToHIVM` 补上 `BT`/`FB`（`BiasBUF`/`FixBUF`），并在 `ascend_ir.cc` /
  `tle_ir.cc` 暴露；v1 不通过 `tile.alloc` 分配 GM/BT/FB（BT/FB 分配 lowering 未验证；
  测试可用显式 buffer 参数/视图）。
* `L12L0Op` 的 convenience builder 要求静态 rank-2 或 rank-4 memref 以及 HIVM 地址空间
  （`cbuf`、`ca`、`cb`）；rank-2 逻辑形式可接受，布局 pass 之后转换。（用
  `l12l0-layout.mlir` 风格的测试验证。）
* `fixpipe` 属性：只为该路由构建适用属性；`dual_dst_mode != NO_DUAL` 时不设置
  `sub_block_idx`；`dma_mode` 推导出来时仍需显式 materialize 或检查 builder 默认值；
  `pad_c0=None` 保留硬件默认 true；`relu`/`quant_scale` 原样传递；目标支持由 builder/
  capability 检查。

### 5.3 布局推导是唯一认识 fractal 的地方

不要在 CommonIR 中把 `dma_mode` 翻译成物理 shape。发出逻辑视图，让
`hivm-infer-data-layout` 映射：

* `L12L0Op` 声明目标布局：src = `is_transposed ? nZ : zN`，dst = `L0A ? zN : nZ`。
* `ND2NZOp` 是 ND→zN/nZ 的生产者。
* `L12UBOp` / `fixpipe` 由各自的 op 语义 / 布局接口处理。
* `tile.copy` 不应强制 `src_layout`/`dst_nz_layout`；旧的 `#tile.nd/#tile.nz` 枚举太粗，无法
  描述 `zN/nZ/zZ/nN`。

**L1 布局由哪个 op 锚定**（已对照 op 接口核对）：
* `MmadL1Op` / `BatchMmadL1Op` / `MmadMxL1Op` 实现 `OpLayoutInterface`
  （`getOperandsTargetLayout`：A = `transpose_a ? nZ : zN`，B = `transpose_b ? nZ : zN`，
  C = zN）。直接从 L1 读的 dot 路径里是 **dot op** 锚定 L1 布局，布局 pass 据此把生产它的
  GM→L1 copy 改写成 nd2nz；这条路径没有 L1→L0 copy。
* `MmadL0Op` **不是** `OpLayoutInterface` 锚点：它固定物理 L0A zN / L0B nZ，不带操作数布局
  要求。L0 这一侧的锚点是 `L12L0Op` 本身（`getOperandsTargetLayout`：src =
  `is_transposed ? nZ : zN`，dst = `L0A ? zN : nZ`），L1 的目标布局从它反向传播。因此在
  L1→L0→mmad_l0 流程里，L1 布局来自 **copy 的 `transpose` 位**（由 `tl.dot` 的 lowering 从
  `transpose_a/b` 设置，或用户通过 `CopyParams(transpose=...)` 设置；不做自动
  mirrored-shape 推导），而不是来自 `mmad_l0`。

### 5.4 同步与 core 归属

* copy op 不插入同步。跨引擎依赖由 `tle.dsa.pipe` / `tile.set_flag/wait_flag` 处理；
  `unit_flag_ctrl`（fixpipe）是未来由编译器管理的流水线优化，不是 v1 的用户旋钮。
* 路由 3–13 在 cube/MTE1/MTE2/FIX 引擎上执行。op 所在的 `tle.scope`（cube vs vector）必须
  与 TLA 规则一致（cube 路由放在 `tla.scope.cube()`）。已有的 `engine` 属性可用于诊断；
  HIVM op 的 `OpPipeTrait` 是 pipe 的事实来源。

---

## 6. 参数汇总：推导 / 显式 / 暂缓

`CopyParams` 所有字段默认 `None`；`None` 表示推导/省略/硬件默认。

| 类别 | 参数 |
|---|---|
| **总是推导**（无 API） | route、pipe/engine、tile extent、`pre_quant`（dtype 对 + `quant_scale` 存在性；直接转换 pair 为 `NO_QUANT`）、`bias_len` 静态默认值（静态 src 形状）、load_scale 的 `is_transposed`、布局（zN/nZ/zZ/nN）、`dst_continuous` |
| **默认推导，可显式覆盖** | `dma_mode`（fixpipe；由目标 rank/shape 推导；方形 2-D 歧义时覆盖/要求显式） |
| **显式，语义性** | `transpose`（仅 L1→L0）、`mx_scale`（GM→L1）、`atomic`（UB→GM）、`bias_len` 静态覆盖（L1→BT）、`dma_mode` 覆盖 |
| **显式，调优/融合** | `cache_policy`、`relu`（暴露全部模式，后端 capability 过滤）、`quant_scale`（v1 仅 QF* 推导）、`split_channels`、`pad_c0`、`ub_split`、`ub_sub_block` |
| **暂缓** | `unit_flag_ctrl`/`unit_flag_group_id`（随 pipe 调度由编译器管理）、L1→FB、nd2nz 非 NORM 模式、动态/runtime `bias_len`、`tle.dsa.copy` 的 `mask`/`other`、GM→UB 的 `NO_ALLOCATE`（需后端 `hivm.load` 扩展）、`tile.load`/`tile.store` 迁到 DMA 路由、GM/BT/FB `tile.alloc` |

刻意不从 TLA 搬过来的东西：

* 各路由的 Python 函数（`load_gm_to_l1`、`store_l0c_to_gm` …）——只留一个 `tle.dsa.copy`；
* 8 个 `*Params` 类——用一个 `CopyParams` dataclass 并做路由感知校验；
* `tla.set_atomic` 全局状态——改成每次 copy 的 `atomic` 属性（硬件 `hivm.store` 本身就有
  `atomic_kind`；如需要 `set_atomic` 可作为兼容接口保留）；
* `tla.set_ctrl`——硬件控制位，不属于 DMA 设计范围（内核需要可保留 raw op）。

---

## 7. 里程碑、风险与待定问题

### 7.1 里程碑

| M | 内容 | 验收 |
|---|---|---|
| **M0（完成）** | 把 TensorView base GM 视图 port/复用到 main；确定 base unencoded `tv.tensor_view` 作为 GM DMA 端点；不引入新的 GM view op | base GM view lowering/合法化测试 |
| **M1** | CommonIR：给 `MemorySpace` 加 `BT`/`FB`、fixpipe 属性、`tile.copy` 操作数/parser schema 和 verifier（严格 Ascend gating）；前端 `CopyParams` 全 `None` 字段 + 枚举 + 路由 1、2、5、6、9 的推导/校验；带 builder 的 lowering switch | GM↔UB、UB↔L1、L1→UB、L1→L0A/B 测试；旧 pointer 测试不变；`l12l0` transpose 测试 |
| **M2** | 路由 3、4、7、10–12（`nd2nz`、`load_scale`、静态 `l12bt`、带推导/显式 `dma_mode` 和 `pre_quant`（含直接 `NO_QUANT` pair）的 fixpipe） | 每条路由单元测试；`fixpipe` L0C→GM NZ2ND + f32→bf16；静态 bias_len 范围；`NO_ALLOCATE` 仅 nd2nz |
| **M3** | 调优/融合旋钮（`cache_policy`、`relu`、`quant_scale`、`split_channels`、`pad_c0`、`ub_split`、`ub_sub_block`）、路由感知诊断、完整路由矩阵；保持 `tile.load/store` 不变并共享路由分类 helper | 覆盖完整路由矩阵；A5 目标可用时 capability/IR 测试通过 |
| **M4** | `unit_flag` 与 pipe 调度；`L1→FB`；GM→UB 的 `NO_ALLOCATE`；动态 `bias_len`（需上游后端修改）；`mask`/`other` pointer 路径；`tile.load/store` GM→L1 / L0C→GM 迁移 | 暂缓 |

### 7.2 风险

1. **TensorView port 依赖（已在 main 解决）。** GM DMA 端点复用已 port 的 TensorView
   dialect/前端/lowering（`commonir-tv-ptr-legalize`）；不要新增并行 GM view。
2. **`tile.load`/`tile.store` 重复。** 它们目前直接 lower 到 `hivm.load/store`，绕过路由表。
   v1 保持它们不变，仅共享路由分类/分发 helper；迁移暂缓以免改变语义。
3. **cube/950 路由的布局推导。** `l12l0-layout.mlir` 验证 A5 上逻辑 rank-2 → 物理 rank-4；
   确认 flagtree pipeline 在 CommonIR lowering 之后运行 `hivm-infer-data-layout`（950 的
   regbase pipeline 已包含，需确认与 `tile.*` → `hivm.*` 的先后顺序）。目标验证需要
   C310/A5 机器（Ascend950 或 Ascend910_95）。当前可用的 C220/Ascend910B 属于不同代际，
   不能验证 A5-only lowering；在拿到 C310/A5 硬件前，使用 IR/编译级测试以及 C220 支持
   的子集验证。
4. **`fixpipe` verifier/推导约束**：NZ2NZ 要求 4-D 目标、block stride ≤ 65535、方形 2-D
   歧义、quant_scale 限制、直接 `NO_QUANT` pair；CommonIR 镜像廉价检查，其余由 capability
   profile 负责。
5. **`dma_mode` 默认值与 TLA 不同**：TLA 默认 `NZ2NZ`；推导模型对匹配的 2-D 目标选
   `NZ2ND`，对 4-D fractal 目标选 `NZ2NZ`；显式覆盖处理歧义/强制模式。在迁移说明中写明。
6. **`cache_policy` 编码与 `NO_ALLOCATE`**：`hivm.load eviction_policy` 只有 0/1；
   `hivm.nd2nz l2_cache_mode` 是原始 0..4。`NO_ALLOCATE`（值 4）已暴露但仅限 GM→L1 nd2nz；
   其硬件语义需 A5 验证。
7. **BT/FB 分配语义**：`BiasBUF`/`FixBUF` 地址空间对注释/ABI 敏感；v1 不承诺 GM/BT/FB 的
   `tile.alloc`。先在 A5 硬件/IR 测试上验证 BT buffer 构造与 lowering 再暴露分配。

### 7.3 待定问题与本版决策

本版已确定：
1. GM 操作数表示：复用 TensorView base `tv.tensor_view`（已 port 到 main）；不分配 GM
   buffer/不新增 view op；保留旧 pointer 路径。
2. `CopyParams` 字段全部默认 `None`；校验只看显式设置字段。
3. `tle.dsa.copy` 的 `shape`：保留第三位置可选参数以兼容旧 pointer 调用；对
   buffer/TensorView 端点忽略并给弃用告警。
4. `dma_mode`：由目标 rank/shape 推导；方形 2-D 歧义可显式覆盖；`transpose` 仅
   L1→L0A/B；不做自动 transpose。
5. `pre_quant`：推导，包含直接转换 `NO_QUANT` pair；v1 `quant_scale` 仅限 QF* 推导；
   `relu` 暴露全部值（后端 capability 过滤）。
6. `bias_len`：v1 静态/编译期（范围 `1..1024`）；动态暂缓。
7. `cache_policy`/`mx_scale`：cache 仅 GM→UB 与 GM→L1 nd2nz；与 GM→L1 mx_scale 冲突；
   `NO_ALLOCATE` 仅 nd2nz 暴露。
8. `tle.dsa.tile_copy`：保留为底层 raw helper，直接发 `tile.copy`；不做路由校验。
9. `mask`/`other`：v1 `tle.dsa.copy` 暂缓；现有通用 masked `tile.copy` IR 保持。
10. `tile.load`/`tile.store`：v1 不变，仅共享分发 helper。

仍待验证/暂缓：`unit_flag`、L1→FB、`NO_ALLOCATE` 语义、动态 `bias_len`（需上游后端）、
mask/other lowering、GM/BT/FB 分配、TensorView port 进度，以及 C310/A5 硬件验证
（当前只有 C220/Ascend910B，因此 A5-only 路由只做 IR/编译级及 C220 子集验证）。

---

## 附录 A — 路由表（速查）

GM 端点是 base unencoded `!tv.tensor_view`；本地端点是 `!tile.buf`。

| src | dst | HIVM op | CommonIR 属性集 | 推导依据 |
|---|---|---|---|---|
| GM view | UB | `hivm.load` | `cache_policy?` | 路由 |
| UB | GM view | `hivm.store` | `atomic?` | 路由 |
| GM view | L1 | `hivm.nd2nz` | `cache_policy?` | 路由、目标视图；与 `mx_scale` 冲突 |
| GM view | L1 (scale) | `hivm.load_scale` | 仅 `mx_scale` | 路由、dtype/形状；无 cache 属性 |
| UB | L1 | `hivm.copy` | – | 路由 |
| L1 | UB | `hivm.l12ub` | – | 路由 |
| L1 | BT | `hivm.l12bt` | `bias_len?` 静态 | 路由、静态 src 形状 |
| L1 | FB | 无 | – | 拒绝 |
| L1 | L0A | `hivm.l12l0` | `transpose?` | 路由；仅显式 |
| L1 | L0B | `hivm.l12l0` | `transpose?` | 路由；仅显式 |
| L0C | GM view | `hivm.fixpipe` | `fixpipe<...>`（+ `quant_scale` 操作数?） | 路由、目标 rank/shape、dtype 对 |
| L0C | UB | `hivm.fixpipe` | `fixpipe<...>`（+ `quant_scale` 操作数?） | 路由、目标 rank/shape、dtype 对 |
| L0C | L1 | `hivm.fixpipe` | `fixpipe<...>`（+ `quant_scale` 操作数?） | 路由、目标 rank/shape、dtype 对 |
| GM ptr | UB | `memref.copy` | 旧路径 | 已有 |
| UB | GM ptr | `memref.copy` | 旧路径 | 已有 |
| ptr tensor | UB | `triton.load` + `hivm.copy` | predication (mask/other) | 已有 |
| UB | ptr tensor | `triton.store` | predication | 已有 |

## 附录 B — 各路由前端约束（来自 TLA docstring，需在 verifier 中镜像）

* **GM→UB**：dtype 相同；目标 burst 32B 对齐；视图形状兼容。
* **UB→GM**：dtype 相同；原子 add/max/min 使用 `atomic`。
* **GM→L1 ND2NZ**：f16/bf16/f32（fp8 实验性）；GM base view 为 ND 且最后一维连续；
  f32 的有效地址 / 行 stride / 宽度 32B 对齐；目标 L1 为 NZ，物理形状
  `(N/C, M/16, 16, C)`，f32 时 C=8，f16/bf16 时 C=16，fp8 时 C=32。`cache_policy` 映射
  到 `l2_cache_mode`；`NO_ALLOCATE` 仅此处 nd2nz 允许；与 `mx_scale=True` 冲突。
* **GM→L1 scale**：目标 dtype 为 int8/uint8；源逻辑 `(rows, K//32)` 在 K 维连续；目标 4-D
  `(rows//16, (K//32+1)//2, 16, 2)`；无 cache 配置。
* **UB→L1**（950）：dtype 匹配 f16/bf16/f32；物理布局兼容；最后一维连续；地址/宽度/stride
  32B 对齐。
* **L1→UB**：dtype 匹配 f16/bf16/f32；NZ 源为连续的 `(16, C)` block 且不重叠；ND 目标最后
  一维连续；32B 对齐。
* **L1→BT**：静态 `bias_len` 默认 `src.shape[-1]`；v1 拒绝 runtime 值；后端检查
  dtype/layout 以及静态范围 `1..1024`。
* **L1→L0A/B**：dtype 匹配 f16/bf16/f32；逻辑 L0A `[M,K]`、L0B `[K,N]`；物理内维 `(16, C0)`，
  C0 = 16（f16/bf16）/ 8（f32）；K 与 M/N 为 16 的倍数；不做舍入或补零。
* **L0C→GM/UB/L1**：L0C 源为 f32/i32；`dma_mode` 由目标 rank/shape 推导（rank-4 fractal
  → NZ2NZ；匹配 2-D shape → NZ2ND；非方阵转置 2-D → NZ2DN；方形歧义需显式覆盖）；
  `pre_quant` 推导，包含直接 `NO_QUANT` pair（f32→i8/u8、i32→f16、同 dtype）；
  `quant_scale` 仅 v1 QF* 推导；`relu` 暴露全部模式并由 capability 过滤；L0C→UB NZ2NZ
  要求 4-D blocked 目标且 block stride ≤ 65535；`split_channels`/`pad_c0` 仅 L0C→L1；
  `ub_split`/`ub_sub_block` 仅 L0C→UB；dual split 时省略 `sub_block_idx`。

## 附录 C — 文件/符号索引

| 符号 | 路径 |
|---|---|
| TLA DMA 前端（文档 + 检查） | `triton-ascend/third_party/ascend/language/tla/dma.py` |
| TLA DMA op 映射 | `AscendNPU-IR/bishengir/python/npuir/tla/dma.py` |
| HIVM DMA ops | `AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/IR/HIVMDMAOps.td` |
| `L12L0Op` builder / 布局接口 | `.../lib/Dialect/HIVM/IR/HIVMMacroOps.cpp:2152`, `:2225` |
| `l12l0` lowering / 布局测试 | `.../lib/Conversion/HIVMToStandard/regbase/HIVMToStandard.cpp:395`, `.../test/Dialect/HIVM/l12l0-layout.mlir` |
| Fixpipe capability profile | `.../include/bishengir/Target/NPU/DMA/Fixpipe/FixpipeCapabilityProfile.td` |
| `hivm-verify-capability` pass | `.../include/bishengir/Dialect/HIVM/Transforms/Passes.td:2167` |
| CommonIR copy op | `flagtree/third_party/flir/include/mlir-ext/Dialect/CommonIR/IR/CommonIROps.td:239` |
| CommonIR copy verifier | `flagtree/third_party/flir/lib/Dialect/CommonIR/IR/CommonIROps.cpp:162` |
| CommonIR → HIVM lowering | `flagtree/third_party/ascend/lib/CommonIRToHIVM/CommonIRToHIVM.cpp:362` |
| TensorView dialect / base GM view | `flagtree/third_party/flir/include/triton-shared/Dialect/TensorView/IR/` |
| TensorView 指针合法化 | `commonir-tv-ptr-legalize` / TensorView conversion passes |
| TLE 前端 copy / 参数 | `flagtree/python/triton/experimental/tle/language/dsa/ascend/{compat,semantic}.py` |
| TLE 前端 builder 绑定 | `flagtree/third_party/ascend/tle_dsa/tle_ir.cc:525`（含 `attrToMemSpace`） |
| Python 地址空间绑定 | `flagtree/third_party/ascend/ascend_ir.cc`（AddressSpace enum） |
| 地址空间映射 | `CommonIRToHIVM.cpp:100`（`mapMemSpaceToHIVM`） |
| TensorView port | `python/triton/experimental/tle/language/{tile.py,dsa/ascend/{compat,semantic}.py}`、`third_party/ascend/lib/CommonIRToHIVM/TensorView*.cpp`，已 port 到 main |
