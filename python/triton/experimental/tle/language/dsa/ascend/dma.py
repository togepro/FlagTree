# Copyright 2026- Xcoresigma Technology Co., Ltd
"""Route-aware parameters and validation for ``tle.dsa.copy`` on Ascend."""
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Dict, Optional

import triton.language as tl
from triton.language.core import _unwrap_if_constexpr

from .types import buffer


class L2CachePolicy(Enum):
    __triton_compile_time_value__ = True
    DEFAULT = "default"
    EVICT_FIRST = "evict_first"
    EVICT_LAST = "evict_last"
    NO_ALLOCATE = "no_allocate"


class ReluMode(Enum):
    __triton_compile_time_value__ = True
    NONE = "none"
    RELU = "relu"
    LEAKY_RELU = "leaky_relu"
    PRELU = "prelu"


class FixpipeDMAMode(Enum):
    __triton_compile_time_value__ = True
    NZ2NZ = "nz2nz"
    NZ2ND = "nz2nd"
    NZ2DN = "nz2dn"


class UBSplitMode(Enum):
    __triton_compile_time_value__ = True
    SINGLE = "single"
    ROW_SPLIT = "row_split"
    COLUMN_SPLIT = "column_split"


class SubBlock(Enum):
    __triton_compile_time_value__ = True
    SUB0 = 0
    SUB1 = 1


class AtomicKind(Enum):
    __triton_compile_time_value__ = True
    NONE = "none"
    ADD = "add"
    MAX = "max"
    MIN = "min"


@dataclass(frozen=True)
class CopyParams:
    __triton_compile_time_value__ = True
    """Optional parameters for a DMA copy route.

    All fields default to None. None means derive, omit, or use the hardware
    default; route validation only checks explicitly set (non-None) fields.
    """

    cache_policy: Optional[L2CachePolicy] = None
    mx_scale: Optional[bool] = None
    transpose: Optional[bool] = None
    bias_len: Optional[int] = None
    dma_mode: Optional[FixpipeDMAMode] = None
    relu: Optional[ReluMode] = None
    quant_scale: Optional[Any] = None
    split_channels: Optional[bool] = None
    pad_c0: Optional[bool] = None
    ub_split: Optional[UBSplitMode] = None
    ub_sub_block: Optional[SubBlock] = None
    atomic: Optional[AtomicKind] = None


def is_buffer(value: Any) -> bool:
    return isinstance(value, buffer)


def is_tensor_view(value: Any) -> bool:
    """Duck-type the TensorView value without coupling to a not-yet-ported class."""
    if isinstance(value, (buffer, tl.tensor)):
        return False
    cls_name = type(value).__name__.lower()
    if "tensor_view" in cls_name or cls_name == "tensorview":
        return True
    return (hasattr(value, "handle") and hasattr(value, "shape") and
            hasattr(value, "dtype") and getattr(value, "space", None) is None and
            hasattr(type(value), "__module__") and
            "tensor" in type(value).__module__.lower())


def is_dma_endpoint(value: Any) -> bool:
    return is_buffer(value) or is_tensor_view(value)


def _space_name(value: Any) -> Optional[str]:
    if is_tensor_view(value):
        return "gm"
    if not is_buffer(value):
        return None
    space = value.space
    if space is None:
        return None
    if hasattr(space, "real_address_space"):
        real = space.real_address_space
        name = getattr(real, "name", None)
        if name:
            return str(name).lower()
    name = getattr(space, "name", None)
    if name:
        return str(name).lower()
    return str(space).lower()


def _shape_of(value: Any):
    shape = getattr(value, "shape", None)
    if shape is None:
        ty = getattr(value, "type", None)
        shape = getattr(ty, "shape", None)
    if shape is None:
        return None
    try:
        return [int(_unwrap_if_constexpr(s)) for s in shape]
    except Exception:
        return None


def _dtype_of(value: Any):
    dt = getattr(value, "dtype", None)
    if dt is None:
        ty = getattr(value, "type", None)
        dt = getattr(ty, "element_ty", None)
    return _unwrap_if_constexpr(dt)


def _dtype_key(dt) -> str:
    if dt == getattr(tl, "float32", None):
        return "f32"
    if dt == getattr(tl, "float16", None):
        return "f16"
    if dt == getattr(tl, "bfloat16", None):
        return "bf16"
    if dt == getattr(tl, "int32", None):
        return "i32"
    if dt == getattr(tl, "int8", None):
        return "i8"
    if dt == getattr(tl, "uint8", None):
        return "u8"
    return str(dt)


def _check_field_kind(name: str, value: Any, expected: type):
    if value is not None and not isinstance(value, expected):
        raise TypeError(
            f"CopyParams.{name} must be a {expected.__name__}, got {type(value).__name__}"
        )


def _derive_pre_quant(src_dt: str, dst_dt: str, has_scale: bool) -> str:
    if has_scale:
        if src_dt == "f32" and dst_dt == "f16":
            return "qf322f16_pre"
        if src_dt == "f32" and dst_dt == "bf16":
            return "qf322bf16_pre"
        if src_dt == "f32" and dst_dt == "f32":
            return "qf322f32_pre"
        raise ValueError(
            f"quant_scale is not supported for {src_dt}->{dst_dt} in v1; "
            "only f32->f16, f32->bf16, and f32->f32 scale derivations are allowed"
        )
    if src_dt == "f32" and dst_dt == "f16":
        return "f322f16"
    if src_dt == "f32" and dst_dt == "bf16":
        return "f322bf16"
    if src_dt == "i32" and dst_dt == "i8":
        return "s322i8"
    return "no_quant"


def _logical_l0c_shape(shape):
    if shape is None:
        return None
    if len(shape) == 2:
        return shape
    # Physical L0C view convention on A5: [N/16, M/16, 16, 16].
    if len(shape) == 4 and shape[2] == 16 and shape[3] == 16:
        return [shape[1] * shape[2], shape[0] * shape[3]]
    return None


def _derive_dma_mode(params: CopyParams, src, dst) -> str:
    dst_shape = _shape_of(dst)
    src_shape = _shape_of(src)
    if params.dma_mode is not None:
        mode = params.dma_mode.value
        if dst_shape is not None:
            if mode == "nz2nz" and len(dst_shape) != 4:
                raise ValueError("CopyParams.dma_mode=NZ2NZ requires a rank-4 fractal destination")
            if mode in ("nz2nd", "nz2dn") and len(dst_shape) != 2:
                raise ValueError("CopyParams.dma_mode=NZ2ND/NZ2DN requires a rank-2 destination")
        return mode
    if dst_shape is None:
        raise ValueError(
            "fixpipe dma_mode cannot be derived without destination shape; "
            "provide CopyParams(dma_mode=...)"
        )
    if len(dst_shape) == 4:
        return "nz2nz"
    if len(dst_shape) != 2:
        raise ValueError(
            f"fixpipe destination rank {len(dst_shape)} is not supported; "
            "expected rank 2 (ND) or rank 4 (fractal) or explicit dma_mode"
        )
    logical = _logical_l0c_shape(src_shape)
    if logical is None:
        raise ValueError(
            "fixpipe dma_mode cannot be derived because the L0C source logical "
            "shape is unavailable; provide CopyParams(dma_mode=...)"
        )
    if dst_shape == logical:
        if logical[0] == logical[1]:
            raise ValueError(
                "square rank-2 fixpipe destination is ambiguous between NZ2ND "
                "and NZ2DN; provide CopyParams(dma_mode=...)"
            )
        return "nz2nd"
    if logical[0] != logical[1] and dst_shape == [logical[1], logical[0]]:
        return "nz2dn"
    raise ValueError(
        f"cannot derive fixpipe dma_mode from destination shape {dst_shape} "
        f"and source logical shape {logical}; provide CopyParams(dma_mode=...)"
    )


_FIXPIPE_FIELDS = ("dma_mode", "relu", "quant_scale", "split_channels",
                   "pad_c0", "ub_split", "ub_sub_block")


def normalize_copy_params(src, dst, params: Optional[CopyParams]) -> Dict[str, Any]:
    """Validate route/params at trace time and return normalized builder attrs."""
    if params is None:
        params = CopyParams()
    elif not isinstance(params, CopyParams):
        raise TypeError(f"params must be CopyParams, got {type(params).__name__}")

    values = {}
    for f in fields(params):
        values[f.name] = _unwrap_if_constexpr(getattr(params, f.name))

    _check_field_kind("cache_policy", values["cache_policy"], L2CachePolicy)
    _check_field_kind("relu", values["relu"], ReluMode)
    _check_field_kind("dma_mode", values["dma_mode"], FixpipeDMAMode)
    _check_field_kind("ub_split", values["ub_split"], UBSplitMode)
    _check_field_kind("ub_sub_block", values["ub_sub_block"], SubBlock)
    _check_field_kind("atomic", values["atomic"], AtomicKind)

    src_space = _space_name(src)
    dst_space = _space_name(dst)
    if src_space is None or dst_space is None:
        raise ValueError("tle.dsa.copy buffer endpoints require a memory space")
    route = (src_space, dst_space)
    supported = {
        ("gm", "ub"), ("ub", "gm"), ("gm", "l1"), ("ub", "l1"),
        ("l1", "ub"), ("l1", "l0a"), ("l1", "l0b"), ("l1", "bt"),
        ("l1", "fb"), ("l0c", "gm"), ("l0c", "ub"), ("l0c", "l1"),
        ("ub", "ub"),
    }
    if route == ("l1", "fb"):
        raise NotImplementedError(
            "L1->FB DMA has no backend operation; route is reserved/deferred"
        )
    if route not in supported:
        raise ValueError(
            f"unsupported tle.dsa.copy route {src_space}->{dst_space}; "
            "supported DMA routes are GM<->UB, GM<->L1, UB<->L1, UB->GM, "
            "L1->L0A/B, L1->BT, L0C->GM/UB/L1, and UB->UB"
        )

    def reject_unless(name, allowed):
        if values[name] is not None and route not in allowed:
            allowed_routes = ", ".join(f"{a}->{b}" for a, b in sorted(allowed))
            raise ValueError(
                f"CopyParams.{name} does not apply to route {src_space}->{dst_space}; "
                f"allowed routes: {allowed_routes}"
            )

    reject_unless("cache_policy", {("gm", "ub"), ("gm", "l1")})
    reject_unless("mx_scale", {("gm", "l1")})
    reject_unless("transpose", {("l1", "l0a"), ("l1", "l0b")})
    reject_unless("bias_len", {("l1", "bt")})
    reject_unless("atomic", {("ub", "gm")})
    for name in _FIXPIPE_FIELDS:
        reject_unless(name, {("l0c", "gm"), ("l0c", "ub"), ("l0c", "l1")})
    reject_unless("split_channels", {("l0c", "l1")})
    reject_unless("pad_c0", {("l0c", "l1")})
    reject_unless("ub_split", {("l0c", "ub")})
    reject_unless("ub_sub_block", {("l0c", "ub")})

    if values["mx_scale"] is not None and not isinstance(values["mx_scale"], bool):
        raise TypeError("CopyParams.mx_scale must be a bool or None")
    for bname in ("transpose", "split_channels", "pad_c0"):
        if values[bname] is not None and not isinstance(values[bname], bool):
            raise TypeError(f"CopyParams.{bname} must be a bool or None")

    cache_policy = values["cache_policy"]
    mx_scale = values["mx_scale"]
    if mx_scale is True and cache_policy is not None:
        raise ValueError(
            "CopyParams.mx_scale=True and CopyParams.cache_policy are mutually "
            "exclusive on GM->L1"
        )
    if route == ("gm", "ub") and cache_policy is L2CachePolicy.NO_ALLOCATE:
        raise ValueError("CopyParams.cache_policy=NO_ALLOCATE is not supported on GM->UB")
    bias_len = values["bias_len"]
    if route == ("l1", "bt"):
        src_shape = _shape_of(src)
        if bias_len is None:
            if not src_shape or not src_shape:
                raise ValueError("L1->BT bias_len requires a static source shape")
            bias_len = src_shape[-1]
        if not isinstance(bias_len, int) or isinstance(bias_len, bool):
            raise TypeError("L1->BT bias_len must be a compile-time integer in v1")
        if not 1 <= bias_len <= 1024:
            raise ValueError("L1->BT bias_len must be in [1, 1024]")

    dma_mode = None
    pre_quant = None
    has_quant_scale = values["quant_scale"] is not None
    if route[0] == "l0c":
        dma_mode = _derive_dma_mode(params, src, dst)
        src_dt = _dtype_key(_dtype_of(src))
        dst_dt = _dtype_key(_dtype_of(dst))
        pre_quant = _derive_pre_quant(src_dt, dst_dt, has_quant_scale)
        if values["quant_scale"] is not None:
            qs = values["quant_scale"]
            if isinstance(qs, tl.tensor) and qs.shape:
                raise ValueError("quant_scale must be a scalar")
            if not isinstance(qs, (int, float, tl.tensor, tl.constexpr)):
                raise TypeError(f"CopyParams.quant_scale must be a scalar, got {type(qs).__name__}")
        if values["ub_sub_block"] is not None:
            ub_split = values["ub_split"]
            if ub_split is not None and ub_split is not UBSplitMode.SINGLE:
                raise ValueError(
                    "CopyParams.ub_sub_block cannot be combined with a split ub_split"
                )
        if values["split_channels"] is not None and route != ("l0c", "l1"):
            raise ValueError("CopyParams.split_channels applies only to L0C->L1")
        if values["pad_c0"] is not None and route != ("l0c", "l1"):
            raise ValueError("CopyParams.pad_c0 applies only to L0C->L1")

    normalized = {
        "cache_policy": cache_policy.value if cache_policy is not None else None,
        "mx_scale": bool(mx_scale) if mx_scale is not None else False,
        "transpose": bool(values["transpose"]) if values["transpose"] is not None else False,
        "bias_len": bias_len,
        "dma_mode": dma_mode,
        "pre_quant": pre_quant,
        "relu": values["relu"].value if values["relu"] is not None else None,
        "quant_scale": values["quant_scale"],
        "split_channels": values["split_channels"],
        "pad_c0": values["pad_c0"],
        "ub_split": values["ub_split"].value if values["ub_split"] is not None else None,
        "ub_sub_block": (
            "sub0" if values["ub_sub_block"] is SubBlock.SUB0
            else "sub1" if values["ub_sub_block"] is SubBlock.SUB1
            else None
        ),
        "atomic": values["atomic"].value if values["atomic"] is not None else None,
    }
    return normalized
