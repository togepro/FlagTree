# Copyright 2026- Xcoresigma Technology Co., Ltd

from typing import List, Union
from triton.language import core as tl
from triton.language import semantic as tl_semantic
from triton._C.libtriton import ir
from .types import buffer, buffer_type, address_space


def wrap_tensor(x, scalar_ty, ret_shape):
    if ret_shape:
        res_ty = tl.block_type(scalar_ty, ret_shape)
    else:
        # 0d-tensor -> scalar
        res_ty = scalar_ty
    return tl.tensor(x, res_ty)


def scalar_constant(value, dtype: tl.dtype, builder: ir.builder) -> tl.tensor:
    # assert value.numel.value == 1, "only accepts size-1 tensor"
    if isinstance(value, tl.constexpr):
        value = builder.get_int32(value)
        return tl.tensor(value, dtype)

    if isinstance(value, int):
        value = builder.get_int32(value)
        return tl.tensor(value, dtype)

    if value.dtype.is_int():
        return tl.tensor(value.handle, dtype)


def _binary_op_type_checking(input: tl.tensor, other: tl.tensor, builder: ir.builder):
    semantic = tl_semantic.TritonSemantic(builder)
    return semantic.binary_op_type_checking_impl(input, other, True, True)


def copy(src, dst, shape: List[Union[tl.constexpr, int]], inter_no_alias: bool, builder: ir.builder):
    """
    Generate a unified CommonIR copy op.

    The CommonIR POC needs TLE DSA and future GPGPU paths to share one IR
    vocabulary. Therefore the public tle.dsa.copy frontend emits tile.copy
    instead of the older TLE-specific dsa_copy op.
    """
    tile_copy(src, dst, shape, inter_no_alias, builder)


def _tile_buffer_binary_op(input: buffer, other: buffer, result: buffer, op_name: str, builder: ir.builder):
    # commonir: route buffer arithmetic through tile.to_tensor/tile.store_tensor.
    lhs = tile_to_tensor(input, False, builder)
    rhs = tile_to_tensor(other, False, builder)
    semantic = tl_semantic.TritonSemantic(builder)

    if op_name == "add":
        value = semantic.add(lhs, rhs, True)
    elif op_name == "sub":
        value = semantic.sub(lhs, rhs, True)
    elif op_name == "mul":
        value = semantic.mul(lhs, rhs, True)
    elif op_name == "div":
        value = semantic.truediv(lhs, rhs)
    elif op_name == "max":
        value = semantic.maximum(lhs, rhs, tl.PropagateNan.NONE)
    elif op_name == "min":
        value = semantic.minimum(lhs, rhs, tl.PropagateNan.NONE)
    else:
        raise ValueError(f"unsupported tile buffer binary op: {op_name}")

    tile_store_tensor(value, result, builder)


def add(input: buffer, other: buffer, result: buffer, builder: ir.builder):
    _tile_buffer_binary_op(input, other, result, "add", builder)


def sub(input: buffer, other: buffer, result: buffer, builder: ir.builder):
    _tile_buffer_binary_op(input, other, result, "sub", builder)


def mul(input: buffer, other: buffer, result: buffer, builder: ir.builder):
    _tile_buffer_binary_op(input, other, result, "mul", builder)


def div(input: buffer, other: buffer, result: buffer, builder: ir.builder):
    _tile_buffer_binary_op(input, other, result, "div", builder)


def max(input: buffer, other: buffer, result: buffer, builder: ir.builder):
    _tile_buffer_binary_op(input, other, result, "max", builder)


def min(input: buffer, other: buffer, result: buffer, builder: ir.builder):
    _tile_buffer_binary_op(input, other, result, "min", builder)


def alloc(etype: tl.dtype, shape: List[tl.constexpr], address_space: address_space, builder: ir.builder) -> buffer:
    """Allocate a unified CommonIR buffer for the public tle.dsa.alloc API."""
    return tile_alloc(etype, shape, address_space, builder)


def to_buffer(
    tensor: tl.tensor,
    address_space: address_space,
    bind_buffer: buffer,
    builder: ir.builder,
) -> buffer:
    """Convert a ranked tensor to a unified CommonIR buffer."""
    return tile_to_buffer(tensor, address_space, bind_buffer, builder)


def to_tensor(memref: buffer, writable: bool, builder: ir.builder, target_shape=None) -> tl.tensor:
    """Convert a unified CommonIR buffer back to a ranked tensor."""
    return tile_to_tensor(memref, writable, builder, target_shape=target_shape)


def insert_slice(ful: tl.tensor, sub: tl.tensor, offsets: List[tl.tensor], sizes: List[int], strides: List[int],
                 builder: ir.builder) -> tl.tensor:
    sizes_int = tl._unwrap_shape(sizes)
    strides_int = tl._unwrap_shape(strides)
    assert (len(ful.shape) == len(offsets))
    assert (len(ful.shape) == len(sizes_int))
    assert (len(ful.shape) == len(strides_int))
    assert (all([s >= 1 for s in sizes_int]))
    assert (all([s >= 0 for s in strides_int]))
    new_offsets = [o.handle for o in offsets]
    ret_type = tl.block_type(ful.type.scalar, ful.shape)
    out = builder.create_dsa_insert_slice(ful.handle, sub.handle, new_offsets, sizes_int, strides_int)
    return tl.tensor(out, ret_type)


def extract_slice(ful: tl.tensor, offsets: List[tl.tensor], sizes: List[int], strides: List[int],
                  builder: ir.builder) -> tl.tensor:
    sizes_int = tl._unwrap_shape(sizes)
    strides_int = tl._unwrap_shape(strides)
    assert (len(ful.shape) == len(offsets))
    assert (len(ful.shape) == len(sizes_int))
    assert (len(ful.shape) == len(strides_int))
    assert (all([s >= 1 for s in sizes_int]))
    assert (all([s >= 0 for s in strides_int]))
    new_offsets = [o.handle for o in offsets]
    ret_type = tl.block_type(ful.type.scalar, sizes_int)
    out = builder.create_dsa_extract_slice(ful.handle, new_offsets, sizes_int, strides_int)
    return tl.tensor(out, ret_type)


def extract_element(src: tl.tensor, indice: List[tl.tensor], builder: ir.builder):
    if len(src.shape) != len(indice):
        raise ValueError("Indice's rank must be equal to src tensor's rank")

    new_indice = [i.handle for i in indice]
    result = builder.create_dsa_extract_scalar(src.handle, new_indice)
    return wrap_tensor(result, src.type.scalar, None)


def subview(src: buffer, offsets: List[tl.tensor], sizes: List[tl.constexpr], strides: List[tl.constexpr],
            builder: ir.builder) -> buffer:
    """Extract a subview using unified CommonIR for the public tle.dsa.subview API."""
    return tile_subview(src, offsets, sizes, strides, builder)


# ==============================================================================
# CommonIR semantic functions — emit tile.* ops
# ==============================================================================


def tile_alloc(etype: tl.dtype, shape: List[tl.constexpr], address_space: address_space, builder: ir.builder) -> buffer:
    """Allocate a buffer using tile.alloc."""
    shape = tl._unwrap_shape(shape)
    if not isinstance(shape, (tuple, list)):
        raise TypeError("shape must be list/tuple")
    etype = tl._unwrap_if_constexpr(etype)
    address_space = tl._unwrap_if_constexpr(address_space)
    element_ty_ir = etype.to_ir(builder)
    addr_space_attr = (address_space.to_ir(builder) if address_space else builder.dsa_get_null_attr())
    tile_buf_ty = builder.tile_get_buffer_type(shape, element_ty_ir, addr_space_attr)
    handle = builder.create_tile_alloc(tile_buf_ty)
    buffer_ty = buffer_type(element_ty=etype, shape=shape, space=address_space)
    return buffer(handle, buffer_ty)


def tile_copy(src, dst, shape: List[Union[tl.constexpr, int]], inter_no_alias: bool, builder: ir.builder):
    """Copy data using tile.copy (low-level raw helper, no route validation)."""
    shape = [scalar_constant(x, tl.int32, builder) for x in shape]
    builder.create_tile_copy(src.handle, dst.handle, [s.handle for s in shape], inter_no_alias)


def copy_route(src, dst, inter_no_alias: bool, attrs: dict, quant_scale_handle, builder: ir.builder):
    """Emit a route-aware tile.copy with Optional CopyParams attributes."""
    builder.create_tile_copy_route(
        src.handle,
        dst.handle,
        inter_no_alias,
        attrs["cache_policy"],
        bool(attrs["mx_scale"]),
        bool(attrs["transpose"]),
        attrs["bias_len"],
        attrs["dma_mode"],
        attrs["pre_quant"],
        attrs["relu"],
        quant_scale_handle,
        attrs["split_channels"],
        attrs["pad_c0"],
        attrs["ub_split"],
        attrs["ub_sub_block"],
        attrs["atomic"],
    )


def tile_store_tensor(tensor: tl.tensor, dst: buffer, builder: ir.builder):
    """Store a ranked tensor value back into a CommonIR buffer."""
    if not isinstance(dst, buffer):
        raise TypeError("dst must be a buffer")
    builder.create_tile_store_tensor(tensor.handle, dst.handle)


def tile_to_buffer(
    tensor: tl.tensor,
    address_space: address_space,
    bind_buffer: buffer,
    builder: ir.builder,
) -> buffer:
    """Convert a ranked tensor to a CommonIR buffer using tile.store_tensor."""
    if not isinstance(tensor.shape, (tl.tuple, tuple, list)) or not tensor.shape:
        raise TypeError("scalar type cannot be converted to buffer")

    shape = tl._unwrap_shape(tensor.shape)
    if bind_buffer is not None:
        if not isinstance(bind_buffer, buffer):
            raise TypeError("bind_buffer must be a buffer or None")
        if bind_buffer.shape != list(shape):
            raise ValueError(f"bind_buffer shape {bind_buffer.shape} does not match tensor shape {list(shape)}")
        dst = bind_buffer
    else:
        address_space = tl._unwrap_if_constexpr(address_space)
        dst = tile_alloc(tensor.dtype, shape, address_space, builder)

    tile_store_tensor(tensor, dst, builder)
    return dst


def tile_subview(src: buffer, offsets: List[tl.tensor], sizes: List[tl.constexpr], strides: List[tl.constexpr],
                 builder: ir.builder) -> buffer:
    """Extract subview using tile.subview."""
    new_offsets = [offset.handle for offset in offsets]
    sizes_int = tl._unwrap_shape(sizes)
    strides_int = tl._unwrap_shape(strides)

    result_handle = builder.create_tile_subview(src.handle, new_offsets, sizes_int, strides_int)

    if src.strides:
        src_memory_strides = src.strides
    else:
        src_memory_strides = []
        stride = 1
        for dim_size in reversed(src.shape):
            if dim_size < 0:
                raise ValueError("Cannot compute strides for buffer with dynamic dimensions")
            src_memory_strides.insert(0, stride)
            stride *= dim_size

    result_memory_strides = []
    for src_stride, subview_stride in zip(src_memory_strides, strides_int):
        result_memory_strides.append(src_stride * subview_stride)

    buffer_ty = buffer_type(element_ty=src.dtype, shape=sizes_int, space=src.space, strides=result_memory_strides)
    return buffer(result_handle, buffer_ty)


def tile_to_tensor(memref: buffer, writable: bool, builder: ir.builder, target_shape=None) -> tl.tensor:
    """Convert buffer to tensor view using tile.to_tensor."""
    if not isinstance(memref, buffer):
        raise TypeError("memref must be buffer")

    shape = memref.shape
    if target_shape:
        shape = tl._unwrap_shape(target_shape)
    if not isinstance(shape, (tuple, list)):
        raise TypeError("shape must be list/tuple")
    tensor_type = tl.block_type(memref.dtype, shape)

    handle = builder.create_tile_to_tensor(memref.handle, writable)
    return tl.tensor(handle, tensor_type)


def _enum_value(value):
    value = tl._unwrap_if_constexpr(value)
    return int(getattr(value, "value", value))


def set_flag(producer_pipe, consumer_pipe, event_id, builder: ir.builder):
    """Cross-engine set_flag using tile.set_flag."""
    builder.create_tile_set_flag(_enum_value(producer_pipe), _enum_value(consumer_pipe), _enum_value(event_id))


def wait_flag(producer_pipe, consumer_pipe, event_id, builder: ir.builder):
    """Cross-engine wait_flag using tile.wait_flag."""
    builder.create_tile_wait_flag(_enum_value(producer_pipe), _enum_value(consumer_pipe), _enum_value(event_id))


def pipe_barrier(pipe, builder: ir.builder):
    """Intra-engine pipe_barrier using tile.pipe_barrier."""
    builder.create_tile_pipe_barrier(_enum_value(pipe))


def tensor_to_tile(src: tl.tensor, space: address_space, builder: ir.builder) -> buffer:
    """Convert a tt.ptr/tensor to a !tile.buf.

    Wraps the tensor handle as a buffer — the actual data copy is done
    by tile_copy.  If space is given, allocates a new buffer first.
    """
    shape = getattr(src, 'shape', None)
    if not shape or not isinstance(shape, (tuple, list)):
        # Block pointer / scalar: wrap as-is without shape
        buffer_ty = buffer_type(element_ty=src.dtype, shape=[], space=space)
        return buffer(src.handle, buffer_ty)

    if space is not None:
        space = tl._unwrap_if_constexpr(space)
        addr_space_attr = space.to_ir(builder)
        element_ty_ir = src.dtype.to_ir(builder)
        shape = list(shape)
        tile_buf_ty = builder.tile_get_buffer_type(shape, element_ty_ir, addr_space_attr)
        buf_handle = builder.create_tile_alloc(tile_buf_ty)
        builder.create_tile_copy(src.handle, buf_handle, [], False)
        buffer_ty = buffer_type(element_ty=src.dtype, shape=shape, space=space)
        return buffer(buf_handle, buffer_ty)
    else:
        shape = list(shape)
        buffer_ty = buffer_type(element_ty=src.dtype, shape=shape, space=None)
        return buffer(src.handle, buffer_ty)


def tile_gm_offset(base, indices: List[tl.tensor], strides: List[tl.tensor], builder: ir.builder) -> tl.tensor:
    """Compute GM offset using tile.gm_offset."""
    idx_handles = [i.handle for i in indices]
    stride_handles = [s.handle for s in strides]
    handle = builder.create_tile_gm_offset(base.handle, idx_handles, stride_handles)
    return tl.tensor(handle, base.type)


def tile_cube_launch(a: buffer, b: buffer, acc: buffer, stage_a: buffer, stage_b: buffer, dst, transpose_a: bool,
                     transpose_b: bool, init: bool, mma: str, builder: ir.builder):
    """Launch Cube work using tile.cube_launch."""
    for name, value in [
        ("a", a),
        ("b", b),
        ("acc", acc),
        ("stage_a", stage_a),
        ("stage_b", stage_b),
    ]:
        if not isinstance(value, buffer):
            raise TypeError(f"{name} must be a buffer")
    builder.create_tile_cube_launch(
        a.handle,
        b.handle,
        acc.handle,
        stage_a.handle,
        stage_b.handle,
        dst.handle,
        bool(transpose_a),
        bool(transpose_b),
        bool(init),
        str(mma) if mma is not None else "",
    )


def tile_cube_wait(builder: ir.builder):
    """Wait for Cube work using tile.cube_wait."""
    builder.create_tile_cube_wait()


# TensorView helpers shared with the TLE TensorView frontend.
from ...tile import tensor_view as _tensor_view

_UNBOUNDED_EXTENT = 2**63 - 1


def _unwrap_outer_constexpr(value):
    return value.value if isinstance(value, tl.constexpr) else value


def _convert_extent_to_ir(elem, builder, is_shape=False):
    """Convert one `shape`/`strides` entry to an i64 IR Value."""
    elem = tl._unwrap_if_constexpr(elem)
    if isinstance(elem, int):
        assert -2**63 <= elem < 2**63, \
            f"TensorView `shape`/`strides` are 64 bit, got {elem} which is out of range"
        if is_shape and (not isinstance(elem, bool) and elem <= 0):
            raise ValueError(f"TensorView `shape` dimensions must be positive, got {elem}")
        return builder.get_int64(elem)
    if isinstance(elem, tl.tensor):
        return elem.handle
    raise TypeError(f"Unsupported shape/strides element type: {type(elem)}")


def _convert_extents_to_ir(list_like, builder, is_shape=False):
    list_like = _unwrap_outer_constexpr(list_like)
    if hasattr(list_like, "__iter__"):
        return [_convert_extent_to_ir(elem, builder, is_shape) for elem in list_like]
    return [_convert_extent_to_ir(list_like, builder, is_shape)]


def _tv_static_extents(list_like):
    list_like = _unwrap_outer_constexpr(list_like)
    values = list(list_like) if hasattr(list_like, "__iter__") else [list_like]
    out = []
    for value in values:
        try:
            value = tl._unwrap_if_constexpr(value)
        except Exception:
            pass
        out.append(value if isinstance(value, int) and not isinstance(value, bool) else None)
    return tuple(out)


def _tv_constants(values, name, expected_length=None):
    values = _unwrap_outer_constexpr(values)
    values = list(values) if hasattr(values, "__iter__") else [values]
    values = [tl._unwrap_if_constexpr(value) for value in values]
    if expected_length is not None and len(values) != expected_length:
        raise ValueError(f"Expected {expected_length} entries in `{name}`, but got {len(values)}")
    if not all(isinstance(value, int) for value in values):
        raise ValueError(f"Expected constant integers in `{name}`")
    return values


def _tv_padding_value(value, element_ty):
    value = tl._unwrap_if_constexpr(value)
    if value not in ("zero", "nan", "inf", "-inf"):
        raise ValueError("Expected `padding_value` to be one of: zero, nan, inf, -inf")
    if value != "zero" and not element_ty.is_floating():
        raise ValueError("Expected a floating-point TensorView for nan or infinity padding")
    return value


def _make_tensor_view(base, shape, strides, builder):
    """Build the unencoded base view from a scalar pointer."""
    if not base.type.is_ptr() or base.type.element_ty.is_block():
        raise ValueError("Expected `base` to be a pointer type (but not a block pointer type or others)")
    if base.type.element_ty == tl.int1:
        semantic = tl_semantic.TritonSemantic(builder)
        base = semantic.cast(base, tl.pointer_type(tl.int8, base.type.address_space))
    static_shape = _tv_static_extents(shape)
    static_strides = _tv_static_extents(strides)
    shape = _convert_extents_to_ir(shape, builder, is_shape=True)
    strides = _convert_extents_to_ir(strides, builder)
    assert len(shape) == len(strides), "Expected `shape` and `strides` to have the same length"
    handle = builder.create_tensor_view(base.handle, shape, strides)
    return _tensor_view(handle, base.type.element_ty, len(shape), shape=static_shape, strides=static_strides)


def make_tensor_view(base, shape, strides, builder):
    """Create a base unencoded TensorView from a scalar pointer."""
    return _make_tensor_view(base, shape, strides, builder)


def make_partition_view(base, shape, strides, tile, padding_value, builder):
    view = _make_tensor_view(base, shape, strides, builder)
    tile = _tv_constants(tile, "tile", view.rank)
    padding_value = _tv_padding_value(padding_value, view.dtype)
    if not all(value > 0 for value in tile):
        raise ValueError("Expected positive values in `tile`")
    handle = builder.create_partition_view(view.handle, tile, padding_value)
    return _tensor_view(handle, view.dtype, view.rank, "partition", tile, padding_value=padding_value,
                        shape=view.shape, strides=view.strides)


def make_strided_view(base, shape, strides, tile, traversal_strides, padding_value, builder):
    view = _make_tensor_view(base, shape, strides, builder)
    tile = _tv_constants(tile, "tile", view.rank)
    traversal = _tv_constants(traversal_strides, "traversal_strides", view.rank)
    padding_value = _tv_padding_value(padding_value, view.dtype)
    if not all(value > 0 for value in tile + traversal):
        raise ValueError("Expected positive values in `tile` and `traversal_strides`")
    handle = builder.create_strided_view(view.handle, tile, traversal, padding_value)
    return _tensor_view(handle, view.dtype, view.rank, "strided", tile, traversal, padding_value=padding_value,
                        shape=view.shape, strides=view.strides)


def _gather_scatter_shape(shape, sparse_dims, bounds_check):
    shape = _unwrap_outer_constexpr(shape)
    shape = list(shape) if hasattr(shape, "__iter__") else [shape]
    resolved = []
    for dim, extent in enumerate(shape):
        if tl._unwrap_if_constexpr(extent) is not None:
            resolved.append(extent)
        elif dim not in sparse_dims:
            raise ValueError(f"Expected `shape[{dim}]` to be given: only sparse dimensions may omit it")
        elif bounds_check:
            raise ValueError(f"Expected `shape[{dim}]` to be given when `bounds_check` is enabled")
        else:
            resolved.append(_UNBOUNDED_EXTENT)
    return resolved


def make_gather_scatter_view(base, shape, strides, tile, sparse_dim, padding_value, bounds_check, builder):
    bounds_check = tl._unwrap_if_constexpr(bounds_check)
    if not isinstance(bounds_check, bool):
        raise ValueError("Expected `bounds_check` to be a constant boolean")
    sparse_dims = _tv_constants(sparse_dim, "sparse_dim")
    view = _make_tensor_view(base, _gather_scatter_shape(shape, sparse_dims, bounds_check), strides, builder)
    tile = _tv_constants(tile, "tile", view.rank)
    padding_value = _tv_padding_value(padding_value, view.dtype)
    if not all(value > 0 for value in tile):
        raise ValueError("Expected positive values in `tile`")
    if not sparse_dims or len(set(sparse_dims)) != len(sparse_dims):
        raise ValueError("Expected at least one unique dimension in `sparse_dim`")
    if not all(0 <= value < view.rank for value in sparse_dims):
        raise ValueError(f"Expected `sparse_dim` entries in [0, {view.rank})")
    handle = builder.create_gather_scatter_view(view.handle, tile, sparse_dims, padding_value, bounds_check)
    return _tensor_view(handle, view.dtype, view.rank, "gather_scatter", tile, (), sparse_dims, padding_value,
                        bounds_check, shape=view.shape, strides=view.strides)


def _convert_index_to_ir(elem, builder):
    elem = tl._unwrap_if_constexpr(elem)
    if isinstance(elem, int):
        return builder.get_int32(elem)
    if isinstance(elem, tl.tensor):
        return elem.handle
    raise TypeError(f"Unsupported index element type: {type(elem)}")


def _prepare_tv_indices(view, index, builder):
    tile = list(view.tile)
    rank = len(tile)
    assert rank > 0, "tensor_view has no encoding; use `make_partition_view` first"
    index = _unwrap_outer_constexpr(index)
    idx = list(index) if hasattr(index, "__iter__") else [index]
    assert len(idx) == rank, f"Expected {rank} entries in `index`, got {len(idx)}"
    sparse_dims = getattr(view.type, "sparse_dims", ())
    for dim, entry in enumerate(idx):
        entry = _unwrap_outer_constexpr(entry)
        if dim not in sparse_dims:
            if isinstance(entry, tl.tensor) and len(entry.shape) != 0:
                raise ValueError(
                    f"Dense index for dimension {dim} must be scalar, got "
                    f"tensor shape {entry.shape}")
            if isinstance(entry, tl.tensor) and not entry.dtype.is_int():
                raise ValueError(
                    f"Dense index for dimension {dim} must have integer element "
                    f"type, got {entry.dtype}")
            continue
        entry = tl._unwrap_if_constexpr(entry)
        if not isinstance(entry, tl.tensor):
            raise ValueError(f"Expected a tensor index for sparse dimension {dim}")
        if not entry.dtype.is_int():
            raise ValueError(
                f"Sparse index for dimension {dim} must have integer element "
                f"type, got {entry.dtype}")
        shape = entry.shape
        if not isinstance(shape, (tl.tuple, tuple, list)) or len(shape) != 1:
            raise ValueError(
                f"Sparse index for dimension {dim} must be a rank-1 tensor of "
                f"length {tile[dim]}, got shape {shape}")
        length = tl._unwrap_if_constexpr(shape[0])
        if not isinstance(length, int) or isinstance(length, bool) or length != tile[dim]:
            raise ValueError(
                f"Sparse index for dimension {dim} must have static shape "
                f"[{tile[dim]}], got {shape}")
    return [_convert_index_to_ir(i, builder) for i in idx], tile


def _space_to_ir_attr(space, builder):
    space = _unwrap_outer_constexpr(space)
    if space is None:
        get_null = getattr(builder, "dsa_get_null_attr", None)
        return get_null() if get_null is not None else None
    return space.to_ir(builder)


def _require_ub_space(space, arg_name):
    space = _unwrap_outer_constexpr(space)
    if space is None:
        return
    real = getattr(space, "real_address_space", None)
    name = getattr(real, "name", None) or getattr(space, "name", None)
    normalized = str(name).lower() if name else str(space).lower()
    if normalized != "ub":
        raise ValueError(f"{arg_name} must be UB or None, got {space}")


def tile_load(src, index, dst_space, builder):
    assert index is not None, "`index` is required"
    _require_ub_space(dst_space, "dst_space")
    index_handles, tile = _prepare_tv_indices(src, index, builder)
    result_ty = tl.block_type(src.dtype, tile)
    space_attr = _space_to_ir_attr(dst_space, builder)
    handle = builder.create_tile_load(src.handle, index_handles, result_ty.to_ir(builder), space_attr)
    return tl.tensor(handle, result_ty)


def _validate_tv_store_value(view, value):
    if not isinstance(value, tl.tensor):
        raise TypeError("tile.store value must be a tensor")
    value_shape = tuple(tl._unwrap_shape(value.shape))
    tile = tuple(view.tile)
    if value_shape != tile:
        raise ValueError(
            f"tile.store value shape {list(value_shape)} does not match view "
            f"tile shape {list(tile)}")
    if value.dtype != view.dtype:
        raise ValueError(
            f"tile.store value dtype {value.dtype} does not match view dtype "
            f"{view.dtype}")


def tile_store(src, dst, value, index, builder, src_space=None):
    assert value is not None, "`value` is required"
    assert index is not None, "`index` is required"
    _require_ub_space(src_space, "src_space")
    index_handles, _ = _prepare_tv_indices(src, index, builder)
    _validate_tv_store_value(src, value)
    space_attr = _space_to_ir_attr(src_space, builder)
    builder.create_tile_store(value.handle, src.handle, index_handles, space_attr)
