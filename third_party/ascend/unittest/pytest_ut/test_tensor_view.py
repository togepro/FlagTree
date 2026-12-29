#!/usr/bin/env python3
"""IR-level tests for TLE TensorView frontend and CommonIRToHIVM lowering."""
import os

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import pytest
import triton
import triton.language as tl
import triton.experimental.tle as tle
from triton.experimental.tle.language.dsa.ascend import CopyParams
from triton.compiler.compiler import ASTSource
from triton.compiler.code_generator import ast_to_ttir
from triton._C.libtriton import ir
from triton._C.libtriton import passes as ir_passes
from triton._C.libtriton import tle as tle_ir
from triton._C.libtriton.ascend import ir as ascend_ir
from triton._C.libtriton.ascend import passes as ascend_passes

try:
    import pytest as _pytest

    @_pytest.fixture(scope="module", autouse=True)
    def assign_npu():
        yield
except ImportError:
    pass


class Options:
    num_warps = 4
    num_stages = 3
    num_ctas = 1
    cluster_dims = (1, 1, 1)
    enable_fp_fusion = True
    debug = False
    sanitize_overflow = True
    compile_on_910_95 = True
    compile_mode = "simd"
    enable_reduce_sum_strength = False
    enable_graph_optimize = False
    supported_fp8_dtypes = ("fp8e5", "fp8e5b16", "fp8e4nv", "fp8e4b8", "fp8e4b15")


def compile_to_ttir(kernel, signature):
    src = ASTSource(kernel, signature, {})
    ctx = ir.context()
    ir.load_dialects(ctx)
    tle_ir.load_dialects(ctx)
    tle_ir.load_tile_dialects(ctx)
    ascend_ir.load_dialects(ctx)
    mod = ast_to_ttir(kernel, src, ctx, Options(), {}, {})
    assert mod.verify(), "TTIR is not legal"
    return mod


def lower_to_hivm(kernel, signature):
    mod = compile_to_ttir(kernel, signature)
    pm = ir.pass_manager(mod.context)
    ir_passes.common.add_inliner(pm)
    ascend_passes.ttir.add_commonir_tv_ptr_legalize(pm)
    ascend_passes.ttir.add_commonir_to_hivm(pm)
    pm.run(mod, "tensor-view")
    assert mod.verify(), "IR is not legal after commonir-to-hivm"
    return str(mod)


def test_tensor_view_api_surface():
    for name in ("tensor_view", "tensor_view_type", "make_tensor_view", "make_partition_view", "make_strided_view",
                 "make_gather_scatter_view", "tile_load", "tile_store"):
        assert hasattr(tle, name), f"tle.{name} missing"
    from triton.experimental.tle.language import tile
    from triton.language import core as tl_core
    assert issubclass(tile.tensor_view, tl_core.base_value)
    assert issubclass(tile.tensor_view_type, tl_core.base_type)


@triton.jit
def k_partition(src, dst, rows, cols):
    src_v = tle.make_partition_view(src, shape=[rows, cols], strides=[cols, 1], tile=[16, 16])
    dst_v = tle.make_partition_view(dst, shape=[rows, cols], strides=[cols, 1], tile=[16, 16])
    val = tle.tile_load(src_v, index=(0, 0))
    tle.tile_store(dst_v, value=val, index=(0, 0))


def test_partition_view_ttir():
    mlir = str(compile_to_ttir(k_partition, {"src": "*fp32", "dst": "*fp32", "rows": "i32", "cols": "i32"}))
    assert "tv.make_tensor_view" in mlir
    assert "tv.make_partition_view" in mlir
    assert "#tv.partition_view<tile = [16, 16], dim_map = [0, 1], padding_value = zero>" in mlir
    assert "tile.load" in mlir and "tile.store" in mlir


def test_partition_view_lowering():
    mlir = lower_to_hivm(k_partition, {"src": "*fp32", "dst": "*fp32", "rows": "i32", "cols": "i32"})
    assert "tile.load" not in mlir and "tile.store" not in mlir and "tv.make" not in mlir
    assert "hivm.hir.load" in mlir
    assert "hivm.hir.store" in mlir
    assert "hivm.hir.vbrc" in mlir
    assert "#hivm.address_space<gm>" in mlir and "#hivm.address_space<ub>" in mlir


@triton.jit
def k_strided(src, dst, rows, cols):
    src_v = tle.make_strided_view(src, shape=[rows, cols], strides=[cols, 1], tile=[16, 16],
                                  traversal_strides=[2, 3], padding_value="nan")
    dst_v = tle.make_partition_view(dst, shape=[rows, cols], strides=[cols, 1], tile=[16, 16])
    val = tle.tile_load(src_v, index=(1, 2))
    tle.tile_store(dst_v, value=val, index=(1, 2))


def test_strided_view_ttir_and_lowering():
    sig = {"src": "*fp32", "dst": "*fp32", "rows": "i32", "cols": "i32"}
    ttir = str(compile_to_ttir(k_strided, sig))
    assert "tv.make_strided_view" in ttir
    assert "#tv.strided_view<tile = [16, 16], dim_map = [0, 1], traversal_strides = [2, 3], padding_value = nan>" in ttir
    mlir = lower_to_hivm(k_strided, sig)
    assert "tile.load" not in mlir and "tile.store" not in mlir
    assert "hivm.hir.load" in mlir and "hivm.hir.store" in mlir


@triton.jit
def k_gather(src, idx_ptr, dst, n):
    idx = tl.load(idx_ptr + tl.arange(0, 16))
    src_v = tle.make_gather_scatter_view(src, shape=[n], strides=[1], tile=[16], sparse_dim=[0],
                                         padding_value="-inf", bounds_check=True)
    dst_v = tle.make_partition_view(dst, shape=[n], strides=[1], tile=[16])
    val = tle.tile_load(src_v, index=(idx,))
    tle.tile_store(dst_v, value=val, index=(0,))


def test_gather_view_bounds_check():
    sig = {"src": "*fp32", "idx_ptr": "*i32", "dst": "*fp32", "n": "i32"}
    ttir = str(compile_to_ttir(k_gather, sig))
    assert "tv.make_gather_scatter_view" in ttir
    assert "#tv.gather_scatter_view<tile = [16], sparse_dim = [0], padding_value = -inf, bounds_check = true>" in ttir
    assert "tile.load" in ttir
    mlir = lower_to_hivm(k_gather, sig)
    assert "tile.load" not in mlir and "tile.store" not in mlir and "tv.make" not in mlir


@triton.jit
def k_scatter(src, idx_ptr, dst, n):
    idx = tl.load(idx_ptr + tl.arange(0, 16))
    src_v = tle.make_partition_view(src, shape=[n], strides=[1], tile=[16])
    dst_v = tle.make_gather_scatter_view(dst, shape=[n], strides=[1], tile=[16], sparse_dim=[0],
                                         padding_value="nan", bounds_check=True)
    val = tle.tile_load(src_v, index=(0,))
    tle.tile_store(dst_v, value=val, index=(idx,))


def test_scatter_view_bounds_check():
    sig = {"src": "*fp32", "idx_ptr": "*i32", "dst": "*fp32", "n": "i32"}
    ttir = str(compile_to_ttir(k_scatter, sig))
    assert "padding_value = nan, bounds_check = true" in ttir
    mlir = lower_to_hivm(k_scatter, sig)
    assert "tile.load" not in mlir and "tile.store" not in mlir


@triton.jit
def k_unbounded(src, idx_ptr, dst):
    idx = tl.load(idx_ptr + tl.arange(0, 16))
    src_v = tle.make_gather_scatter_view(src, shape=[None], strides=[1], tile=[16], sparse_dim=[0])
    val = tle.tile_load(src_v, index=(idx,))
    tle.tile_store(tle.make_partition_view(dst, shape=[16], strides=[1], tile=[16]), value=val, index=(0,))


def test_unbounded_sparse_shape():
    sig = {"src": "*fp32", "idx_ptr": "*i32", "dst": "*fp32"}
    ttir = str(compile_to_ttir(k_unbounded, sig))
    assert "9223372036854775807" in ttir
    assert "bounds_check" not in ttir
    mlir = lower_to_hivm(k_unbounded, sig)
    assert "tile.load" not in mlir and "tile.store" not in mlir


@triton.jit
def k_padding_tail(src, dst, rows):
    src_v = tle.make_partition_view(src, shape=[rows], strides=[1], tile=[16], padding_value="-inf")
    dst_v = tle.make_partition_view(dst, shape=[rows], strides=[1], tile=[16])
    val = tle.tile_load(src_v, index=(0,))
    tle.tile_store(dst_v, value=val, index=(0,))


def test_dense_padding_tail_lowering():
    sig = {"src": "*fp32", "dst": "*fp32", "rows": "i32"}
    ttir = str(compile_to_ttir(k_padding_tail, sig))
    assert "padding_value = -inf" in ttir
    mlir = lower_to_hivm(k_padding_tail, sig)
    assert "hivm.hir.vbrc" in mlir and "hivm.hir.load" in mlir and "hivm.hir.store" in mlir
    assert "tile.load" not in mlir and "tile.store" not in mlir


@triton.jit
def k_gm_ub(src, dst):
    view = tle.make_tensor_view(src, shape=[64], strides=[1])
    ub = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(view, ub)


@triton.jit
def k_ub_gm(src, dst):
    ub = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    view = tle.make_tensor_view(dst, shape=[64], strides=[1])
    tle.dsa.copy(ub, view)


@triton.jit
def k_l0c_gm(a, dst):
    l0c = tle.dsa.alloc((2, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    view = tle.make_tensor_view(dst, shape=[16, 32], strides=[32, 1])
    tle.dsa.copy(l0c, view)


def test_gm_tensor_view_dma_endpoints():
    gm_ub = lower_to_hivm(k_gm_ub, {"src": "*fp32", "dst": "*fp32"})
    assert "hivm.hir.load" in gm_ub
    assert "tv.make_tensor_view" not in gm_ub
    assert "memref.reinterpret_cast" in gm_ub
    ub_gm = lower_to_hivm(k_ub_gm, {"src": "*fp32", "dst": "*fp32"})
    assert "hivm.hir.store" in ub_gm
    assert "tv.make_tensor_view" not in ub_gm
    l0c_gm = lower_to_hivm(k_l0c_gm, {"a": "*fp32", "dst": "*fp32"})
    assert "hivm.hir.fixpipe" in l0c_gm
    assert "tv.make_tensor_view" not in l0c_gm
    assert "dma_mode = #hivm.dma_mode<nz2nd>" in l0c_gm


@triton.jit
def k_bad_padding(src):
    tle.make_partition_view(src, shape=[64], strides=[1], tile=[16], padding_value="dynamic")


@triton.jit
def k_bad_tile(src):
    tle.make_partition_view(src, shape=[64], strides=[1], tile=[0])


@triton.jit
def k_bad_bounds_shape(src):
    tle.make_gather_scatter_view(src, shape=[None], strides=[1], tile=[16], sparse_dim=[0], bounds_check=True)


@triton.jit
def k_bad_sparse_dim(src):
    tle.make_gather_scatter_view(src, shape=[64, 64], strides=[64, 1], tile=[16, 16], sparse_dim=[0, 0])


@triton.jit
def k_bad_sparse_range(src):
    tle.make_gather_scatter_view(src, shape=[64, 64], strides=[64, 1], tile=[16, 16], sparse_dim=[2])


@triton.jit
def k_bad_strides_rank(src):
    tle.make_partition_view(src, shape=[64, 64], strides=[64], tile=[16, 16])


@triton.jit
def k_bad_negative_shape(src):
    tle.make_tensor_view(src, shape=[-4], strides=[1])


@triton.jit
def k_bad_zero_shape(src):
    tle.make_tensor_view(src, shape=[0], strides=[1])


@pytest.mark.parametrize("kernel, message", [
    (k_bad_padding, "padding_value"),
    (k_bad_tile, "positive values in `tile`"),
    (k_bad_bounds_shape, "bounds_check"),
    (k_bad_sparse_dim, "unique dimension"),
    (k_bad_sparse_range, "sparse_dim"),
    (k_bad_strides_rank, "same length"),
    (k_bad_negative_shape, "shape` dimensions must be positive"),
    (k_bad_zero_shape, "shape` dimensions must be positive"),
])
def test_tensor_view_validation(kernel, message):
    with pytest.raises(Exception, match=message):
        compile_to_ttir(kernel, {"src": "*fp32"})


@triton.jit
def k_scalar_extents_and_index(src, dst):
    src_v = tle.make_partition_view(src, shape=64, strides=1, tile=16)
    dst_v = tle.make_partition_view(dst, shape=64, strides=1, tile=16)
    val = tle.tile_load(src_v, index=0)
    tle.tile_store(dst_v, value=val, index=0)


@triton.jit
def k_scalar_base_view(src):
    view = tle.make_tensor_view(src, shape=64, strides=1)
    ub = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(view, ub)


def test_scalar_constexpr_extents_strides_and_index():
    sig = {"src": "*fp32", "dst": "*fp32"}
    mlir = lower_to_hivm(k_scalar_extents_and_index, sig)
    assert "hivm.hir.load" in mlir and "hivm.hir.store" in mlir
    base = lower_to_hivm(k_scalar_base_view, {"src": "*fp32"})
    assert "hivm.hir.load" in base
    assert "tv.make_tensor_view" not in base


@triton.jit
def k_negative_dense_index(src, dst):
    src_v = tle.make_partition_view(src, shape=[64], strides=[1], tile=[16])
    dst_v = tle.make_partition_view(dst, shape=[64], strides=[1], tile=[16])
    val = tle.tile_load(src_v, index=(-1,))
    tle.tile_store(dst_v, value=val, index=(0,))


def test_negative_dense_index_is_bounds_guarded():
    mlir = lower_to_hivm(k_negative_dense_index, {"src": "*fp32", "dst": "*fp32"})
    assert "scf.if %false" in mlir
    assert "hivm.hir.load" in mlir


@triton.jit
def k_zero_dense_store(src, dst):
    src_v = tle.make_partition_view(src, shape=[8], strides=[1], tile=[16])
    dst_v = tle.make_partition_view(dst, shape=[8], strides=[1], tile=[16])
    val = tle.tile_load(src_v, index=(0,))
    tle.tile_store(dst_v, value=val, index=(1,))


def test_zero_length_dense_store_is_guarded():
    mlir = lower_to_hivm(k_zero_dense_store, {"src": "*fp32", "dst": "*fp32"})
    assert "hivm.hir.store" in mlir
    assert "scf.if" in mlir


@triton.jit
def k_zero_payload_gather(src, idx_ptr, dst):
    idx = tl.load(idx_ptr + tl.arange(0, 4))
    src_v = tle.make_gather_scatter_view(src, shape=[16, 8], strides=[8, 1], tile=[4, 8],
                                         sparse_dim=[0], bounds_check=True)
    dst_v = tle.make_partition_view(dst, shape=[4, 8], strides=[8, 1], tile=[4, 8])
    val = tle.tile_load(src_v, index=(idx, 1))
    tle.tile_store(dst_v, value=val, index=(0, 0))


@triton.jit
def k_zero_payload_scatter(src, idx_ptr, dst):
    idx = tl.load(idx_ptr + tl.arange(0, 4))
    src_v = tle.make_partition_view(src, shape=[4, 8], strides=[8, 1], tile=[4, 8])
    dst_v = tle.make_gather_scatter_view(dst, shape=[16, 8], strides=[8, 1], tile=[4, 8],
                                         sparse_dim=[0], bounds_check=True)
    val = tle.tile_load(src_v, index=(0, 0))
    tle.tile_store(dst_v, value=val, index=(idx, 1))


def test_zero_length_payload_dma_is_guarded():
    sig = {"src": "*fp32", "idx_ptr": "*i32", "dst": "*fp32"}
    gather = lower_to_hivm(k_zero_payload_gather, sig)
    assert "hivm.hir.load" in gather
    scatter = lower_to_hivm(k_zero_payload_scatter, sig)
    assert "hivm.hir.store" in scatter


@triton.jit
def k_bad_sparse_length(src, idx_ptr):
    idx = tl.load(idx_ptr + tl.arange(0, 8))
    view = tle.make_gather_scatter_view(src, shape=[16], strides=[1], tile=[4], sparse_dim=[0])
    tle.tile_load(view, index=(idx,))


def test_bad_sparse_index_length_rejected():
    with pytest.raises(Exception, match=r"static shape \[4\]"):
        compile_to_ttir(k_bad_sparse_length, {"src": "*fp32", "idx_ptr": "*i32"})


def test_tensor_view_mangle_includes_static_geometry():
    from triton.experimental.tle.language.tile import tensor_view_type
    a = tensor_view_type(tl.float32, 2, shape=(16, 32), strides=(32, 1))
    b = tensor_view_type(tl.float32, 2, shape=(32, 16), strides=(16, 1))
    c = tensor_view_type(tl.float32, 2, shape=(16, 32), strides=(32, 2))
    d = tensor_view_type(tl.float32, 2, shape=(16, 32), strides=(32, 1))
    assert a.mangle() == d.mangle()
    assert a.mangle() != b.mangle()
    assert a.mangle() != c.mangle()


@triton.jit
def k_bad_tile_load_space(src):
    view = tle.make_partition_view(src, shape=[64], strides=[1], tile=[16])
    val = tle.tile_load(view, index=(0,), dst_space=tle.dsa.ascend.L1)
    tle.tile_store(tle.make_partition_view(src, shape=[64], strides=[1], tile=[16]), value=val, index=(0,))


@triton.jit
def k_bad_tile_store_space(src, dst):
    src_v = tle.make_partition_view(src, shape=[64], strides=[1], tile=[16])
    dst_v = tle.make_partition_view(dst, shape=[64], strides=[1], tile=[16])
    val = tle.tile_load(src_v, index=(0,))
    tle.tile_store(dst_v, value=val, index=(0,), src_space=tle.dsa.ascend.L1)


@triton.jit
def k_bad_dense_tensor_index(src, idx_ptr):
    idx = tl.load(idx_ptr + tl.arange(0, 16))
    view = tle.make_partition_view(src, shape=[64], strides=[1], tile=[16])
    tle.tile_load(view, index=(idx,))


@pytest.mark.parametrize("kernel, signature, message", [
    (k_bad_tile_load_space, {"src": "*fp32"}, "dst_space must be UB or None"),
    (k_bad_tile_store_space, {"src": "*fp32", "dst": "*fp32"}, "src_space must be UB or None"),
    (k_bad_dense_tensor_index, {"src": "*fp32", "idx_ptr": "*i32"}, "Dense index for dimension 0 must be scalar"),
])
def test_tile_load_store_contracts(kernel, signature, message):
    with pytest.raises(Exception, match=message):
        compile_to_ttir(kernel, signature)


@triton.jit
def k_bad_tile_store_value_shape(dst):
    dv = tle.make_partition_view(dst, shape=[64], strides=[1], tile=[16])
    val = tl.zeros((32,), tl.float32)
    tle.tile_store(dv, value=val, index=(0,))


@triton.jit
def k_bad_tile_store_value_dtype(dst):
    dv = tle.make_partition_view(dst, shape=[64], strides=[1], tile=[16])
    val = tl.zeros((16,), tl.float16)
    tle.tile_store(dv, value=val, index=(0,))


@triton.jit
def k_bad_sparse_index_dtype(src, idx_ptr):
    idx = tl.load(idx_ptr + tl.arange(0, 16))
    view = tle.make_gather_scatter_view(src, shape=[64], strides=[1], tile=[16], sparse_dim=[0])
    val = tle.tile_load(view, index=(idx,))
    tle.tile_store(tle.make_partition_view(src, shape=[64], strides=[1], tile=[16]), value=val, index=(0,))


@pytest.mark.parametrize("kernel, signature, message", [
    (k_bad_tile_store_value_shape, {"dst": "*fp32"}, "value shape"),
    (k_bad_tile_store_value_dtype, {"dst": "*fp32"}, "value dtype"),
    (k_bad_sparse_index_dtype, {"src": "*fp32", "idx_ptr": "*fp32"}, "must have integer element type"),
])
def test_tile_view_payload_index_validation(kernel, signature, message):
    with pytest.raises(Exception, match=message):
        compile_to_ttir(kernel, signature)


@triton.jit
def k_negative_strided_store(src, dst):
    src_v = tle.make_partition_view(src, shape=[64], strides=[1], tile=[16])
    dst_v = tle.make_strided_view(dst, shape=[64], strides=[1], tile=[16],
                                  traversal_strides=[8])
    val = tle.tile_load(src_v, index=(0,))
    tle.tile_store(dst_v, value=val, index=(-1,))


def test_negative_strided_store_keeps_intersection():
    mlir = lower_to_hivm(k_negative_strided_store, {"src": "*fp32", "dst": "*fp32"})
    assert "hivm.hir.store" in mlir
    assert "scf.if %false" not in mlir


@triton.jit
def k_dynamic_shape_copy(src):
    vals = tl.load(src + tl.arange(0, 64))
    b1 = tle.dsa.to_buffer(vals)
    b2 = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(b1, b2)


def test_copy_default_space_buffer():
    mlir = lower_to_hivm(k_dynamic_shape_copy, {"src": "*fp32"})
    assert "hivm.hir.copy" in mlir


def test_dynamic_shape_preserves_static_dimensions():
    from triton.experimental.tle.language.tile import tensor_view as tv
    from triton.experimental.tle.language.dsa.ascend.types import buffer, buffer_type
    from triton.experimental.tle.language.dsa.ascend.dma import normalize_copy_params

    view = tv(None, tl.float32, 2, shape=(None, 32), strides=(32, 1))
    ub = buffer(None, buffer_type(tl.float32, [64, 16], space=None))
    with pytest.raises(ValueError, match="requires matching source and destination shapes"):
        normalize_copy_params(view, ub, None)


@triton.jit
def k_dynamic_gm_l1_nd2nz(src, rows):
    view = tle.make_tensor_view(src, shape=[rows, 32], strides=[32, 1])
    l1 = tle.dsa.alloc((16, 32), tl.float16, tle.dsa.ascend.L1)
    tle.dsa.copy(view, l1)


@triton.jit
def k_dynamic_gm_l1_mx(src, rows):
    view = tle.make_tensor_view(src, shape=[rows, 8], strides=[8, 1])
    l1 = tle.dsa.alloc((2, 2, 16, 2), tl.int8, tle.dsa.ascend.L1)
    tle.dsa.copy(view, l1, params=CopyParams(mx_scale=True))


def test_dynamic_gm_l1_shapes():
    mlir = lower_to_hivm(k_dynamic_gm_l1_nd2nz, {"src": "*fp16", "rows": "i32"})
    assert "hivm.hir.nd2nz" in mlir
    ttir = str(compile_to_ttir(k_dynamic_gm_l1_mx, {"src": "*i8", "rows": "i32"}))
    assert "tile.copy" in ttir and "mx_scale" in ttir
