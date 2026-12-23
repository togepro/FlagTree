#!/usr/bin/env python3
"""IR-level tests for route-aware TLE DMA copies (no NPU required)."""
import os

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import pytest
import triton
import triton.language as tl
import triton.experimental.tle as tle
from triton.experimental.tle.language.dsa.ascend import (CopyParams, L2CachePolicy,
                                                         ReluMode, FixpipeDMAMode,
                                                         UBSplitMode, SubBlock,
                                                         AtomicKind)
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


def compile_to_hivm(kernel, signature):
    src = ASTSource(kernel, signature, {})
    ctx = ir.context()
    ir.load_dialects(ctx)
    tle_ir.load_dialects(ctx)
    tle_ir.load_tile_dialects(ctx)
    ascend_ir.load_dialects(ctx)
    mod = ast_to_ttir(kernel, src, ctx, Options(), {}, {})
    assert mod.verify(), "TTIR is not legal"
    pm = ir.pass_manager(ctx)
    ir_passes.common.add_inliner(pm)
    ascend_passes.ttir.add_commonir_to_hivm(pm)
    pm.run(mod, "commonir-to-hivm")
    assert mod.verify(), "IR is not legal after commonir-to-hivm"
    return str(mod)


@triton.jit
def k_ub_l1(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.L1)
    tle.dsa.copy(a, b)


@triton.jit
def k_l1_ub(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b)


@triton.jit
def k_l1_l0_transpose(X):
    a = tle.dsa.alloc((16, 64), tl.float16, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.L0A)
    tle.dsa.copy(a, b, params=CopyParams(transpose=True))


@triton.jit
def k_l1_l0b(X):
    a = tle.dsa.alloc((64, 16), tl.float16, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.L0B)
    tle.dsa.copy(a, b)


@triton.jit
def k_l1_bt_default(X):
    a = tle.dsa.alloc((64,), tl.float16, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.BT)
    tle.dsa.copy(a, b)


@triton.jit
def k_l1_bt_explicit(X):
    a = tle.dsa.alloc((64,), tl.float16, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.BT)
    tle.dsa.copy(a, b, params=CopyParams(bias_len=32))


@triton.jit
def k_l0c_ub_nd(X):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(relu=ReluMode.RELU, quant_scale=0.5))


@triton.jit
def k_l0c_ub_dn(X):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((32, 16), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams())


@triton.jit
def k_l0c_ub_dn_explicit(X):
    a = tle.dsa.alloc((1, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2DN))


@triton.jit
def k_l0c_ub_dual(X):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2ND,
                                         ub_split=UBSplitMode.ROW_SPLIT))


@triton.jit
def k_l0c_ub_subblock(X):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2ND,
                                         ub_split=UBSplitMode.SINGLE,
                                         ub_sub_block=SubBlock.SUB1))


@triton.jit
def k_l0c_l1(X):
    a = tle.dsa.alloc((1, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((1, 1, 16, 16), tl.float32, tle.dsa.ascend.L1)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2NZ,
                                         split_channels=True, pad_c0=False))


@triton.jit
def k_l0c_ub_runtime_scale(X, scale):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(quant_scale=scale))


@triton.jit
def k_legacy_ptr(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(X, a, [64])


@triton.jit
def k_legacy_shape_ignored(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.L1)
    tle.dsa.copy(a, b, [64])


@triton.jit
def k_bad_cache_route(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.L1)
    tle.dsa.copy(a, b, params=CopyParams(cache_policy=L2CachePolicy.EVICT_FIRST))


@triton.jit
def k_bad_transpose_route(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.L1)
    tle.dsa.copy(a, b, params=CopyParams(transpose=True))


@triton.jit
def k_bad_bias_len(X):
    a = tle.dsa.alloc((64,), tl.float16, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.BT)
    tle.dsa.copy(a, b, params=CopyParams(bias_len=1025))


@triton.jit
def k_bad_square(X):
    a = tle.dsa.alloc((1, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b)


@triton.jit
def k_bad_dual_subblock(X):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2ND,
                                         ub_split=UBSplitMode.ROW_SPLIT,
                                         ub_sub_block=SubBlock.SUB1))


@triton.jit
def k_bad_split_route(X):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2ND,
                                         split_channels=True))


@triton.jit
def k_bad_scale_pair(X):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.int32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.int8, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2ND,
                                         quant_scale=0.5))


def test_copy_params_namespace():
    from triton.experimental.tle.language import dsa
    for name in ("CopyParams", "L2CachePolicy", "ReluMode", "FixpipeDMAMode", "UBSplitMode", "SubBlock", "AtomicKind"):
        assert getattr(dsa.ascend, name) is globals()[name]
        assert name not in dsa.__all__
        assert not hasattr(dsa, name)


def test_copy_params_defaults_none():
    p = CopyParams()
    for name in ("cache_policy", "mx_scale", "transpose", "bias_len", "dma_mode",
                 "relu", "quant_scale", "split_channels", "pad_c0", "ub_split",
                 "ub_sub_block", "atomic"):
        assert getattr(p, name) is None


def test_ub_l1_copy():
    mlir = compile_to_hivm(k_ub_l1, {"X": "*fp32"})
    assert "hivm.hir.copy" in mlir
    assert "address_space<ub>" in mlir and "address_space<cbuf>" in mlir


def test_l1_ub_copy():
    mlir = compile_to_hivm(k_l1_ub, {"X": "*fp32"})
    assert "hivm.hir.l12ub" in mlir


def test_l1_l0_transpose():
    mlir = compile_to_hivm(k_l1_l0_transpose, {"X": "*fp32"})
    assert "hivm.hir.l12l0" in mlir
    assert "is_transposed = true" in mlir


def test_l1_l0b():
    mlir = compile_to_hivm(k_l1_l0b, {"X": "*fp32"})
    assert "hivm.hir.l12l0" in mlir
    assert "address_space<cb>" in mlir
    assert "is_transposed = true" not in mlir


def test_l1_bt_default_bias_len():
    mlir = compile_to_hivm(k_l1_bt_default, {"X": "*fp32"})
    assert "hivm.hir.l12bt" in mlir
    assert "arith.constant 64 : index" in mlir


def test_l1_bt_explicit_bias_len():
    mlir = compile_to_hivm(k_l1_bt_explicit, {"X": "*fp32"})
    assert "hivm.hir.l12bt" in mlir
    assert "arith.constant 32 : index" in mlir


def test_l0c_ub_derived_nd_and_quant_scale():
    mlir = compile_to_hivm(k_l0c_ub_nd, {"X": "*fp32"})
    assert "hivm.hir.fixpipe" in mlir
    assert "dma_mode = #hivm.dma_mode<nz2nd>" in mlir
    assert "QF322F16_PRE" in mlir
    assert "NORMAL_RELU" in mlir
    assert "quant_scale = %" in mlir


def test_l0c_ub_derived_dn():
    mlir = compile_to_hivm(k_l0c_ub_dn, {"X": "*fp32"})
    assert "dma_mode = #hivm.dma_mode<nz2dn>" in mlir


def test_l0c_ub_explicit_square_dma_mode():
    mlir = compile_to_hivm(k_l0c_ub_dn_explicit, {"X": "*fp32"})
    assert "dma_mode = #hivm.dma_mode<nz2dn>" in mlir


def test_l0c_ub_dual_split():
    mlir = compile_to_hivm(k_l0c_ub_dual, {"X": "*fp32"})
    assert "dual_dst_mode = <ROW_SPLIT>" in mlir
    assert "sub_block_idx" not in mlir


def test_l0c_ub_subblock():
    mlir = compile_to_hivm(k_l0c_ub_subblock, {"X": "*fp32"})
    assert "sub_block_idx = #hivm.fixpipe_sub_block<sub_block_1>" in mlir


def test_l0c_l1_split_and_pad_attrs():
    mlir = compile_to_hivm(k_l0c_l1, {"X": "*fp32"})
    assert "hivm.hir.fixpipe" in mlir
    assert "channel_split = true" in mlir
    assert "c0_pad_en = false" in mlir


def test_l0c_runtime_quant_scale_operand():
    mlir = compile_to_hivm(k_l0c_ub_runtime_scale, {"X": "*fp32", "scale": "fp32"})
    assert "quant_scale = %" in mlir
    assert "QF322F16_PRE" in mlir


def test_legacy_pointer_copy_unchanged():
    mlir = compile_to_hivm(k_legacy_ptr, {"X": "*fp32"})
    assert "memref.copy" in mlir


def test_buffer_shape_is_ignored():
    # DeprecationWarning is suppressed by Triton's code generator, so just pin
    # that the buffer route still lowers using the destination view extents.
    mlir = compile_to_hivm(k_legacy_shape_ignored, {"X": "*fp32"})
    assert "hivm.hir.copy" in mlir


@pytest.mark.parametrize("kernel, message", [
    (k_bad_cache_route, "cache_policy does not apply"),
    (k_bad_transpose_route, "transpose does not apply"),
    (k_bad_bias_len, "bias_len must be in"),
    (k_bad_square, "ambiguous"),
    (k_bad_dual_subblock, "ub_sub_block cannot be combined"),
    (k_bad_split_route, "split_channels does not apply"),
    (k_bad_scale_pair, "quant_scale is not supported"),
])
def test_route_validation_rejects_bad_params(kernel, message):
    with pytest.raises(Exception, match=message):
        compile_to_hivm(kernel, {"X": "*fp32"})


@triton.jit
def k_l0c_constexpr_dma_mode(X):
    mode: tl.constexpr = FixpipeDMAMode.NZ2DN
    a = tle.dsa.alloc((1, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=mode))


@triton.jit
def k_bad_encoded_view(src):
    view = tle.make_partition_view(src, shape=[64], strides=[1], tile=[16])
    ub = tle.dsa.alloc((16,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(view, ub)


@triton.jit
def k_bad_shape_gm_ub(src):
    view = tle.make_tensor_view(src, shape=[128], strides=[1])
    ub = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(view, ub)


@triton.jit
def k_bad_route_dtype(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((64,), tl.float16, tle.dsa.ascend.L1)
    tle.dsa.copy(a, b)


@triton.jit
def k_bad_l1_l0_rank(X):
    a = tle.dsa.alloc((64,), tl.float16, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((16,), tl.float16, tle.dsa.ascend.L0A)
    tle.dsa.copy(a, b)


@triton.jit
def k_bad_bt_dtype(X):
    a = tle.dsa.alloc((64,), tl.int32, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.BT)
    tle.dsa.copy(a, b, params=CopyParams(bias_len=32))


@triton.jit
def k_bad_mx_dtype(src):
    view = tle.make_tensor_view(src, shape=[32, 8], strides=[8, 1])
    l1 = tle.dsa.alloc((2, 2, 16, 2), tl.int8, tle.dsa.ascend.L1)
    tle.dsa.copy(view, l1, params=CopyParams(mx_scale=True))


@triton.jit
def k_bad_mx_shape(src):
    view = tle.make_tensor_view(src, shape=[32, 8], strides=[8, 1])
    l1 = tle.dsa.alloc((2, 2, 16, 4), tl.int8, tle.dsa.ascend.L1)
    tle.dsa.copy(view, l1, params=CopyParams(mx_scale=True))


@triton.jit
def k_bad_fixpipe_dtype(X):
    a = tle.dsa.alloc((1, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 16), tl.int32, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2ND))


@triton.jit
def k_bad_fixpipe_shape(X):
    a = tle.dsa.alloc((1, 1, 16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((8, 32), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b)


def test_l0c_constexpr_dma_mode():
    mlir = compile_to_hivm(k_l0c_constexpr_dma_mode, {"X": "*fp32"})
    assert "dma_mode = #hivm.dma_mode<nz2dn>" in mlir


@pytest.mark.parametrize("kernel, signature, message", [
    (k_bad_encoded_view, {"src": "*fp32"}, "base unencoded tensor_view"),
    (k_bad_shape_gm_ub, {"src": "*fp32"}, "requires matching source and destination shapes"),
    (k_bad_route_dtype, {"X": "*fp32"}, "requires matching source and destination dtypes"),
    (k_bad_l1_l0_rank, {"X": "*fp32"}, "rank-2 or rank-4"),
    (k_bad_bt_dtype, {"X": "*fp32"}, "L1->BT requires"),
    (k_bad_mx_dtype, {"src": "*fp32"}, "mx_scale requires int8 or uint8"),
    (k_bad_mx_shape, {"src": "*i8"}, "ending in 16x2"),
    (k_bad_fixpipe_dtype, {"X": "*fp32"}, "unsupported fixpipe source/destination dtype pair"),
    (k_bad_fixpipe_shape, {"X": "*fp32"}, "cannot derive fixpipe dma_mode"),
])
def test_copy_contract_rejects_bad_ir(kernel, signature, message):
    with pytest.raises(Exception, match=message):
        compile_to_hivm(kernel, signature)


@triton.jit
def k_to_buffer_default_space(x):
    offsets = tl.arange(0, 16)
    value = tl.load(x + offsets)
    buf = tle.dsa.to_buffer(value)
    back = tle.dsa.to_tensor(buf)
    tl.store(x + offsets, back)


def test_to_buffer_default_space_is_ub():
    mlir = compile_to_hivm(k_to_buffer_default_space, {"x": "*fp32"})
    assert "address_space<ub>" in mlir


@triton.jit
def k_bad_l0c_source_shape(X):
    a = tle.dsa.alloc((2, 1, 16, 8), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2ND))


@triton.jit
def k_bad_ub_ub_shape(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((128,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b)


@triton.jit
def k_bad_nd2nz_c0(src):
    view = tle.make_tensor_view(src, shape=[16, 32], strides=[32, 1])
    l1 = tle.dsa.alloc((2, 2, 16, 4), tl.float32, tle.dsa.ascend.L1)
    tle.dsa.copy(view, l1)


@pytest.mark.parametrize("kernel, signature, message", [
    (k_bad_l0c_source_shape, {"X": "*fp32"}, "L0C fixpipe source must have a static positive rank-2 shape"),
    (k_bad_ub_ub_shape, {"X": "*fp32"}, "requires matching source and destination shapes"),
    (k_bad_nd2nz_c0, {"src": "*fp32"}, "ending in 16x8"),
])
def test_copy_review_contracts(kernel, signature, message):
    with pytest.raises(Exception, match=message):
        compile_to_hivm(kernel, signature)


def test_gm_buffer_endpoint_rejected():
    from types import SimpleNamespace
    from triton.experimental.tle.language.dsa.ascend.types import buffer, buffer_type
    from triton.experimental.tle.language.dsa.ascend.dma import normalize_copy_params

    class GMSpace:
        real_address_space = SimpleNamespace(name="GM")

    buf = buffer(None, buffer_type(tl.float32, [64], space=GMSpace()))
    with pytest.raises(ValueError, match="GM copy endpoint must be a base !tv.tensor_view"):
        normalize_copy_params(buf, buf, None)


@triton.jit
def k_legacy_ub_to_ptr(X):
    a = tle.dsa.alloc((64,), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(a, X, [64])


def test_legacy_ub_buffer_to_scalar_ptr_copy():
    mlir = compile_to_hivm(k_legacy_ub_to_ptr, {"X": "*fp32"})
    assert "memref.copy" in mlir


@triton.jit
def k_bad_mixed_view_pointer(src):
    view = tle.make_tensor_view(src, shape=[64], strides=[1])
    tle.dsa.copy(view, src, [64])


@triton.jit
def k_bad_l1_l0_multiple(X):
    a = tle.dsa.alloc((16, 8), tl.float16, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((16, 8), tl.float16, tle.dsa.ascend.L0A)
    tle.dsa.copy(a, b)


@triton.jit
def k_bad_l1_l0_inner(X):
    a = tle.dsa.alloc((4, 4, 16, 4), tl.float16, tle.dsa.ascend.L1)
    b = tle.dsa.alloc((4, 4, 16, 4), tl.float16, tle.dsa.ascend.L0A)
    tle.dsa.copy(a, b)


@triton.jit
def k_bad_i32_u8_noquant(X):
    a = tle.dsa.alloc((2, 1, 16, 16), tl.int32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((16, 32), tl.uint8, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2ND))


@triton.jit
def k_bad_nz2nz_block_stride(X):
    a = tle.dsa.alloc((16, 16), tl.float32, tle.dsa.ascend.L0C)
    b = tle.dsa.alloc((1, 300, 16, 16), tl.float16, tle.dsa.ascend.UB)
    tle.dsa.copy(a, b, params=CopyParams(dma_mode=FixpipeDMAMode.NZ2NZ))


@triton.jit
def k_bad_gm_ub_column_major(src):
    view = tle.make_tensor_view(src, shape=[16, 32], strides=[1, 16])
    ub = tle.dsa.alloc((16, 32), tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(view, ub)


@triton.jit
def k_bad_gm_l1_column_major(src):
    view = tle.make_tensor_view(src, shape=[16, 32], strides=[1, 16])
    l1 = tle.dsa.alloc((16, 32), tl.float16, tle.dsa.ascend.L1)
    tle.dsa.copy(view, l1)


@pytest.mark.parametrize("kernel, signature, message", [
    (k_bad_mixed_view_pointer, {"src": "*fp32"}, "cannot mix a tensor_view endpoint"),
    (k_bad_l1_l0_multiple, {"X": "*fp32"}, "multiples of 16"),
    (k_bad_l1_l0_inner, {"X": "*fp32"}, "inner dimensions"),
    (k_bad_i32_u8_noquant, {"X": "*fp32"}, "unsupported fixpipe source/destination dtype pair"),
    (k_bad_nz2nz_block_stride, {"X": "*fp32"}, "block stride exceeds 65535"),
    (k_bad_gm_ub_column_major, {"src": "*fp32"}, "contiguous last dimension"),
    (k_bad_gm_l1_column_major, {"src": "*fp16"}, "contiguous last dimension"),
])
def test_copy_third_round_contracts(kernel, signature, message):
    with pytest.raises(Exception, match=message):
        compile_to_hivm(kernel, signature)
