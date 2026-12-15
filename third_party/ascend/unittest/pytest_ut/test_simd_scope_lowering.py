#!/usr/bin/env python3
"""IR-level tests for lowering an explicit SIMD scope (no device required).

`tle.scope.simd()` becomes a `scope.scope` marked (tcore_type=VECTOR,
vf_mode=SIMD); `CommonIRToHIVM` rewrites the tensor chain inside it to vector
ops, which the shared AVE pipeline then turns into `ave.hir.*`. These tests pin
that rewrite, which is the half of M1 that can run without an Ascend 950.
"""
import os

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import pytest
import triton
import triton.language as tl
import triton.experimental.tle as tle
from triton.compiler.compiler import ASTSource
from triton.compiler.code_generator import ast_to_ttir
from triton._C.libtriton import ir
from triton._C.libtriton import passes as ir_passes
from triton._C.libtriton import tle as tle_ir
from triton._C.libtriton.ascend import ir as ascend_ir
from triton._C.libtriton.ascend import passes as ascend_passes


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
    # Queried when a kernel uses a float8 type (tl.float8e5 et al).
    supported_fp8_dtypes = ("fp8e5", "fp8e5b16", "fp8e4nv", "fp8e4b8", "fp8e4b15")


def compile_and_lower(kernel, signature):
    """TTIR -> CommonIRToHIVM, the pass that owns the SIMD rewrite."""
    src = ASTSource(kernel, signature, {})
    context = ir.context()
    ir.load_dialects(context)
    tle_ir.load_dialects(context)
    tle_ir.load_tile_dialects(context)
    ascend_ir.load_dialects(context)
    module = ast_to_ttir(kernel, src, context, Options(), {}, {})
    assert module.verify(), "TTIR is not legal"

    pm = ir.pass_manager(context)
    ir_passes.common.add_inliner(pm)
    ascend_passes.ttir.add_commonir_to_hivm(pm)
    pm.run(module, "commonir-to-hivm")
    assert module.verify(), "IR is not legal after the SIMD lowering"
    return str(module)


# ============== Kernels ==============


@triton.jit
def kernel_add_mul(X, Y, O):
    """The design note's add_mul_bf16, as far as it can go without a device."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    y = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.bfloat16, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(x)
        b = tle.vload(y)
        c = a + b
        d = c * a
        tle.vstore(o, d.to(tl.bfloat16))


@triton.jit
def kernel_store_then_load(X, O):
    """A store followed by a load of the same buffer needs a VST->VLD barrier."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(x, v)
        w = tle.vload(x)
        tle.vstore(x, w * 2.0)


@triton.jit
def kernel_scalar_literal(X, O):
    """`v * 2.0` makes a tensor constant the inliner hoists out of the scope."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        tle.vstore(x, tle.vload(x) * 2.0)


@triton.jit
def kernel_math(X):
    """The math ops ArithToHIVMAVE has a register lowering for."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        tle.vstore(x, tl.sqrt(tle.vload(x)))


@triton.jit
def kernel_loop_accumulate(X, N):
    """A loop-carried register: the accumulator stays in the register file."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        for _ in range(N):
            acc = acc + tle.vload(x)
        tle.vstore(x, acc)


@triton.jit
def kernel_strided_store(X):
    """A rank-2 tile whose rows are not contiguous: the vsstb case.

    The destination is a [8, 32] slice of an [16, 64] buffer, so its row pitch is
    the parent's 64 elements while only 32 are written per row. That is exactly
    what `isTransferWriteSuitForStoreWithStride` keys on: first dim <= 8, last
    dim one 32-byte block, leading stride not contiguous.

    Note the subview's `strides` are memref-subview multipliers, not element
    strides: the pitch comes from the parent buffer, so the slice is taken with
    stride 1.
    """
    src = tle.dsa.alloc((8, 32), tl.float8e5, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((16, 64), tl.float8e5, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(src)
        out = tle.dsa.subview(dst, (0, 8), (8, 32), (1, 1))
        tle.vstore(out, v)


@triton.jit
def kernel_rank2_elementwise(X):
    """Rank-2 tiles keep their shape at the boundary and flatten for arithmetic."""
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(x, v + v)


@triton.jit
def kernel_masked_store(X, N):
    """A tail is stored by masking the store, not the load."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(x, v, mask=tl.arange(0, 64) < N)


@triton.jit
def kernel_reduce_max(X):
    """A whole-tile reduction to a scalar, stored back into one lane."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.max(v, axis=0))


@triton.jit
def kernel_reduce_sum(X):
    """Sums map to a different combining kind."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.sum(v, axis=0))


@triton.jit
def kernel_interleave(X):
    """tl.interleave is join + reshape: the flat register interleaves directly.

    The two 32-lane tiles are half a register each, so their allocations are
    padded to one register: a contiguous load still reads a whole register.
    """
    a_buf = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    b_buf = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(tle.dsa.subview(a_buf, (0, ), (32, ), (1, )))
        b = tle.vload(tle.dsa.subview(b_buf, (0, ), (32, ), (1, )))
        tle.vstore(o, tl.interleave(a, b))


@triton.jit
def kernel_subreg_tile_too_small(X):
    """A half-register tile must have a whole register readable behind it."""
    buf = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        tle.vstore(buf, tle.vload(buf) * 2.0)


@triton.jit
def kernel_split(X):
    """tl.split is the matching deinterleave."""
    i = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(i)
        even, odd = tl.split(v.reshape(32, 2))
        tle.vstore(o, even)


@triton.jit
def kernel_gather(X, N):
    """An indexed read gathers: lane i takes the element at index[i]."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        index = tl.arange(0, 64) % 8
        v = tle.vload(x, index)
        tle.vstore(o, v)


@triton.jit
def kernel_dist_hint(X):
    """A dist hint forces the distribution, so the AVE ops are built directly."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x, dist="NORM")
        tle.vstore(o, v, dist="NORM_B32")


@triton.jit
def kernel_scatter(X):
    """An indexed store scatters value lane i to element index[i]."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        idx = tl.arange(0, 64)
        tle.vstore(o, v, idx)


@triton.jit
def kernel_unsupported(X, O):
    """An op outside the register whitelist must be rejected, not miscompiled."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        tle.vstore(x, tl.sin(tle.vload(x)))


# ============== Tests ==============


def test_lowering_rewrites_the_register_chain():
    """The region ends up as vector ops: the hardware minimum for add+mul+cast."""
    mlir = compile_and_lower(kernel_add_mul, {"X": "*fp32", "Y": "*fp32", "O": "*bf16"})
    # The boundary ops became transfer ops, the arithmetic stayed elementwise.
    assert mlir.count("vector.transfer_read") == 2
    assert mlir.count("vector.transfer_write") == 1
    assert "arith.addf" in mlir
    assert "arith.mulf" in mlir
    assert "arith.truncf" in mlir
    # Register types, not tensor types.
    assert "vector<64xf32>" in mlir
    assert "vector<64xbf16>" in mlir
    assert "tensor<64xf32>" not in mlir
    # Nothing of the frontend's boundary survives.
    assert "tile.vload" not in mlir
    assert "tile.vstore" not in mlir
    # The scope is outlined as a SIMD vector function.
    for attr in ("outline", "hivm.vector_function", "hivm.vf_mode", "SIMD"):
        assert attr in mlir


def test_lowering_inserts_store_load_barrier():
    """A store then a load of one buffer is ordered explicitly."""
    mlir = compile_and_lower(kernel_store_then_load, {"X": "*fp32", "O": "*fp32"})
    assert "ave.hir.membar" in mlir
    # VST_VLD is membar kind 1 in the AVE encoding.
    assert "arith.constant 1 : i32" in mlir
    # The barrier must sit between the write and the read it orders.
    body = mlir[mlir.index("vector.transfer_write"):]
    assert body.index("ave.hir.membar") < body.index("vector.transfer_read")


def test_lowering_materializes_hoisted_constants():
    """A tensor constant hoisted to the function entry still reaches the register."""
    mlir = compile_and_lower(kernel_scalar_literal, {"X": "*fp32", "O": "*fp32"})
    assert "arith.mulf" in mlir
    assert "vector<64xf32>" in mlir
    # The constant is rebuilt as a register value inside the region.
    assert "dense<2.000000e+00> : vector<64xf32>" in mlir


def test_lowering_math_ops():
    """math.* with an AVE lowering stays elementwise on the register."""
    mlir = compile_and_lower(kernel_math, {"X": "*fp32"})
    assert "math.sqrt" in mlir
    assert "vector<64xf32>" in mlir
    assert "tensor<64xf32>" not in mlir


def test_lowering_loop_carried_register():
    """A loop-carried accumulator becomes an scf.for with vector iter_args."""
    mlir = compile_and_lower(kernel_loop_accumulate, {"X": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "iter_args" in mlir
    # The carried value is a register, not a tensor.
    assert "vector<64xf32>" in mlir
    assert "tensor<64xf32>" not in mlir
    assert "vector.transfer_read" in mlir


def test_lowering_rank2_elementwise():
    """A rank-2 tile is shape-cast to the flat register for the arithmetic."""
    mlir = compile_and_lower(kernel_rank2_elementwise, {"X": "*fp32"})
    # The boundary keeps the tile's rank, the arithmetic is flat.
    assert "vector.transfer_read" in mlir
    assert "vector<8x8xf32>" in mlir
    assert "vector<64xf32>" in mlir
    assert "vector.shape_cast" in mlir
    assert "arith.addf" in mlir
    assert "tensor<" not in mlir


def test_lowering_strided_store():
    """The strided store keeps the memref strides the vsstb gate needs."""
    mlir = compile_and_lower(kernel_strided_store, {"X": "*fp8e5"})
    assert mlir.count("vector.transfer_write") == 1
    # Row stride 64 over a [8, 32] slice: not contiguous, 8 rows, one block wide.
    assert "strided<[64, 1]" in mlir
    # A copy with no arithmetic keeps the tile's rank: the flat form only
    # appears when something has to happen between the boundary ops, and the
    # shape-cast pair folds away otherwise.
    assert "vector<8x32xf8E5M2>" in mlir
    assert "tile.vstore" not in mlir


def test_lowering_masked_store():
    """The mask becomes a real transfer_write operand."""
    mlir = compile_and_lower(kernel_masked_store, {"X": "*fp32", "N": "i32"})
    write = [line for line in mlir.splitlines() if "vector.transfer_write" in line]
    assert len(write) == 1
    # The mask is an operand of the transfer ("tile[indices], mask"), so inactive
    # lanes are not written; its type is the comparison's predicate vector.
    # (The transfer's own verifier checks that the mask is an i1 vector of the
    # right lane count, and compile_and_lower asserts the module verifies.)
    assert "], %" in write[0]
    assert "arith.cmpi " in mlir
    # The lane index is a constant vector and the bound is a broadcast scalar.
    assert "dense<[0, 1, 2" in mlir
    assert "vector.broadcast" in mlir
    assert "arith.cmpi" in mlir


def test_lowering_reduce_to_scalar():
    """A reduction changes the lane count, so it is a real translation."""
    mlir = compile_and_lower(kernel_reduce_max, {"X": "*fp32"})
    # tl.max's outlined helper is inlined so the reduce is visible.
    assert "tt.call" not in mlir
    assert "vector.reduction <maxnumf>" in mlir
    # The scalar result is broadcast into the one-lane store, which is ONEPT
    # downstream (a one-element transfer).
    assert "vector.broadcast" in mlir
    assert "vector<1xf32>" in mlir
    assert "tensor<" not in mlir


def test_lowering_reduce_sum_kind():
    """The combining kind comes from the reduction's combiner op."""
    mlir = compile_and_lower(kernel_reduce_sum, {"X": "*fp32"})
    assert "vector.reduction <add>" in mlir


def test_lowering_interleave():
    """Interleaving two registers is one vector op, not a data movement."""
    mlir = compile_and_lower(kernel_interleave, {"X": "*fp32"})
    assert "vector.interleave" in mlir
    assert "tt.join" not in mlir
    assert "vector<64xf32>" in mlir


def test_lowering_split():
    """Splitting a register deinterleaves it; the reshape costs nothing."""
    mlir = compile_and_lower(kernel_split, {"X": "*fp32"})
    assert "vector.deinterleave" in mlir
    assert "tt.split" not in mlir
    assert "tt.reshape" not in mlir


def test_lowering_gather():
    """An indexed read becomes a vector.gather with a zero passthrough."""
    mlir = compile_and_lower(kernel_gather, {"X": "*fp32", "N": "i32"})
    assert "vector.gather" in mlir
    assert "vector.transfer_read" not in mlir
    # The passthrough must be a zero splat: the AVE gather lowering rejects a
    # select, so a non-zero passthrough would need an explicit vsel.
    assert "dense<0.000000e+00> : vector<64xf32>" in mlir


def test_lowering_dist_hint_forces_ave_op():
    """A hint bypasses the classifier and fixes the AVE pattern."""
    mlir = compile_and_lower(kernel_dist_hint, {"X": "*fp32"})
    assert "ave.hir.vload <NORM>" in mlir
    assert "ave.hir.masked_store <NORM_B32>" in mlir
    # The hint path builds the AVE ops directly, not transfer ops.
    assert mlir.count("vector.transfer_read") == 0
    assert mlir.count("vector.transfer_write") == 0


def test_lowering_subreg_tile_bounds(capfd):
    """A sub-register tile whose allocation is too small is rejected.

    The load reads a whole register, so a 128-byte allocation behind a 32-lane
    tile would read past its end. The diagnostic goes to stderr.
    """
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_subreg_tile_too_small, {"X": "*fp32"})
    assert "readable bits remain" in capfd.readouterr().err


def test_lowering_scatter():
    """An indexed store lowers to the AVE scatter (vector.scatter has no pattern)."""
    mlir = compile_and_lower(kernel_scatter, {"X": "*fp32"})
    assert "ave.hir.vscatter" in mlir
    assert "vector.transfer_write" not in mlir
    assert "vector.scatter" not in mlir


def test_lowering_rejects_unsupported_ops():
    """Anything outside the register whitelist is a compile error."""
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_unsupported, {"X": "*fp32", "O": "*fp32"})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
