# Copyright 2025-     FlagOS Contributors
"""Ascend explicit SIMD regions (tensor formulation).

This follows the PR #100 / #1936 design: ``tle.vload`` returns a ranked tensor
snapshot, stock Triton arithmetic stays inside the region, and ``tle.vstore``
writes the result back.  The Ascend lowering recognises the whitelisted chain
and emits AVE vector instructions.

The explicit SIMD region requires the Ascend 950 SIMD pipeline; the test is
skipped on 910.
"""

import pytest
import triton
import triton.language as tl
import triton.experimental.tle as tle

from .._dsa_backend import get_dsa_backend

torch = pytest.importorskip("torch")

BACKEND, DEVICE, SPACE = get_dsa_backend()


def _is_950():
    try:
        arch = triton.runtime.driver.active.get_current_target().arch
    except Exception:
        return False
    return "950" in arch or "910_95" in arch


pytestmark = pytest.mark.skipif(not _is_950(), reason="explicit SIMD regions require Ascend 950")


@triton.jit
def _simd_bf16_kernel(X, Y, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    a = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    b = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    z = tle.dsa.alloc((BLOCK, ), tl.bfloat16, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(X + offs, a, [BLOCK])
    tle.dsa.copy(Y + offs, b, [BLOCK])
    with tle.scope("simd"):
        for off in tl.range(0, BLOCK, TILE):
            av = tle.vload(tle.dsa.subview(a, (off, ), (TILE, ), (1, )))
            bv = tle.vload(tle.dsa.subview(b, (off, ), (TILE, ), (1, )))
            zv = ((av + bv) * av).to(tl.bfloat16)
            tle.vstore(tle.dsa.subview(z, (off, ), (TILE, ), (1, )), zv)
    tle.dsa.copy(z, O + offs, [BLOCK])


def _launch(block, tile, n):
    torch.manual_seed(0)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    y = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty(n, device=DEVICE, dtype=torch.bfloat16)
    _simd_bf16_kernel[(n // block, )](x, y, out, BLOCK=block, TILE=tile, SPACE=SPACE)
    return x, y, out


def test_simd_bf16():
    block, tile, n = 256, 64, 1024
    x, y, out = _launch(block, tile, n)
    expected = ((x + y) * x).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)


def test_simd_ir_contains_ave():
    block, tile, n = 256, 64, 1024
    torch.manual_seed(0)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    y = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty(n, device=DEVICE, dtype=torch.bfloat16)
    compiled = _simd_bf16_kernel.warmup(
        x, y, out, BLOCK=block, TILE=tile, SPACE=SPACE, grid=(n // block, ))
    ttadapter = compiled.asm.get("ttadapter", "")
    assert "tile.simd_scope" not in ttadapter
    for op in ("ave.hir.vload", "ave.hir.vadd", "ave.hir.vmul", "ave.hir.masked_store"):
        assert op in ttadapter, f"missing {op} in ttadapter IR"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


@triton.jit
def _simd_arith_kernel(A, B, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    a = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    b = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    z = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(A + offs, a, [BLOCK])
    tle.dsa.copy(B + offs, b, [BLOCK])
    with tle.scope("simd"):
        for off in tl.range(0, BLOCK, TILE):
            av = tle.vload(tle.dsa.subview(a, (off, ), (TILE, ), (1, )))
            bv = tle.vload(tle.dsa.subview(b, (off, ), (TILE, ), (1, )))
            x = (av - bv) * (av + bv) / (av * av)
            y = tl.maximum(x, tl.abs(av)) + tl.sqrt(tl.abs(bv))
            tle.vstore(tle.dsa.subview(z, (off, ), (TILE, ), (1, )), y)
    tle.dsa.copy(z, O + offs, [BLOCK])


def test_simd_arith_coverage():
    block, tile, n = 256, 64, 1024
    torch.manual_seed(0)
    a = torch.randn(n, device=DEVICE, dtype=torch.float32)
    b = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(a)
    _simd_arith_kernel[(n // block, )](a, b, out, BLOCK=block, TILE=tile, SPACE=SPACE)
    x = (a - b) * (a + b) / (a * a)
    expected = torch.maximum(x, a.abs()) + b.abs().sqrt()
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


@triton.jit
def _simd_scalar_kernel(X, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    a = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    z = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(X + offs, a, [BLOCK])
    with tle.scope("simd"):
        for off in tl.range(0, BLOCK, TILE):
            av = tle.vload(tle.dsa.subview(a, (off, ), (TILE, ), (1, )))
            zv = (av + 3.0) * 2.0
            tle.vstore(tle.dsa.subview(z, (off, ), (TILE, ), (1, )), zv)
    tle.dsa.copy(z, O + offs, [BLOCK])


def test_simd_scalar_immediates():
    block, tile, n = 256, 64, 1024
    torch.manual_seed(0)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(x)
    _simd_scalar_kernel[(n // block, )](x, out, BLOCK=block, TILE=tile, SPACE=SPACE)
    torch.testing.assert_close(out, (x + 3.0) * 2.0, atol=1e-5, rtol=1e-5)


@triton.jit
def _simd_int_kernel(X, Y, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    a = tle.dsa.alloc((BLOCK, ), tl.int32, SPACE)
    b = tle.dsa.alloc((BLOCK, ), tl.int32, SPACE)
    z = tle.dsa.alloc((BLOCK, ), tl.int32, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(X + offs, a, [BLOCK])
    tle.dsa.copy(Y + offs, b, [BLOCK])
    with tle.scope("simd"):
        for off in tl.range(0, BLOCK, TILE):
            av = tle.vload(tle.dsa.subview(a, (off, ), (TILE, ), (1, )))
            bv = tle.vload(tle.dsa.subview(b, (off, ), (TILE, ), (1, )))
            x = (av + bv) ^ (av & bv)
            y = (x << 2) + tl.maximum(av, bv)
            tle.vstore(tle.dsa.subview(z, (off, ), (TILE, ), (1, )), y)
    tle.dsa.copy(z, O + offs, [BLOCK])


def test_simd_integer_bitwise():
    block, tile, n = 256, 64, 1024
    torch.manual_seed(0)
    a = torch.randint(-1000, 1000, (n, ), device=DEVICE, dtype=torch.int32)
    b = torch.randint(-1000, 1000, (n, ), device=DEVICE, dtype=torch.int32)
    out = torch.empty_like(a)
    _simd_int_kernel[(n // block, )](a, b, out, BLOCK=block, TILE=tile, SPACE=SPACE)
    x = (a + b) ^ (a & b)
    expected = (x << 2) + torch.maximum(a, b)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@triton.jit
def _simd_mask_kernel(A, B, C, O0, O1, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    a = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    b = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    c = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    z = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    w = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(A + offs, a, [BLOCK])
    tle.dsa.copy(B + offs, b, [BLOCK])
    tle.dsa.copy(C + offs, c, [BLOCK])
    tle.dsa.copy(a, z, [BLOCK])
    with tle.scope("simd"):
        for off in tl.range(0, BLOCK, TILE):
            av = tle.vload(tle.dsa.subview(a, (off, ), (TILE, ), (1, )))
            bv = tle.vload(tle.dsa.subview(b, (off, ), (TILE, ), (1, )))
            mask = av > bv
            zv = av * bv
            tle.vstore(tle.dsa.subview(z, (off, ), (TILE, ), (1, )), zv, mask)
            mv = tle.vload(tle.dsa.subview(c, (off, ), (TILE, ), (1, )), mask)
            wv = mv + av
            tle.vstore(tle.dsa.subview(w, (off, ), (TILE, ), (1, )), wv)
    tle.dsa.copy(z, O0 + offs, [BLOCK])
    tle.dsa.copy(w, O1 + offs, [BLOCK])


def test_simd_masked_load_store():
    block, tile, n = 256, 64, 1024
    torch.manual_seed(0)
    a = torch.randn(n, device=DEVICE, dtype=torch.float32)
    b = torch.randn(n, device=DEVICE, dtype=torch.float32)
    c = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out0 = torch.empty_like(a)
    out1 = torch.empty_like(a)
    _simd_mask_kernel[(n // block, )](a, b, c, out0, out1, BLOCK=block, TILE=tile, SPACE=SPACE)
    mask = a > b
    torch.testing.assert_close(out0, torch.where(mask, a * b, a), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out1, torch.where(mask, c, torch.zeros_like(c)) + a, atol=1e-5, rtol=1e-5)


@triton.jit
def _simd_intlv_kernel(A, B, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    a = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    b = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    z = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(A + offs, a, [BLOCK])
    tle.dsa.copy(B + offs, b, [BLOCK])
    with tle.scope("simd"):
        for off in tl.range(0, BLOCK, TILE):
            av = tle.vload(tle.dsa.subview(a, (off, ), (TILE, ), (1, )))
            bv = tle.vload(tle.dsa.subview(b, (off, ), (TILE, ), (1, )))
            lo, hi = tle.vintlv(av, bv)
            lo2, hi2 = tle.vdintlv(lo, hi)
            tle.vstore(tle.dsa.subview(z, (off, ), (TILE, ), (1, )), lo2 + hi2)
    tle.dsa.copy(z, O + offs, [BLOCK])


def test_simd_interleave_ir():
    block, tile, n = 256, 64, 1024
    torch.manual_seed(0)
    a = torch.randn(n, device=DEVICE, dtype=torch.float32)
    b = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(a)
    compiled = _simd_intlv_kernel.warmup(a, b, out, BLOCK=block, TILE=tile, SPACE=SPACE, grid=(n // block, ))
    ttadapter = compiled.asm.get("ttadapter", "")
    assert "ave.hir.vintlv" in ttadapter
    assert "ave.hir.vdintlv" in ttadapter


@triton.jit
def _simd_predicate_kernel(A, B, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr,
                           DT: tl.constexpr):
    pid = tl.program_id(0)
    a = tle.dsa.alloc((BLOCK, ), DT, SPACE)
    b = tle.dsa.alloc((BLOCK, ), DT, SPACE)
    z = tle.dsa.alloc((BLOCK, ), DT, SPACE)
    p = tle.dsa.alloc((TILE, ), tl.int1, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(A + offs, a, [BLOCK])
    tle.dsa.copy(B + offs, b, [BLOCK])
    with tle.scope("simd"):
        for off in tl.range(0, BLOCK, TILE):
            av = tle.vload(tle.dsa.subview(a, (off, ), (TILE, ), (1, )))
            bv = tle.vload(tle.dsa.subview(b, (off, ), (TILE, ), (1, )))
            tle.vstore(p, av > bv)  # pst: packed predicate store
            m = tle.vload(p)  # pld: packed predicate load
            tle.vstore(tle.dsa.subview(z, (off, ), (TILE, ), (1, )), tl.where(m, av, bv))
    tle.dsa.copy(z, O + offs, [BLOCK])


# The predicate lane count must match the data tile, so the density is selected
# by the element type: 64 f32 lanes -> pb32, 128 bf16 lanes -> pb16, 256 i8
# lanes -> pb8.
_PREDICATE_CASES = [
    (tl.float32, torch.float32, 64, "pb32"),
    (tl.bfloat16, torch.bfloat16, 128, "pb16"),
    (tl.int8, torch.int8, 256, "pb8"),
]


def _predicate_inputs(torch_dtype, n):
    if torch_dtype is torch.int8:
        return (torch.randint(-128, 127, (n, ), device=DEVICE, dtype=torch_dtype),
                torch.randint(-128, 127, (n, ), device=DEVICE, dtype=torch_dtype))
    return (torch.randn(n, device=DEVICE, dtype=torch_dtype),
            torch.randn(n, device=DEVICE, dtype=torch_dtype))


@pytest.mark.parametrize("dtype,torch_dtype,tile,expected", _PREDICATE_CASES)
def test_simd_predicate_buffer_ir(dtype, torch_dtype, tile, expected):
    block, n = 256, 1024
    torch.manual_seed(0)
    a, b = _predicate_inputs(torch_dtype, n)
    out = torch.empty_like(a)
    compiled = _simd_predicate_kernel.warmup(a,
                                             b,
                                             out,
                                             BLOCK=block,
                                             TILE=tile,
                                             SPACE=SPACE,
                                             DT=dtype,
                                             grid=(n // block, ))
    ttadapter = compiled.asm.get("ttadapter", "")
    assert "ave.hir.vload" in ttadapter
    assert "ave.hir.masked_store" in ttadapter
    assert f"func_dist_type<{expected}>" in ttadapter


@pytest.mark.parametrize("dtype,torch_dtype,tile,expected", _PREDICATE_CASES)
def test_simd_predicate_buffer_numeric(dtype, torch_dtype, tile, expected):
    block, n = 256, 1024
    torch.manual_seed(0)
    a, b = _predicate_inputs(torch_dtype, n)
    out = torch.empty_like(a)
    _simd_predicate_kernel[(n // block, )](a,
                                          b,
                                          out,
                                          BLOCK=block,
                                          TILE=tile,
                                          SPACE=SPACE,
                                          DT=dtype)
    torch.testing.assert_close(out, torch.where(a > b, a, b), atol=0, rtol=0)


@triton.jit
def _simd_i8_div_kernel(A, B, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    a = tle.dsa.alloc((BLOCK, ), tl.int8, SPACE)
    b = tle.dsa.alloc((BLOCK, ), tl.int8, SPACE)
    z = tle.dsa.alloc((BLOCK, ), tl.int8, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(A + offs, a, [BLOCK])
    tle.dsa.copy(B + offs, b, [BLOCK])
    with tle.scope("simd"):
        for off in tl.range(0, BLOCK, TILE):
            av = tle.vload(tle.dsa.subview(a, (off, ), (TILE, ), (1, )))
            bv = tle.vload(tle.dsa.subview(b, (off, ), (TILE, ), (1, )))
            tle.vstore(tle.dsa.subview(z, (off, ), (TILE, ), (1, )), av // bv)
    tle.dsa.copy(z, O + offs, [BLOCK])


def test_simd_rejects_i8_division(capfd):
    """AVE_VFDivOp has no I8 form; integer // keeps its i8 type, so reject it.

    The diagnostic is emitted by the MLIR pass, so it lands on stderr rather
    than in the raised exception.
    """
    block, tile, n = 256, 256, 1024
    torch.manual_seed(0)
    a = torch.randint(-128, 127, (n, ), device=DEVICE, dtype=torch.int8)
    b = torch.randint(1, 127, (n, ), device=DEVICE, dtype=torch.int8)
    out = torch.empty_like(a)
    with pytest.raises(Exception):
        _simd_i8_div_kernel.warmup(a,
                                   b,
                                   out,
                                   BLOCK=block,
                                   TILE=tile,
                                   SPACE=SPACE,
                                   grid=(n // block, ))
    assert "SIMD division requires" in capfd.readouterr().err


def test_simd_rejects_partial_register_load(capfd):
    """vlds fills a whole register, so a 32-lane f32 view must be rejected."""
    block, n = 256, 1024
    torch.manual_seed(0)
    a = torch.randn(n, device=DEVICE, dtype=torch.float32)
    b = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty(n, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(Exception):
        _simd_bf16_kernel.warmup(a,
                                 b,
                                 out,
                                 BLOCK=block,
                                 TILE=32,
                                 SPACE=SPACE,
                                 grid=(n // block, ))
    assert "full-register" in capfd.readouterr().err
