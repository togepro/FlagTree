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
