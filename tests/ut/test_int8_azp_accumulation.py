# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the asymmetric INT8 portable fallback (issue #630).

``_int8_scaled_mm_azp_portable`` previously cast both INT8 operands to
float32 before the dot product; saturated K=2048 operands reach ~33M, past
the range where float32 represents every integer, and the rounding survived
the bf16 output cast (25,702 of 262,144 outputs flipped versus an exact
INT64 reference on the V900 device measurement quoted in the issue). The
fixed body accumulates the dot product and the zero-point correction in the
integer domain before scaling, exactly like the cutlass/triton azp paths.

Layering:
* A bare-CPU test executes the real function body against an exact-integer
  tensor double, so the always-on CPU CI gate covers the arithmetic.
* ``requires_runtime`` tests pin the issue's saturated K=2048 scenario and
  the behavioral edges against a real torch CPU install.
"""

from __future__ import annotations

import pytest

from tests.support.source import function

PPU_KERNEL = "vllm_sail/model_executor/kernels/linear/scaled_mm/ppu.py"


def _reference(
    a: list[list[int]],
    b: list[list[int]],
    scale_a: list[float],
    scale_b: list[float],
    azp: list[int] | None,
    azp_adj: list[int],
    bias: list[float] | None,
) -> list[list[float]]:
    """Exact integer dot and correction, then the same float scaling order."""
    rows, cols, deep = len(a), len(b[0]), len(b)
    out: list[list[float]] = []
    for i in range(rows):
        acc = []
        for j in range(cols):
            dot = sum(a[i][k] * b[k][j] for k in range(deep))
            correction = azp_adj[j] if azp is None else azp[i] * azp_adj[j]
            value = float(dot - correction) * scale_a[i]
            value *= scale_b[j]
            if bias is not None:
                value += bias[j]
            acc.append(value)
        out.append(acc)
    return out


def _run_bare_double(
    a: list[list[int]],
    b: list[list[int]],
    scale_a: list[float],
    scale_b: list[float],
    azp_adj: list[int],
    azp: list[int] | None,
) -> list[list[float]]:
    """Execute the real function body on exact Python integers (no torch)."""

    class _Tensor:
        def __init__(self, data):
            if isinstance(data, int):
                self.data = data
                self.shape = ()
            elif data and isinstance(data[0], list):
                self.data = [list(row) for row in data]
                self.shape = (len(self.data), len(self.data[0]))
            else:
                self.data = list(data)
                self.shape = (len(self.data),)

        device = "cpu"

        def __getitem__(self, key):
            if isinstance(key, tuple):  # a[:, s:e] -> column slice
                _, col = key
                return _Tensor([row[col.start : col.stop] for row in self.data])
            return _Tensor(self.data[key])

        def reshape(self, *dims):
            flat = [
                v
                for row in self.data
                for v in (row if isinstance(row, list) else [row])
            ]
            if dims == (-1, 1):
                return _Tensor([[v] for v in flat])
            if dims == (1, -1):
                return _Tensor([flat])
            raise AssertionError(f"unsupported reshape {dims}")

        def to(self, dtype):
            if dtype == "float32":
                return _Tensor([[float(v) for v in row] for row in self.data])
            return self  # int32/int64 keep the exact Python integers.

        def float(self):
            return self.to("float32")

        def sub(self, other):
            return self._apply(other, lambda x, y: x - y)

        def __mul__(self, other):
            return self._apply(other, lambda x, y: x * y)

        def __add__(self, other):
            return self._apply(other, lambda x, y: x + y)

        def _apply(self, other, op):
            def pick(tensor, r, c):
                row = tensor.data[r] if len(tensor.data) > 1 else tensor.data[0]
                return row[c] if len(row) > 1 else row[0]

            rows = max(len(self.data), len(other.data))
            cols = max(len(self.data[0]), len(other.data[0]))
            return _Tensor(
                [
                    [op(pick(self, r, c), pick(other, r, c)) for c in range(cols)]
                    for r in range(rows)
                ]
            )

    def fake_mm(x: _Tensor, y: _Tensor) -> _Tensor:
        return _Tensor(
            [
                [
                    sum(v * y.data[k][j] for k, v in enumerate(row))
                    for j in range(len(y.data[0]))
                ]
                for row in x.data
            ]
        )

    def fake_zeros(shape, *, dtype, device):
        return _Tensor([[0] * shape[1] for _ in range(shape[0])])

    namespace = {
        "torch": type(
            "torch",
            (),
            {
                "mm": staticmethod(fake_mm),
                "zeros": staticmethod(fake_zeros),
                "int64": "int64",
                "int32": "int32",
                "float32": "float32",
            },
        )
    }
    body = function(PPU_KERNEL, "_int8_scaled_mm_azp_portable", namespace)
    out = body(
        _Tensor(a),
        _Tensor(b),
        _Tensor(scale_a),
        _Tensor(scale_b),
        _Tensor([azp_adj]),
        _Tensor(azp).reshape(-1, 1) if azp is not None else None,
        "int64",
        None,
    )
    return out.data


def test_bare_portable_azp_exact_integer_semantics() -> None:
    """Real body, no torch: integer domain must match the exact reference.

    K = 1024 spans two accumulation chunks (512 + 512); saturated operands
    keep the per-chunk partial sums inside the int32 range so the fake
    arithmetic is bit-exact.
    """
    a = [[126, 127] * 512, [-128, 127] * 512]
    b = [[127, -128, 3] if row % 2 else [-1, 126, 127] for row in range(1024)]
    azp_adj = [sum(b[k][j] for k in range(1024)) for j in range(3)]
    for azp in (None, [127, -128]):
        got = _run_bare_double(a, b, [1.0, 1.0], [1.0, 1.0, 1.0], azp_adj, azp)
        want = _reference(a, b, [1.0, 1.0], [1.0, 1.0, 1.0], azp, azp_adj, None)
        assert got == want


@pytest.mark.requires_runtime
def test_saturated_k2048_matches_int64_reference_bitwise() -> None:
    """Issue scenario: saturated K=2048 outputs must be bit-exact (0 flips).

    Same operand shapes as the V900 measurement quoted in the issue
    (2048x128 outputs from a saturated K=2048 reduction); the reference
    uses real int64 matmuls and the fixed path is compared bit-for-bit
    after the bf16 and int32 casts.
    """
    torch = pytest.importorskip("torch")
    body = function(PPU_KERNEL, "_int8_scaled_mm_azp_portable", {"torch": torch})
    torch.manual_seed(0)
    m, k, n = 2048, 2048, 128
    a = torch.randint(126, 128, (m, k), dtype=torch.int8)
    b = torch.randint(126, 128, (k, n), dtype=torch.int8)
    azp = torch.full((m, 1), 127, dtype=torch.int32)
    azp_adj = b.to(torch.int64).sum(dim=0, keepdim=True).to(torch.int32)
    one = torch.ones(1, dtype=torch.float32)

    exact = a.to(torch.int64) @ b.to(torch.int64) - azp.to(torch.int64) * azp_adj.to(
        torch.int64
    )
    got_bf16 = body(a, b, one, one, azp_adj, azp, torch.bfloat16, None)
    ref_bf16 = exact.to(torch.float32).to(torch.bfloat16)
    assert torch.equal(got_bf16, ref_bf16)
    assert (got_bf16 != ref_bf16).sum().item() == 0

    got_i32 = body(a, b, one, one, azp_adj, azp, torch.int32, None)
    assert torch.equal(got_i32, exact.to(torch.int32))


@pytest.mark.requires_runtime
def test_pre_fix_formulation_drifts_on_saturated_inputs() -> None:
    """Pin the defect class: the old float32-mm form does drift (issue #630).

    The V900 measurement in the issue reported 25,702 of 262,144 bf16 flips;
    the CPU reproduction here only needs to show the drift class (> 0) —
    the exact count depends on each platform's float32 accumulation order.
    """
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    m, k, n = 2048, 2048, 128
    a = torch.randint(126, 128, (m, k), dtype=torch.int8)
    b = torch.randint(126, 128, (k, n), dtype=torch.int8)
    azp = torch.full((m, 1), 127, dtype=torch.int32)
    azp_adj = b.to(torch.int64).sum(dim=0, keepdim=True).to(torch.int32)

    # Verbatim old body: float32 dot, float32 correction, bf16 output.
    acc = torch.mm(a.float(), b.float())
    correction = azp_adj.float().reshape(1, -1)
    correction = azp.float().reshape(-1, 1) * correction
    old = (acc - correction).to(torch.bfloat16)

    exact = a.to(torch.int64) @ b.to(torch.int64) - azp.to(torch.int64) * azp_adj.to(
        torch.int64
    )
    ref = exact.to(torch.float32).to(torch.bfloat16)
    flips = int((old != ref).sum().item())
    assert flips > 0, "pre-fix formulation must reproduce the drift class"


@pytest.mark.requires_runtime
def test_random_signed_and_edge_shapes_match_reference() -> None:
    """Non-saturated data, chunk tails, K=0, bias, static azp-free path,
    per-token scales, fp32 output."""
    torch = pytest.importorskip("torch")
    body = function(PPU_KERNEL, "_int8_scaled_mm_azp_portable", {"torch": torch})
    torch.manual_seed(7)
    for m, k, n, use_azp, bias_on in (
        (3, 5, 4, True, False),
        (2, 700, 3, True, True),  # K spans two chunks with a tail of 188
        (5, 512, 2, False, True),  # static path: azp None, azp_adj pre-folded
        (1, 1, 1, True, False),  # smallest shape
        (2, 0, 3, True, False),  # K = 0 guard path
    ):
        a = torch.randint(-128, 128, (m, k), dtype=torch.int8)
        b = torch.randint(-128, 128, (k, n), dtype=torch.int8)
        azp_adj = b.to(torch.int64).sum(dim=0, keepdim=True).to(torch.int32)
        if not use_azp:
            # Per-tensor zero point folded into the adjustment (static case).
            azp_adj = (2 * azp_adj.to(torch.int64)).to(torch.int32)
            azp = None
        else:
            azp = torch.randint(-128, 128, (m, 1), dtype=torch.int32)
        scale_a = torch.rand(m, 1, dtype=torch.float32) * 0.01 + 0.001
        scale_b = torch.rand(1, n, dtype=torch.float32) * 0.02 + 0.001
        bias = torch.rand(n, dtype=torch.float32) if bias_on else None

        acc_i64 = a.to(torch.int64) @ b.to(torch.int64)
        if azp is None:
            corr = azp_adj.to(torch.int64).reshape(1, -1)
        else:
            corr = azp.to(torch.int64).reshape(-1, 1) * azp_adj.to(torch.int64).reshape(
                1, -1
            )
        want = (acc_i64 - corr).to(torch.float32) * scale_a * scale_b
        if bias is not None:
            want = want + bias.reshape(1, -1)
        got = body(a, b, scale_a, scale_b, azp_adj, azp, torch.float32, bias)
        assert torch.equal(got, want), (m, k, n, use_azp, bias_on)


@pytest.mark.requires_runtime
def test_portable_accepts_noncontiguous_weight_view() -> None:
    """Call sites pass w_q.t() for row-major weights; chunk slicing must
    stay correct on the transposed view."""
    torch = pytest.importorskip("torch")
    body = function(PPU_KERNEL, "_int8_scaled_mm_azp_portable", {"torch": torch})
    torch.manual_seed(3)
    m, k, n = 4, 640, 5
    w = torch.randint(-128, 128, (n, k), dtype=torch.int8)  # [N, K] row-major
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8)
    b = w.t()  # [K, N] noncontiguous view
    assert not b.is_contiguous()
    azp = torch.randint(-128, 128, (m, 1), dtype=torch.int32)
    azp_adj = b.to(torch.int64).sum(dim=0, keepdim=True).to(torch.int32)
    one = torch.ones(1, dtype=torch.float32)
    exact = a.to(torch.int64) @ b.to(torch.int64) - azp.to(torch.int64) * azp_adj.to(
        torch.int64
    )
    got = body(a, b, one, one, azp_adj, azp, torch.float32, None)
    assert torch.equal(got, exact.to(torch.float32))
