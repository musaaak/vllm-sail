# SPDX-License-Identifier: Apache-2.0
"""Compare the installed M890 sampler patch with independent stock vLLM.

Run this file in a dedicated pytest process before any sampler warmup.
"""

import pytest

from tests.support.topk_topp import capture_sampler, load_sampler_pair

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]

ROWS = 4
VOCAB = 32771  # Also exercise the partial not-vector-aligned final block.


@pytest.fixture(scope="module")
def samplers():
    import torch
    from vllm.platforms import current_platform

    is_ppu = getattr(current_platform, "is_ppu", None)
    if not callable(is_ppu) or not is_ppu():
        pytest.skip("requires the SAIL PPU platform, not NVIDIA SM89")
    with torch.cuda.device(0):
        stock, installed = load_sampler_pair()
        yield torch, stock, installed


def _inputs(torch, case):
    device = "cuda:0"
    vocab_idx = torch.arange(VOCAB, device=device, dtype=torch.int32)
    if case == "narrow":
        # Almost the entire vocabulary lies in one non-last first-round bin.
        # Sub-bin jitter forces refinement rather than only a flat tie.
        row = -0.5 - (vocab_idx % 4096).float() * (2.0**-22)
        row[0] = 0.0
    else:
        row = torch.full((VOCAB,), -24.0, device=device, dtype=torch.float32)
        if case == "ties":
            row[:2048] = 0.0
        else:
            row[:1024] = torch.linspace(
                0.0, -2.0, 1024, device=device, dtype=torch.float32
            )
        last_bin_start = -8191.0 / 512.0
        row[-4] = last_bin_start + 2.0**-12
        row[-3] = last_bin_start
        row[-2] = last_bin_start - 2.0**-12
        row[-1] = -float("inf")
    # Different layouts in the same batch, with distinct thresholds.
    logits = torch.stack([row.roll(17 * i) for i in range(ROWS)])
    p = torch.tensor([0.6173, 0.7421, 0.8677, 0.9513], device=device, dtype=torch.float32)
    return logits, p


def _assert_bits(torch, actual, expected):
    torch.testing.assert_close(
        actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "case,top_k", [("tail", None), ("tail", 768), ("ties", None), ("narrow", None)]
)
def test_installed_sampler_matches_stock_eager(samplers, case, top_k):
    torch, stock, installed = samplers
    logits, p = _inputs(torch, case)
    k = None if top_k is None else torch.full_like(p, top_k, dtype=torch.int32)
    expected = stock.apply_top_k_top_p_triton(logits.clone(), k, p)
    actual = installed.apply_top_k_top_p_triton(logits.clone(), k, p)
    _assert_bits(torch, actual, expected)

    # SELF_C is the terminal state of the histogram/gather or radix path.
    # Do not accept a comparison that only exercised the small tier shortcut.
    for module in (stock, installed):
        buffers = module.buffers(logits.device, ROWS, VOCAB)
        assert bool((buffers["state"][:ROWS] == module.SELF_C.value).all())
        if case == "narrow":
            floor = buffers["span"].view(-1, 4)[:ROWS, 1]
            assert bool((floor > module.LOWEST.value).all()), "span never narrowed"


def test_installed_sampler_matches_stock_graph_replay(samplers):
    torch, stock, installed = samplers
    first = _inputs(torch, "tail")
    second = _inputs(torch, "narrow")
    graphs = [capture_sampler(torch, module, *first) for module in (stock, installed)]

    # Same graph and addresses, new data and sampling thresholds every replay.
    for logits, p in (first, (second[0], second[1].flip(0)), first):
        expected = stock.apply_top_k_top_p_triton(logits.clone(), None, p)
        for graph, static_logits, static_p in graphs:
            static_logits.copy_(logits)
            static_p.copy_(p)
            graph.replay()
            _assert_bits(torch, static_logits, expected)
        _assert_bits(torch, graphs[0][1], graphs[1][1])
