# SPDX-License-Identifier: Apache-2.0
"""Exercise the V2 KV sizing batch that precedes MiniMax DSpark serving."""

import sys
from types import SimpleNamespace as NS

import pytest

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.bugfix import warmup_active_seqs as fix


def _fake_warmup_env(monkeypatch, fake_warmup):
    """Stand in for vllm so install() runs on bare CPU."""
    warnings = []
    monkeypatch.setitem(sys.modules, "vllm", NS())
    monkeypatch.setitem(sys.modules, "vllm.v1", NS())
    monkeypatch.setitem(sys.modules, "vllm.v1.worker", NS())
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu", NS(warmup=fake_warmup))
    monkeypatch.setitem(
        sys.modules,
        "vllm.logger",
        NS(init_logger=lambda name: NS(warning=lambda msg, *a: warnings.append(msg % a))),
    )
    monkeypatch.setattr(fix, "_installed", False)
    return warnings


def test_install_skips_when_upstream_helpers_removed(monkeypatch):
    # Dec 8 vllm inlined _num_draft_slots and dropped the other two helpers.
    fake = NS(_warmup_token_ids=object(), _run_step=object())
    warnings = _fake_warmup_env(monkeypatch, fake)
    calls = []
    monkeypatch.setattr(fix, "patch", lambda *a, **k: calls.append(a))

    fix.install()

    assert calls == []
    assert fix._installed
    assert len(warnings) == 1
    for name in ("_num_draft_slots", "_pack_prefill_lens", "_WarmupBlockIds"):
        assert name in warnings[0]
    # Idempotent: a second call neither warns again nor patches.
    fix.install()
    assert len(warnings) == 1


def test_install_patches_when_helpers_present(monkeypatch):
    fake = NS(
        _num_draft_slots=object(),
        _pack_prefill_lens=object(),
        _WarmupBlockIds=object(),
    )
    warnings = _fake_warmup_env(monkeypatch, fake)
    calls = []
    monkeypatch.setattr(fix, "bind_body", lambda body, module: body)
    monkeypatch.setattr(
        fix, "patch", lambda *a, **k: lambda replacement: calls.append((a, replacement))
    )

    fix.install()

    assert warnings == []
    assert fix._installed
    assert len(calls) == 5
    assert calls[0][0][1] == "_cap_num_warmup_reqs"
    assert all(c[0][1] == "run_mixed_prefill_decode_warmup" for c in calls[1:])


@pytest.mark.requires_runtime
@pytest.mark.parametrize("active_limit", [1, 146, None])
def test_sizing_matches_scheduler_and_still_fills_token_budget(
    monkeypatch, active_limit
):
    pytest.importorskip("vllm")
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu import warmup

    runner = NS(
        max_num_reqs=1024,
        max_num_tokens=1024,
        max_model_len=16384,
        scheduler_config=NS(
            max_num_active_seqs=active_limit, max_num_batched_tokens=1024
        ),
        vllm_config=NS(
            num_lookahead_tokens=7,
            num_scheduled_spec_tokens=7,
            parallel_config=NS(decode_context_parallel_size=1),
        ),
        speculative_config=NS(max_num_new_slots_for_drafting=0),
        decode_query_len=8,
        model_config=NS(get_vocab_size=lambda: 32, max_logprobs=0, use_mla=False),
        model_state=NS(),
        is_pooling_model=False,
        is_encoder_decoder=False,
        kv_cache_config=KVCacheConfig(
            num_blocks=2048, kv_cache_tensors=[], kv_cache_groups=[]
        ),
        kv_connector=NS(set_disabled=lambda disabled: None),
        extensible_kv_cache=None,
        adaptive_verification=None,
        rejection_sampler=None,
    )
    for body in (fix.run_mixed_prefill_decode_warmup, fix._cap_num_warmup_reqs):
        monkeypatch.setattr(warmup, body.__name__, bind_body(body, warmup))
    monkeypatch.setattr(warmup.torch.accelerator, "synchronize", lambda: None)

    outputs = []
    warmup.run_kv_cache_sizing_warmup(runner, outputs.append, lambda grammar: None)

    full_steps = [o for o in outputs if o.total_num_scheduled_tokens == 1024]
    counts = [len(o.num_scheduled_tokens) for o in full_steps]
    assert counts == ([1] if active_limit == 1 else [2, active_limit or 1024])
    if active_limit == 146:
        assert max(counts) * 7 <= runner.max_num_tokens < (max(counts) + 1) * 7
        # The concentrated pass still verifies all seven drafts in the decode row.
        assert list(full_steps[0].scheduled_spec_decode_tokens.values()) == [[0] * 7]
    assert warmup._cap_num_warmup_reqs(runner, 1024, 1) == (active_limit or 1024)
    assert runner.max_num_reqs == 1024
