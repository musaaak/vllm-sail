# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp QSA PCP K/V gather helper (upstream PR #70326).

The owner starts the side-stream all_gather of cat(K, V) right after the
QKV projection; ``_run_qsa`` waits on that stream before writing the
globally-ordered rows at the global slot mapping. The stream sequence lives
here, not in the patch module, so the device suite exercises the same code
the patched forward runs (same split as ``qsa_fa3_forward``).
"""

from __future__ import annotations

import torch
from vllm.distributed import get_pcp_group

_PCP_QSA_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _pcp_qsa_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _PCP_QSA_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _PCP_QSA_STREAMS[device] = stream
    return stream


def start_pcp_kv_gather(
    key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.cuda.Stream, torch.Tensor, int, int]:
    """All-gather cat(K, V) on a side stream; returns (stream, kv, widths)."""
    stream = _pcp_qsa_stream(key.device)
    current_stream = torch.cuda.current_stream()
    key_width = key.shape[1] * key.shape[2]
    value_width = value.shape[1] * value.shape[2]
    local_kv = torch.cat((key.flatten(1), value.flatten(1)), dim=-1)
    stream.wait_stream(current_stream)
    local_kv.record_stream(stream)
    with torch.cuda.stream(stream):
        gathered_kv = get_pcp_group().all_gather(local_kv, dim=0)
    return stream, gathered_kv, key_width, value_width


__all__ = ["start_pcp_kv_gather"]
