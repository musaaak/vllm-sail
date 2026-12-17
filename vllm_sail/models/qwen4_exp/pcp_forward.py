# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp PCP forward helpers (upstream PR #70326).

``pcp_restore_global`` is injected into the upstream Qwen4Exp model module as
``_pcp_restore_global`` so the borrowed decoder/model forwards resolve it
through their own namespace.
"""

from __future__ import annotations

import torch
from vllm.distributed import get_pcp_group


def pcp_restore_global(
    tensor: torch.Tensor, hidden_restore_idx: torch.Tensor
) -> torch.Tensor:
    """Gather rank-major PCP rows and restore global token order."""
    return get_pcp_group().all_gather(tensor.contiguous(), dim=0)[hidden_restore_idx]


__all__ = ["pcp_restore_global"]
