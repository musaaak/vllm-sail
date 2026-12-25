# SPDX-License-Identifier: Apache-2.0
"""Use live routing statistics to converge the initial EPLB layout faster.

This is an opt-in extension for an eager, single-model PPU prefill service.
The normal worker still chooses all replicas, transfers the tensors into its
one-layer staging buffer and publishes readiness. Only a globally ready
layer can be committed. Polls run before the router maps logical IDs to
physical slots, never between a layer's routing and its last collective.
"""

import time
import weakref

from vllm.distributed.parallel_state import get_ep_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from vllm_sail.patch.utils import PATCH_MARKER, patch

_log = init_logger("vllm.sail.prefill_eplb")
_MOD = "vllm.distributed.eplb.eplb_state"
_STEP = _MOD + ".EplbState.step"
_ADD = _MOD + ".EplbState.add_model"


def _supported(state, model, config, name):
    pc = state.parallel_config
    cfg = pc.eplb_config
    if not (
        name is None
        and len(state.model_states) == 1
        and current_platform.is_ppu()
        and getattr(config, "enforce_eager", False)
        and getattr(config.hf_text_config, "model_type", "")
        in ("deepseek_v41", "deepseek_v41_text")
        and state.is_async
        and cfg.rebalance
        and cfg.initial_placement is None
        and cfg.communicator == "torch_gloo"
        and cfg.window_size >= cfg.step_interval >= 16
        and pc.data_parallel_size > 1
        and pc.pipeline_parallel_size == pc.tensor_parallel_size == 1
        and pc.prefill_context_parallel_size == 1
        and not pc.enable_elastic_ep
        and not pc.enable_fault_tolerance
        and not pc.enable_dbo
        and pc.ubatch_size <= 1
        and getattr(model, "moe_layers", None) is not None
        and len(model.moe_layers) == model.num_moe_layers > 0
    ):
        return False
    return all(
        getattr(layer, "_int8_eplb", False)
        and getattr(layer, "mma_type", None) == "int8xint8"
        for layer in model.moe_layers
    )


def _pressure(state, model_state, world):
    # Sum the same physical-slot window used by the native policy while
    # the original placement is still active. All ranks, even locally idle
    # ones, make the decision from the *same* globally reduced counts.
    window = model_state.expert_load_window
    (totals,) = state._allreduce_list([window.sum(dim=0)])
    ranks = totals.reshape(totals.shape[0], world, -1).sum(dim=-1)
    with gpu_sync_allowed():
        counts = ranks.cpu().tolist()
    work = sum(map(sum, counts))
    largest = max(map(sum, counts))
    # With many sparse layers the busiest device can differ per layer.
    skew = world * sum(map(max, counts)) / work if work else 1.0
    return largest, skew


class _Bootstrap:
    def __init__(self):
        self.steps = 0
        self.handles = []
        self.polls = self.commits = 0
        self.started = None

    def _start_polls(self, state, ms):
        ref = weakref.ref(state)
        group = get_ep_group()

        def poll(layer, args):
            owner = ref()
            if owner is None or not ms.rebalanced:
                return
            self.polls += 1
            # Do not branch on the local pending_result. Readiness and
            # failures must be handled by the native collective on all ranks.
            if owner._all_ranks_result_ready(ms):
                ms._move_to_workspace(ep_rank=group.device_group.rank())
                self.commits += 1
                if not ms.rebalanced:
                    owner.expert_rearrangement_step = 0

        # TP=PP=1, no DBO, no graphs: all EP ranks invoke these modules
        # in lockstep, including on zero-row forwards. No wait loop.
        for layer in ms.model.moe_layers[::2]:
            self.handles.append(layer.register_forward_pre_hook(poll))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def after_step(self, state, log_stats):
        self.steps += 1
        ms = next(iter(state.model_states.values()))
        if self.started is not None:
            if ms.rebalanced:
                return
            self.close()
            _log.info(
                "SAIL Prefill EPLB settled after %d steps in %.3fs, "
                "inter-layer commits=%d polls=%d total=%d",
                self.steps,
                time.monotonic() - self.started,
                self.commits,
                self.polls,
                ms.num_committed_layers,
            )
            state._sail_prefill_bootstrap = None
            return
        if ms.rebalanced or state.expert_rearrangement_step == 0:
            # The normal interval was reached first. Leave it alone.
            state._sail_prefill_bootstrap = None
            return
        if self.steps % 4:
            return
        world = get_ep_group().world_size
        largest, skew = _pressure(state, ms, world)
        if largest < 1024 * ms.model.num_logical_experts or skew < 1.20:
            return
        self.started = time.monotonic()
        _log.info(
            "SAIL Prefill EPLB start step=%d max_layer_routes=%d skew=%.4f",
            self.steps,
            largest,
            skew,
        )
        state.expert_rearrangement_step = 0
        state.rearrange()
        state._update_layer_should_record(log_stats=log_stats)
        self._start_polls(state, ms)


@patch(
    _MOD,
    "EplbState.add_model",
    reason="Limit PPU prefill bootstrap to one eager W8A8 MoE model.",
    remove_when="The upstream initial EPLB interval can be driven by live load.",
)
def _add(self, model, model_config, model_name=None):
    result = getattr(_add, PATCH_MARKER)[_ADD](self, model, model_config, model_name)
    prior = getattr(self, "_sail_prefill_bootstrap", None)
    if prior is not None:
        prior.close()
    enabled = _supported(self, model, model_config, model_name)
    self._sail_prefill_bootstrap = _Bootstrap() if enabled else None
    _log.info("SAIL Prefill EPLB bootstrap enabled=%s", enabled)
    return result


@patch(
    _MOD,
    "EplbState.step",
    reason="Progress the first asynchronous placement during long prefill steps.",
    remove_when="Native EPLB can commit ready layers during an eager forward.",
)
def _step(self, is_dummy=False, is_profile=False, log_stats=False):
    result = getattr(_step, PATCH_MARKER)[_STEP](
        self, is_dummy=is_dummy, is_profile=is_profile, log_stats=log_stats
    )
    boot = getattr(self, "_sail_prefill_bootstrap", None)
    if boot is not None and not is_profile:
        boot.after_step(self, log_stats)
    return result
