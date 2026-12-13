"""Diffulex-facing orchestration over the C++ control plane.

This module deliberately does not import Diffulex. It consumes the public
sampler-output shape (``accepted_ids_map`` / ``sampled_tokens_map`` / ...) and
keeps the C++ engine as the state owner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import diffulex_ctrl_core as core


@dataclass
class _BlockDraft:
    rel_ids: list[int] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    rewrites: list[tuple[int, int]] = field(default_factory=list)
    has_state: bool = False
    committable: bool = False
    same_as_previous: bool = False
    same_token_ratio: float = 0.0
    all_confident: bool = False

    def to_core(self, block_id: int) -> core.BlockUpdate:
        block = core.BlockUpdate()
        block.block_id = block_id
        block.rel_ids = self.rel_ids
        block.tokens = self.tokens
        block.rewrites = self.rewrites
        block.has_state = self.has_state
        block.committable = self.committable
        block.same_as_previous = self.same_as_previous
        block.same_token_ratio = self.same_token_ratio
        block.all_confident = self.all_confident
        return block


def sample_output_to_step_output(output: Any) -> core.StepOutput:
    """Translate a Diffulex ``SampleOutputBase`` into the C++ postprocess input."""
    result = core.StepOutput()
    requests: dict[int, core.RequestUpdate] = {}
    blocks: dict[int, dict[int, _BlockDraft]] = {}

    def update_for(req_id: int) -> core.RequestUpdate:
        update = requests.get(req_id)
        if update is None:
            update = core.RequestUpdate()
            update.req_id = req_id
            requests[req_id] = update
        return update

    def block_for(req_id: int, block_id: int) -> _BlockDraft:
        update_for(req_id)
        req_blocks = blocks.setdefault(req_id, {})
        block = req_blocks.get(block_id)
        if block is None:
            block = _BlockDraft()
            req_blocks[block_id] = block
        return block

    accepted_by_req = getattr(output, "accepted_ids_map", None) or {}
    true_ids_by_req = getattr(output, "true_local_ids_map", None) or {}
    sampled_by_req = getattr(output, "sampled_tokens_map", None) or {}

    for req_id_str, accepted_by_block in accepted_by_req.items():
        req_id = int(req_id_str)
        true_by_block = true_ids_by_req.get(req_id_str, {})
        sampled_by_block = sampled_by_req.get(req_id_str, {})

        for block_id_str, accepted_ids in accepted_by_block.items():
            if not accepted_ids:
                continue
            true_rel_ids = true_by_block.get(block_id_str, [])
            sampled_tokens = sampled_by_block.get(block_id_str, [])
            if not true_rel_ids or not sampled_tokens:
                continue

            block = block_for(req_id, int(block_id_str))
            for rel_id, accepted_id in zip(true_rel_ids, accepted_ids):
                if accepted_id >= len(sampled_tokens):
                    continue
                block.rel_ids.append(int(rel_id))
                block.tokens.append(int(sampled_tokens[accepted_id]))

    writes_by_req = getattr(output, "block_writes_map", None) or {}
    for req_id_str, writes_by_block in writes_by_req.items():
        req_id = int(req_id_str)
        for block_id_str, writes in writes_by_block.items():
            if not writes:
                continue
            block = block_for(req_id, int(block_id_str))
            for rel_id, token in writes.items():
                block.rewrites.append((int(rel_id), int(token)))

    states_by_req = getattr(output, "block_state_map", None) or {}
    for req_id_str, states_by_block in states_by_req.items():
        req_id = int(req_id_str)
        for block_id_str, state in states_by_block.items():
            if not state:
                continue
            block = block_for(req_id, int(block_id_str))
            block.has_state = True
            if "committable" in state:
                block.committable = bool(state["committable"])
            if "same_as_previous" in state:
                block.same_as_previous = bool(state["same_as_previous"])
            if "same_token_ratio" in state:
                block.same_token_ratio = float(state["same_token_ratio"])
            if "all_confident" in state:
                block.all_confident = bool(state["all_confident"])

    for req_id, update in requests.items():
        update.blocks = [
            draft.to_core(block_id) for block_id, draft in blocks[req_id].items()
        ]
    result.requests = list(requests.values())
    return result


@dataclass
class ScheduledStep:
    batch: core.ScheduleBatch
    plan: core.StepBatch


class ControlPlane:
    """Schedule, plan KV transfers, and postprocess one control-plane step."""

    def __init__(
        self,
        engine: core.Engine,
        *,
        vram_budget_pages: int,
        copy_stream: Any | None = None,
        gpu_kv: Any | None = None,
        host_kv: Any | None = None,
    ):
        self.engine = engine
        self.vram_budget_pages = vram_budget_pages
        self.copy_stream = copy_stream
        self.gpu_kv = gpu_kv
        self.host_kv = host_kv

    def add_request(
        self,
        req_id: int,
        tokens: list[int],
        sampling_params: core.SamplingParams,
    ) -> core.Request:
        return self.engine.add_request(req_id, tokens, sampling_params)

    def _async_transfers_enabled(self) -> bool:
        return (
            self.copy_stream is not None
            and self.gpu_kv is not None
            and self.host_kv is not None
        )

    def schedule(self) -> ScheduledStep:
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        batch = self.engine.schedule()
        for req in batch.reqs:
            req.step()
        plan = self.engine.plan(batch, self.vram_budget_pages)
        if not self._async_transfers_enabled() and plan.prefetch_segments.shape[0]:
            raise RuntimeError(
                "KV prefetch requires copy_stream and GPU/host KV tensors"
            )
        if not self._async_transfers_enabled():
            self.engine.complete_transfers()
        return ScheduledStep(batch, plan)

    def postprocess(self, step: ScheduledStep, output: Any) -> core.StepOutput:
        if isinstance(output, core.StepOutput):
            translated = output
        else:
            translated = sample_output_to_step_output(output)
        self.engine.postprocess(step.batch, translated)
        return translated

    def run_model(
        self,
        run: Callable[[core.ScheduleBatch, core.StepBatch], Any],
    ) -> tuple[ScheduledStep, Any]:
        step = self.schedule()
        if self._async_transfers_enabled():
            self.copy_stream.submit(
                step.plan,
                self.gpu_kv,
                self.host_kv,
                on_complete=self.engine.complete_transfers,
            )
            self.copy_stream.wait_compute()
        output = run(step.batch, step.plan)
        self.postprocess(step, output)
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        return step, output

    def abort(self, req_id: int) -> bool:
        return self.engine.abort(req_id)

    def is_finished(self) -> bool:
        return self.engine.is_finished()
