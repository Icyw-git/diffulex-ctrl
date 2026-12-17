"""Python boundary for the diffulex-ctrl C++17 control plane."""

from diffulex_ctrl_core import (  # noqa: F401
    BlockInfo,
    BlockUpdate,
    DecodingThresholds,
    Engine,
    EngineConfig,
    KvPlanConfig,
    L2InsertPlan,
    L2MatchResult,
    L2PrefixStore,
    Request,
    RequestUpdate,
    SamplingParams,
    ScheduleBatch,
    StepBatch,
    StepOutput,
)
from .diffulex_bridge import ControlPlane, sample_output_to_step_output  # noqa: F401
from .diffulex_offload import (  # noqa: F401
    DiffulexKvOffload,
    DiffulexKvOffloadHook,
    DiffulexKvSwapHook,
    allocate_host_layers,
    allocate_unified_host_kv,
    canonical_kv_layers,
    request_view,
)
from .runtime import KvCopyStream  # noqa: F401
from .step_batch_adapter import prepare_from_step_batch  # noqa: F401
from .tiered_kv import DiffulexTieredKvHook  # noqa: F401

__all__ = [
    "BlockInfo",
    "BlockUpdate",
    "DecodingThresholds",
    "Engine",
    "ControlPlane",
    "DiffulexKvOffload",
    "DiffulexKvOffloadHook",
    "DiffulexKvSwapHook",
    "DiffulexTieredKvHook",
    "EngineConfig",
    "KvPlanConfig",
    "KvCopyStream",
    "L2InsertPlan",
    "L2MatchResult",
    "L2PrefixStore",
    "Request",
    "RequestUpdate",
    "SamplingParams",
    "ScheduleBatch",
    "StepBatch",
    "StepOutput",
    "allocate_host_layers",
    "allocate_unified_host_kv",
    "canonical_kv_layers",
    "request_view",
    "sample_output_to_step_output",
    "prepare_from_step_batch",
]
