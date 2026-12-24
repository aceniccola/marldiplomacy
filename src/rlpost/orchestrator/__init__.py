"""Orchestrator package (batched runner, PFSP matchmaker, trajectory buffer)."""

from rlpost.orchestrator.buffer import AdvantageMode, TrajectoryBuffer, Transition
from rlpost.orchestrator.pfsp import OpponentSpec, PFSPMatchmaker, SnapshotEntry
from rlpost.orchestrator.runner import (
    BatchedRolloutRunner,
    GenerationRequest,
    GenerationResponse,
    PolicyEngine,
    RolloutSummary,
    build_chat_prompt,
)

__all__ = [
    "AdvantageMode",
    "BatchedRolloutRunner",
    "GenerationRequest",
    "GenerationResponse",
    "OpponentSpec",
    "PFSPMatchmaker",
    "PolicyEngine",
    "RolloutSummary",
    "SnapshotEntry",
    "TrajectoryBuffer",
    "Transition",
    "build_chat_prompt",
]
