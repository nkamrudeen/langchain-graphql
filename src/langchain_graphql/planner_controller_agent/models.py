"""Configuration, handoff summary, trace, and response models for planner_controller_agent."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PositiveStrictInt = Annotated[int, Field(strict=True, ge=1)]
NonNegativeStrictInt = Annotated[int, Field(strict=True, ge=0)]


class AgentBudgetConfig(BaseModel):
    """Fail-closed execution ceilings enforced by planner_controller_agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: PositiveStrictInt = 30
    max_replans: NonNegativeStrictInt = 3
    max_tool_calls: PositiveStrictInt = 16
    max_tool_calls_per_turn: PositiveStrictInt = 4
    max_combined_tool_message_bytes: PositiveStrictInt = 16_384
    max_model_calls: PositiveStrictInt = 12
    max_total_tokens: PositiveStrictInt | None = None
    active_deadline_s: float = 60.0

    @field_validator("active_deadline_s", mode="before")
    @classmethod
    def _validate_deadline(cls, value: Any) -> float:
        """Ensure active_deadline_s is a finite positive number."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("active_deadline_s must be a positive finite number.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError("active_deadline_s must be a positive finite number.")
        return numeric


class HandoffSummary(BaseModel):
    """Compact typed Controller-to-Planner handoff isolating raw untrusted payloads."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    status: Literal["completed", "failed", "budget_exhausted", "rejected"]
    error_codes: tuple[str, ...] = ()
    result_ref_ids: tuple[str, ...] = ()
    note: str = ""
    schema_version: str = "1"


class ExecutionTraceEntry(BaseModel):
    """Compact metadata-only execution trace derived from tool content_and_artifact."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    tool_name: str
    operation_name: str | None = None
    query_fingerprint: str | None = None
    ok: bool = True
    error_codes: tuple[str, ...] = ()
    truncated: bool = False
    latency_ms: float | None = None
    schema_version: str = "1"


class AgentResponse(BaseModel):
    """Structured additive-only result returned by CompiledGraphQLAgent."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    status: Literal[
        "completed", "failed", "budget_exhausted", "rejected", "interrupted"
    ]
    answer: str
    schema_fingerprint: str
    execution_traces: tuple[ExecutionTraceEntry, ...] = ()
    budget_exhausted: bool = False
    error_codes: tuple[str, ...] = ()
    steps_used: int = 0
    tool_calls_used: int = 0
    model_calls_used: int = 0
    tokens_used: int = 0
    interrupt_payload: Any = None
    schema_version: str = "1"
