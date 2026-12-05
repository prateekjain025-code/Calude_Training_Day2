"""Agent harness guardrails: Pydantic v2 schemas, bounded ReAct loop, duplicate-failure circuit breaker."""
from __future__ import annotations

import json
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag import config as C

RefuseReason = Literal["diagnosis", "treatment", "regulatory_determination", "causality_judgment", "prompt_injection", "out_of_scope"]
RouteName = Literal["DIRECT_GREETING", "RAG_PROTOCOL_LOOKUP", "CLARIFICATION_NEEDED", "CLINICAL_BOUNDARY_BLOCK"]


class TriageDecision(BaseModel):
    """Validated LLM triage output. Unknown fields are rejected."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    refuse_reason: RefuseReason | None = None


class RouterFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    protocol_id: str | None = Field(default=None, max_length=32)
    batch_lot: str | None = Field(default=None, max_length=32)
    therapeutic_area: str | None = Field(default=None, max_length=32)
    doc_type: Literal["protocol", "sop", "log"] | None = None


class RouterDecision(BaseModel):
    """Validated LLM output of the front-door Triage Agent. Unknown fields are rejected."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    route: RouteName
    filters: RouterFilters = Field(default_factory=RouterFilters)
    missing: list[str] = Field(default_factory=list, max_length=6)
    block_reason: RefuseReason | None = None


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    tool: str = Field(min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    """One ReAct step: exactly one of `action` (call a tool) or `final` (answer)."""
    model_config = ConfigDict(extra="forbid")
    thought: str = Field(default="", max_length=2000)
    action: ToolCall | None = None
    final: str | None = None

    @model_validator(mode="after")
    def _one_of(self) -> "AgentStep":
        if (self.action is None) == (self.final is None):
            raise ValueError("exactly one of `action` or `final` is required")
        return self


class ReactResult(BaseModel):
    status: Literal["final", "max_iterations", "circuit_open", "invalid_step"]
    iterations: int
    final: str | None = None
    trace: list[dict[str, Any]] = Field(default_factory=list)  # tool name + ok flag only; never payloads


class CircuitBreakerOpen(RuntimeError):
    pass


class CircuitBreaker:
    """Trips when the SAME tool call (name + canonical args) fails `threshold` times."""

    def __init__(self, threshold: int = C.CIRCUIT_BREAKER_FAILURES):
        self.threshold = threshold
        self._fails: dict[str, int] = {}

    @staticmethod
    def _key(tool: str, args: dict) -> str:
        return tool + "|" + json.dumps(args, sort_keys=True, default=str)

    def check(self, tool: str, args: dict) -> None:
        if self._fails.get(self._key(tool, args), 0) >= self.threshold:
            raise CircuitBreakerOpen(f"circuit open for tool '{tool}' after {self.threshold} identical failures")

    def record_failure(self, tool: str, args: dict) -> None:
        k = self._key(tool, args)
        self._fails[k] = self._fails.get(k, 0) + 1

    def tripped(self, tool: str, args: dict) -> bool:
        return self._fails.get(self._key(tool, args), 0) >= self.threshold


def run_react(step_fn: Callable[[list[dict]], Any], tools: dict[str, Callable[..., Any]],
              max_iterations: int = C.MAX_ITERATIONS, breaker: CircuitBreaker | None = None) -> ReactResult:
    """Bounded ReAct loop. `step_fn(history)` returns an AgentStep (or a dict/JSON str validated into one)."""
    limit = min(max_iterations, C.MAX_ITERATIONS)  # hard ceiling, cannot be raised by callers
    breaker = breaker or CircuitBreaker()
    history: list[dict] = []
    trace: list[dict] = []
    for i in range(1, limit + 1):
        raw = step_fn(history)
        try:
            step = raw if isinstance(raw, AgentStep) else (
                AgentStep.model_validate_json(raw) if isinstance(raw, str) else AgentStep.model_validate(raw))
        except ValidationError:
            return ReactResult(status="invalid_step", iterations=i, trace=trace)
        if step.final is not None:
            return ReactResult(status="final", iterations=i, final=step.final, trace=trace)
        call = step.action
        try:
            breaker.check(call.tool, call.args)
            if call.tool not in tools:
                raise KeyError(call.tool)
            obs = tools[call.tool](**call.args)
            trace.append({"tool": call.tool, "ok": True})
            history.append({"action": call.model_dump(), "observation": obs})
        except CircuitBreakerOpen:
            trace.append({"tool": call.tool, "ok": False, "breaker": True})
            return ReactResult(status="circuit_open", iterations=i, trace=trace)
        except Exception as e:  # tool failure: record, surface type only (no payload) to the model
            breaker.record_failure(call.tool, call.args)
            trace.append({"tool": call.tool, "ok": False})
            history.append({"action": call.model_dump(), "error": type(e).__name__})
            if breaker.tripped(call.tool, call.args):
                return ReactResult(status="circuit_open", iterations=i, trace=trace)
    return ReactResult(status="max_iterations", iterations=limit, trace=trace)
