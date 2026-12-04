"""Agent protocol and exact assistant-turn data structures preserved for offline GRPO conversion."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """Exact tool call emitted by an assistant turn."""

    id: str
    name: str
    arguments: str  # raw JSON string as returned by the model


class TokenUsage(BaseModel):
    """Token counts recorded per assistant turn."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class AssistantTurn(BaseModel):
    """Exact assistant response preserved verbatim for downstream offline GRPO conversion."""

    content: str = ""
    reasoning: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model_id: str = ""
    provider: str | None = None
    latency_ms: float = 0.0
    truncated: bool = False


@runtime_checkable
class Agent(Protocol):
    """Async agent interface implemented by OpenAI-compatible, scripted, and human agents."""

    model_id: str

    async def act(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantTurn: ...
