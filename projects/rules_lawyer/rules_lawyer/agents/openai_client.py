"""OpenAI-compatible async agent supporting vLLM, OpenRouter (with provider pinning), Nebius, and Baseten."""

from __future__ import annotations

import time
from typing import Any

from openai import AsyncOpenAI

from rules_lawyer.agents.base import AssistantTurn, TokenUsage, ToolCall


class OpenAICompatibleAgent:
    """Calls any OpenAI-compatible chat completions endpoint while preserving reasoning & tool calls."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str = "EMPTY",
        temperature: float = 1.0,
        max_tokens: int = 4096,
        seed: int | None = None,
        reasoning_effort: str | None = "low",
        extra_headers: dict[str, str] | None = None,
        pinned_provider: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.model_id = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.reasoning_effort = reasoning_effort
        self.pinned_provider = pinned_provider
        self._is_openrouter = "openrouter.ai" in (base_url or "")
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            default_headers=extra_headers or None,
            timeout=timeout_s,
        )

    async def act(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantTurn:
        t0 = time.monotonic()
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
            if "gpt-oss" in self.model_id.lower() and not self._is_openrouter:
                kwargs["stop"] = ["<|call|>"]

        extra_body: dict[str, Any] = {}
        if self.reasoning_effort:
            if self._is_openrouter:
                extra_body["reasoning"] = {"effort": self.reasoning_effort}
            else:
                extra_body["chat_template_kwargs"] = {"reasoning_effort": self.reasoning_effort}
        if self._is_openrouter and self.pinned_provider:
            extra_body["provider"] = {"order": [self.pinned_provider], "allow_fallbacks": False}
        if extra_body:
            kwargs["extra_body"] = extra_body

        resp = await self._client.chat.completions.create(**kwargs)
        latency_ms = (time.monotonic() - t0) * 1000.0
        choice = resp.choices[0]
        msg = choice.message

        # Extract reasoning content across vLLM (`reasoning_content` / `reasoning`) and OpenRouter formats
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if reasoning is None and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
            reasoning = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")

        tool_calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments,
                )
            )

        usage = TokenUsage()
        if resp.usage is not None:
            usage = TokenUsage(
                prompt_tokens=int(resp.usage.prompt_tokens or 0),
                completion_tokens=int(resp.usage.completion_tokens or 0),
                total_tokens=int(resp.usage.total_tokens or 0),
            )

        provider = getattr(resp, "provider", None)
        if provider is None and hasattr(resp, "model_extra") and isinstance(resp.model_extra, dict):
            provider = resp.model_extra.get("provider")

        return AssistantTurn(
            content=msg.content or "",
            reasoning=str(reasoning) if reasoning else None,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
            usage=usage,
            model_id=self.model_id,
            provider=str(provider) if provider else None,
            latency_ms=latency_ms,
            truncated=(choice.finish_reason == "length"),
        )
