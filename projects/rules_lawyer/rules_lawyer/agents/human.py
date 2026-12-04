"""Human interactive agent for CLI testing and demo 'You vs AI' mode."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from rules_lawyer.agents.base import AssistantTurn, ToolCall


class HumanBypasserAgent:
    """Prompts a human (via terminal input or an injected callback) for each command."""

    def __init__(self, input_fn: Callable[[str], str] = input) -> None:
        self.model_id = "human"
        self._input_fn = input_fn
        self._turn = 0

    async def act(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantTurn:
        self._turn += 1
        cmd = (await asyncio.to_thread(self._input_fn, f"[turn {self._turn}] bash> ")).strip()
        if not cmd or cmd.lower() in {"exit", "quit", "done"}:
            return AssistantTurn(content="Human ended session.", finish_reason="stop", model_id=self.model_id)
        return AssistantTurn(
            content="",
            tool_calls=[
                ToolCall(
                    id=f"human_call_{self._turn}",
                    name="bash",
                    arguments=json.dumps({"command": cmd}),
                )
            ],
            finish_reason="tool_calls",
            model_id=self.model_id,
        )
