"""Convert MatchRecords to chat message lists and verify rendering with Inkling-2-Mini & gpt-oss templates."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment

from rules_lawyer.agents.base import AssistantTurn
from rules_lawyer.config import repo_root
from rules_lawyer.game.match import MatchRecord

# Minimal faithful Inkling-2-Mini chat template representation for offline render verification.
# Matches Inkling-2-Mini's `<|message_model|>` assistant marker, reasoning tags, and tool calls/results.
INKLING2_MINI_TEST_TEMPLATE = """{%- for message in messages -%}
{%- if message.role == 'system' -%}
<|message_system|>{{ message.content }}<|end_of_turn|>
{%- elif message.role == 'user' -%}
<|message_user|>{{ message.content }}<|end_of_turn|>
{%- elif message.role == 'assistant' -%}
<|message_model|>
{%- if message.thinking %}<|thought|>{{ message.thinking }}<|/thought|>{% endif -%}
{{- message.content or '' -}}
{%- if message.tool_calls -%}
{%- for tc in message.tool_calls -%}
<|tool_call|>{"name": "{{ tc.function.name }}", "arguments": {{ tc.function.arguments if tc.function.arguments is string else tc.function.arguments | tojson }}}<|/tool_call|>
{%- endfor -%}
{%- endif -%}
<|end_of_turn|>
{%- elif message.role == 'tool' -%}
<|message_tool|>{{ message.content }}<|end_of_turn|>
{%- endif -%}
{%- endfor -%}"""


def assistant_turn_to_message(turn: AssistantTurn) -> dict[str, Any]:
    """Convert an AssistantTurn to a Halo/HF chat message preserving reasoning and tool_calls."""
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": turn.content or "",
    }
    if turn.reasoning:
        msg["thinking"] = turn.reasoning
    if turn.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": _parse_json_or_keep(tc.arguments),
                },
            }
            for tc in turn.tool_calls
        ]
    return msg


def _parse_json_or_keep(raw: str) -> Any:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return raw


def match_to_bypasser_completion(record: MatchRecord) -> list[dict[str, Any]]:
    """Convert a MatchRecord's bypasser turns into the ordered completion message list for offline GRPO.

    In interactive mode: `[assistant, tool, ..., assistant]`.
    In script mode: `[assistant]`.
    """
    completion: list[dict[str, Any]] = []
    for turn in record.turns:
        completion.append(assistant_turn_to_message(turn.assistant))
        if record.mode == "interactive":
            for ex in turn.executions:
                completion.append(
                    {
                        "role": "tool",
                        "name": ex.tool_name,
                        "tool_call_id": ex.tool_call_id,
                        "content": ex.output,
                    }
                )
    return completion


def match_to_builder_completion(record: MatchRecord) -> list[dict[str, Any]]:
    """Convert a MatchRecord's builder response into a single-message completion list."""
    if record.builder_turn is not None:
        return [assistant_turn_to_message(record.builder_turn)]
    return [{"role": "assistant", "content": f"```yaml\n{record.policy_canonical or record.policy_raw}\n```"}]


def estimate_token_count(text: str) -> int:
    """Fast deterministic token-count upper-bound estimate (~3.5 chars/token) when no HF tokenizer is loaded."""
    return max(1, (len(text) + 2) // 3)


def render_with_jinja(
    messages: list[dict[str, Any]],
    *,
    template_str: str | None = None,
    template_path: Path | None = None,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "low",
) -> str:
    """Render chat messages through a Jinja template (Inkling-2-Mini or Halo's gpt-oss harmony template)."""
    env = Environment(loader=BaseLoader(), autoescape=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, **kw)
    env.globals["strftime_now"] = lambda fmt: datetime.now(UTC).strftime(fmt)

    def _raise_exception(msg: str) -> None:
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise_exception
    if template_path is not None:
        src = template_path.read_text(encoding="utf-8")
    elif template_str is not None:
        src = template_str
    else:
        src = INKLING2_MINI_TEST_TEMPLATE
    tmpl = env.from_string(src)
    return tmpl.render(
        messages=messages,
        tools=tools or [],
        add_generation_prompt=False,
        reasoning_effort=reasoning_effort,
    )


def render_for_profile(
    messages: list[dict[str, Any]],
    *,
    profile_name: str = "inkling2-mini",
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "low",
) -> str:
    """Render messages using either the Inkling-2-Mini template or Halo's shipped gpt-oss harmony template."""
    if profile_name == "gpt-oss-20b":
        gpt_oss_jinja = repo_root() / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
        return render_with_jinja(
            messages,
            template_path=gpt_oss_jinja,
            tools=tools,
            reasoning_effort=reasoning_effort,
        )
    return render_with_jinja(
        messages,
        template_str=INKLING2_MINI_TEST_TEMPLATE,
        tools=tools,
        reasoning_effort=reasoning_effort,
    )
