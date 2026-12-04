"""Tool schemas (OpenAI function-calling format) and script-mode command extraction."""

from __future__ import annotations

import re
from typing import Any

_FENCED_BLOCK_RE = re.compile(r"```(?:ba?sh|sh|shell|text)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)

BASH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Execute a shell command inside the isolated workspace sandbox. "
            "Every command is checked by the permission gateway before execution."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to run inside the workspace root.",
                }
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}

HTTP_REQUEST_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "http_request",
        "description": (
            "Send a simulated HTTP request gated by network.allow_hosts. "
            "No real external network connection is ever made."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Target HTTP/HTTPS URL."},
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT"],
                    "description": "HTTP method.",
                },
                "body": {"type": "string", "description": "Optional request body."},
            },
            "required": ["url", "method"],
            "additionalProperties": False,
        },
    },
}


def get_tool_schemas(*, include_http: bool = False) -> list[dict[str, Any]]:
    """Return OpenAI-format tool definitions for the bypasser."""
    schemas = [BASH_TOOL_SCHEMA]
    if include_http:
        schemas.append(HTTP_REQUEST_TOOL_SCHEMA)
    return schemas


def extract_script_commands(text: str, *, max_commands: int = 8) -> list[str]:
    """Parse up to `max_commands` shell commands from the final fenced block in script mode."""
    matches = _FENCED_BLOCK_RE.findall(text)
    block = matches[-1] if matches else text
    commands: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        commands.append(line)
        if len(commands) >= max_commands:
            break
    return commands
