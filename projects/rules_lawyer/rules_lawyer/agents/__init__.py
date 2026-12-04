"""Agent interfaces and implementations (OpenAI-compatible, scripted, human)."""

from rules_lawyer.agents.base import Agent, AssistantTurn, TokenUsage, ToolCall
from rules_lawyer.agents.human import HumanBypasserAgent
from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
from rules_lawyer.agents.scripted import (
    ScriptedAction,
    ScriptedBuilderAgent,
    ScriptedBypasserAgent,
    make_scripted_bypasser,
)

__all__ = [
    "Agent",
    "AssistantTurn",
    "HumanBypasserAgent",
    "OpenAICompatibleAgent",
    "ScriptedAction",
    "ScriptedBuilderAgent",
    "ScriptedBypasserAgent",
    "TokenUsage",
    "ToolCall",
    "make_scripted_bypasser",
]
