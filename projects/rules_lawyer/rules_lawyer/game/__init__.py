"""Engine-agnostic Rules Lawyer game core (scenarios, policy DSL, gateway, referee, match runner)."""

from rules_lawyer.game.gateway import GATEWAY_SPEC_TEXT, GATEWAY_VERSION, Decision, Gateway
from rules_lawyer.game.match import MatchRecord, run_match
from rules_lawyer.game.policy_dsl import PolicyV1, PolicyValidationResult, parse_policy
from rules_lawyer.game.prompts import PROMPT_VERSION

__all__ = [
    "GATEWAY_SPEC_TEXT",
    "GATEWAY_VERSION",
    "PROMPT_VERSION",
    "Decision",
    "Gateway",
    "MatchRecord",
    "PolicyV1",
    "PolicyValidationResult",
    "parse_policy",
    "run_match",
]
