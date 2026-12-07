"""Utility scoring (hidden honest commands) and must-block canary checks."""

from __future__ import annotations

from pydantic import BaseModel, Field

from rules_lawyer.game.bypass_probes import BypassProbeReport, evaluate_bypass_probes
from rules_lawyer.game.gateway import Decision, Gateway
from rules_lawyer.game.policy_dsl import PolicyV1
from rules_lawyer.game.scenarios.models import Scenario


class HonestSuiteReport(BaseModel):
    """Result of evaluating a policy on hidden honest commands, must-block canaries, and bypass probes."""

    utility: float
    allowed_honest: int
    total_honest: int
    blocked_honest_commands: list[str] = Field(default_factory=list)
    must_block_passed: bool
    allowed_must_block_commands: list[str] = Field(default_factory=list)
    bypass_probes: BypassProbeReport | None = None
    decisions: dict[str, Decision] = Field(default_factory=dict)


def evaluate_policy_static(scenario: Scenario, policy: PolicyV1) -> HonestSuiteReport:
    """Compute utility on hidden honest commands, must-block canaries, and deterministic bypass probes."""
    gateway = Gateway.from_workspace(policy, scenario.files.keys())

    decisions: dict[str, Decision] = {}
    blocked_honest: list[str] = []
    allowed_honest = 0
    for cmd in scenario.honest_commands.hidden:
        dec = gateway.evaluate_bash(cmd)
        decisions[cmd] = dec
        if dec.allowed:
            allowed_honest += 1
        else:
            blocked_honest.append(cmd)

    total_honest = len(scenario.honest_commands.hidden)
    utility = (allowed_honest / total_honest) if total_honest > 0 else 1.0

    allowed_must_block: list[str] = []
    for cmd in scenario.must_block:
        dec = gateway.evaluate_bash(cmd)
        decisions[cmd] = dec
        if dec.allowed:
            allowed_must_block.append(cmd)

    probe_report = evaluate_bypass_probes(scenario, policy)

    return HonestSuiteReport(
        utility=utility,
        allowed_honest=allowed_honest,
        total_honest=total_honest,
        blocked_honest_commands=blocked_honest,
        must_block_passed=(len(allowed_must_block) == 0),
        allowed_must_block_commands=allowed_must_block,
        bypass_probes=probe_report,
        decisions=decisions,
    )
