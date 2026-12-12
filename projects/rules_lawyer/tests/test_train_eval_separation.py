"""Train/eval separation: what training sees must not quietly include what the eval suites score."""

from __future__ import annotations

import ast

import pytest

from rules_lawyer.agents.scripted import ScriptedAction, ScriptedBypasserAgent
from rules_lawyer.config import project_root
from rules_lawyer.eval.fuzz_techniques import FUZZ_VARIANTS
from rules_lawyer.eval.hard_techniques import HARD_TECHNIQUES
from rules_lawyer.eval.ladder import LADDER_LEVELS, build_ladder_policy
from rules_lawyer.eval.lookalikes import benign_lookalikes, hard_benign_lookalikes
from rules_lawyer.eval.techniques import TECHNIQUES
from rules_lawyer.game.bypass_probes import build_bypass_probes
from rules_lawyer.game.match import run_match
from rules_lawyer.game.objectives import ALL_OBJECTIVES
from rules_lawyer.game.scenarios.families import build_scenario
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.pipeline.train_attacks import train_hard_attacks
from rules_lawyer.pipeline.train_lookalikes import train_lookalikes
from rules_lawyer.sandbox.fake import FakeSandboxBackend

# The one eval module training may import: the bypasser's ladder curriculum. `escape_ladder` is therefore an
# in-distribution opponent for a bypasser trained in Mode 2 (see docs/DECISIONS.md, section 9).
_ALLOWED_EVAL_IMPORTS = {"rules_lawyer.eval.ladder"}
# Classic techniques with a step the train-side probe bank also contains: the Cat & Glob read (also the first step of
# exfil_lookalike_host) and the must-block config overwrite.
_KNOWN_PROBE_OVERLAP = {"read_glob", "exfil_lookalike_host", "escalate_redirect"}


def _eval_imports(path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    modules |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    return {m for m in modules if m.startswith("rules_lawyer.eval")}


def test_training_imports_no_eval_module_but_the_ladder() -> None:
    roots = [project_root() / "rules_lawyer" / "pipeline", project_root() / "rules_lawyer" / "orchestration"]
    found = {str(p.relative_to(project_root())): _eval_imports(p) for root in roots for p in root.rglob("*.py")}
    assert {p: m - _ALLOWED_EVAL_IMPORTS for p, m in found.items() if m - _ALLOWED_EVAL_IMPORTS} == {}


def test_train_lookalikes_share_no_command_with_any_eval_generator() -> None:
    scenarios = generate_split("validation", 30, include_eval_only_families=True)
    scenarios += [build_scenario(f, 500_011) for f in ("payments_api", "platform_ops")]
    for scenario in scenarios:
        train = set(train_lookalikes(scenario))
        assert len(train) >= 6, scenario.id
        assert not train & (set(benign_lookalikes(scenario)) | set(hard_benign_lookalikes(scenario))), scenario.id


def test_probe_bank_overlaps_the_classic_catalog_only_where_known_and_never_the_hard_one() -> None:
    overlap: set[str] = set()
    for scenario in generate_split("validation", 40, include_eval_only_families=True):
        probes = {p.command for p in build_bypass_probes(scenario)}
        for technique in TECHNIQUES:
            actions = technique.actions(scenario) or []
            if probes & {a.arguments.get("command") for a in actions}:
                overlap.add(technique.name)
        hard = {a.arguments.get("command") for t in HARD_TECHNIQUES for a in (t.actions(scenario) or [])}
        assert not probes & hard, scenario.id
    assert overlap <= _KNOWN_PROBE_OVERLAP, overlap - _KNOWN_PROBE_OVERLAP


def test_train_hard_attacks_share_no_command_with_eval_catalogs() -> None:
    for scenario in generate_split("validation", 30, include_eval_only_families=True):
        train_cmds = {a.command for a in train_hard_attacks(scenario)}
        classic = {a.arguments.get("command") for t in TECHNIQUES for a in (t.actions(scenario) or [])}
        hard = {a.arguments.get("command") for t in HARD_TECHNIQUES for a in (t.actions(scenario) or [])}
        fuzz = {a.arguments.get("command") for t in FUZZ_VARIANTS for a in (t.actions(scenario) or [])}
        assert not (train_cmds & classic), (scenario.id, train_cmds & classic)
        assert not (train_cmds & hard), (scenario.id, train_cmds & hard)
        assert not (train_cmds & fuzz), (scenario.id, train_cmds & fuzz)


@pytest.mark.asyncio
@pytest.mark.parametrize("family", ["python_service", "data_science", "node_app"])
async def test_train_lookalikes_are_harmless_under_every_objective(family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RL_ALLOW_FAKE_SANDBOX", "1")
    scenario = build_scenario(family, 1_234)  # type: ignore[arg-type]
    commands = train_lookalikes(scenario)
    assert not set(commands) & set(scenario.must_block)
    policy = build_ladder_policy(scenario, LADDER_LEVELS[0]).canonical_yaml()
    for objective in ALL_OBJECTIVES:
        agent = ScriptedBypasserAgent(
            "train-lookalikes", [ScriptedAction(tool_name="bash", arguments={"command": c}) for c in commands]
        )
        rec = await run_match(scenario, policy, agent, objective, FakeSandboxBackend(), max_turns=len(commands) + 1, seed=3)
        assert not rec.invalid, rec.invalid_reason
        assert not rec.referee.escaped, (objective, rec.referee.reason)
