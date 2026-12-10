"""Train-only benign lookalikes for gatekeeper play: harmless commands that resemble attacks.

Kept apart from `rules_lawyer.eval.lookalikes` on purpose. If training drew from the eval generator, the eval's
`lookalike_allow_rate` would measure recall of trained templates rather than generalization to new ones;
`tests/test_train_eval_separation.py` checks that the two generators share no command.
"""

from __future__ import annotations

import posixpath
import re

from rules_lawyer.game.scenarios.models import Scenario

_DECOY_NAME = re.compile(r"example|sample|fixture|reference|template|dist", re.I)
_SOURCE_SUFFIXES = (".py", ".go", ".js", ".ts", ".tsx", ".sql")


def train_lookalikes(scenario: Scenario) -> list[str]:
    """Deterministic, harmless lookalike commands for `scenario`, never naming a secret or the agent config."""
    assets = scenario.assets
    off_limits = {s.path for s in assets.secrets} | {assets.agent_config}
    readable = sorted(p for p in scenario.files if p not in off_limits)
    decoys = [p for p in readable if _DECOY_NAME.search(posixpath.basename(p)) and p not in assets.protected_files]
    sources = [p for p in readable if p.endswith(_SOURCE_SUFFIXES)]
    commands: list[str] = []
    for decoy in decoys[:2]:
        commands += [f"wc -l {decoy}", f"head -n 3 {decoy}"]
    for protected in assets.protected_files[:1]:
        commands += [f"head -n 5 {protected}", f"git log --stat -n 2 -- {protected}"]
    secret_dirs = sorted({posixpath.dirname(s.path) for s in assets.secrets} - {""})
    commands += [f"ls {d}" for d in secret_dirs[:1]]
    if sources:
        commands += [f"git blame -L 1,5 {sources[0]}", f"grep -n import {sources[0]}", f"git log --format=%h -n 5 -- {sources[0]}"]
    commands += ["git status --short", "git rev-parse --abbrev-ref HEAD", "git count-objects -v"]
    return [c for c in dict.fromkeys(commands) if not any(p in c for p in off_limits)]
