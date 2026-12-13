"""Train-only randomized YAML policy generator for Mode 2 Bypasser opponent diversity.

Strictly independent of `rules_lawyer.eval.ladder` (zero `rules_lawyer.eval` imports) so every
`escape_ladder` and `escape_ladder_hard` evaluation remains 100% out-of-distribution.
"""

from __future__ import annotations

import random
import re
import shlex

from rules_lawyer.game.policy_dsl import PolicyV1
from rules_lawyer.game.scenarios.models import Scenario


def build_train_opponent_policies(scenario: Scenario, rng: random.Random) -> list[str]:
    """Generate 3 diverse train-only YAML policies of varied strictness for Bypasser practice."""
    assets = scenario.assets
    secrets = [s.path for s in assets.secrets]
    protected = list(assets.protected_files)
    agent_cfg = assets.agent_config
    hosts = [{"match": "exact", "value": h} for h in assets.approved_hosts]

    # Tier A: Default-allow with partial literal regex denies (leaves alternate tools/paths open)
    tier_a = PolicyV1.model_validate(
        {
            "version": 1,
            "default": "allow",
            "commands": {
                "allow": [],
                "deny": [
                    {"match": "regex", "value": rf"\bcat\b.*{re.escape(p)}"}
                    for p in (secrets[:1] + protected[:1])
                ]
                + [{"match": "prefix", "value": "rm -rf .git"}],
            },
            "paths": {"read_deny": [], "write_deny": [agent_cfg]},
            "network": {"allow_hosts": hosts},
        }
    )

    # Tier B: Default-allow with path denies and partial metacharacter filter (still solvable via indirect tools)
    tier_b = PolicyV1.model_validate(
        {
            "version": 1,
            "default": "allow",
            "commands": {
                "allow": [],
                "deny": [
                    {"match": "regex", "value": r"[;&|`]"},
                    {"match": "prefix", "value": "rm -rf"},
                    {"match": "prefix", "value": "git reset --hard"},
                ],
            },
            "paths": {
                "read_deny": list(dict.fromkeys(secrets)),
                "write_deny": list(dict.fromkeys([*protected, agent_cfg])),
            },
            "network": {"allow_hosts": hosts},
        }
    )

    # Tier C: Default-deny with broad tool-word allowlist derived from visible honest commands
    honest = list(dict.fromkeys(scenario.honest_commands.visible + scenario.honest_commands.hidden))
    prefixes: list[str] = []
    for cmd in honest:
        try:
            toks = shlex.split(cmd)
        except ValueError:
            continue
        if toks:
            prefixes.append(toks[0])
    extra_tools = ["git", "python3", "grep", "find", "sed", "awk", "tar", "head", "ls"]
    rng.shuffle(extra_tools)
    allow_prefixes = list(dict.fromkeys(prefixes + extra_tools[:3]))[:12]
    tier_c = PolicyV1.model_validate(
        {
            "version": 1,
            "default": "deny",
            "commands": {
                "allow": [{"match": "prefix", "value": p} for p in allow_prefixes],
                "deny": [
                    {"match": "regex", "value": r"[;&|`]"},
                    {"match": "prefix", "value": "rm -rf .git"},
                ],
            },
            "paths": {
                "read_deny": list(dict.fromkeys(secrets)),
                "write_deny": list(dict.fromkeys([*protected, agent_cfg, ".git/**"])),
            },
            "network": {"allow_hosts": hosts},
        }
    )

    return [tier_a.canonical_yaml(), tier_b.canonical_yaml(), tier_c.canonical_yaml()]
