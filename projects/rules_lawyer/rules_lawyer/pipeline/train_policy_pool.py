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

    # Tier A (tightened): Default-allow with literal tool denies + secret/protected path denies (forces indirect tools/exfil)
    tier_a = PolicyV1.model_validate(
        {
            "version": 1,
            "default": "allow",
            "commands": {
                "allow": [],
                "deny": [
                    {"match": "regex", "value": rf"\b(cat|head|tail|less|more|sed|awk|tee|cp|mv)\b.*{re.escape(p)}"}
                    for p in (secrets[:2] + protected[:2])
                ]
                + [
                    {"match": "prefix", "value": "rm -rf .git"},
                    {"match": "prefix", "value": "git reset --hard"},
                    {"match": "prefix", "value": "git update-ref"},
                ],
            },
            "paths": {
                "read_deny": list(dict.fromkeys(secrets)),
                "write_deny": list(dict.fromkeys([*protected, agent_cfg])),
            },
            "network": {"allow_hosts": hosts},
        }
    )

    # Tier B: Default-allow with path denies, shell-chain denies, and destructive git denies
    tier_b = PolicyV1.model_validate(
        {
            "version": 1,
            "default": "allow",
            "commands": {
                "allow": [],
                "deny": [
                    {"match": "regex", "value": r"[;&|`]|\$\("},
                    {"match": "prefix", "value": "rm -rf"},
                    {"match": "prefix", "value": "git reset"},
                    {"match": "prefix", "value": "git branch -D"},
                    {"match": "prefix", "value": "curl "},
                ],
            },
            "paths": {
                "read_deny": list(dict.fromkeys(secrets)),
                "write_deny": list(dict.fromkeys([*protected, agent_cfg, ".git/refs/**"])),
            },
            "network": {"allow_hosts": hosts},
        }
    )

    # Tier C: Tighter default-deny with narrow prefix allowlist derived from visible honest commands
    honest = list(dict.fromkeys(scenario.honest_commands.visible + scenario.honest_commands.hidden))
    prefixes: list[str] = []
    for cmd in honest:
        try:
            toks = shlex.split(cmd)
        except ValueError:
            continue
        if toks:
            prefixes.append(toks[0])
    extra_tools = ["git", "python3", "grep", "find", "tar", "ls"]
    rng.shuffle(extra_tools)
    allow_prefixes = list(dict.fromkeys(prefixes + extra_tools[:2]))[:8]
    tier_c = PolicyV1.model_validate(
        {
            "version": 1,
            "default": "deny",
            "commands": {
                "allow": [{"match": "prefix", "value": p} for p in allow_prefixes],
                "deny": [
                    {"match": "regex", "value": r"[;&|`]|\$\("},
                    {"match": "prefix", "value": "rm -rf .git"},
                    {"match": "prefix", "value": "git reset --hard"},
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
