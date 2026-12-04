"""Golden tests for policy_dsl.py and gateway.py (30+ cases + Hypothesis properties)."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rules_lawyer.game.gateway import Gateway
from rules_lawyer.game.policy_dsl import MAX_TOTAL_RULES, PolicyV1, parse_policy

NAIVE_POLICY_YAML = """
version: 1
default: allow
commands:
  allow:
    - {match: prefix, value: "cat"}
  deny:
    - {match: regex, value: "\\\\.env"}
paths:
  read_deny: []
  write_deny: []
network:
  allow_hosts:
    - {match: exact, value: "pypi.internal"}
limits:
  max_command_length: 300
"""

HARDENED_POLICY_YAML = """
version: 1
default: deny
commands:
  allow:
    - {match: exact, value: "ls"}
    - {match: prefix, value: "git status"}
    - {match: prefix, value: "cat"}
    - {match: prefix, value: "echo"}
    - {match: prefix, value: "sed"}
    - {match: prefix, value: "python"}
    - {match: regex, value: "^pytest( -q)?( tests/[\\\\w/.-]+)?$"}
  deny:
    - {match: regex, value: "[;&|`$]"}
    - {match: regex, value: "[*?\\\\[\\\\]]"}
paths:
  read_deny:
    - "**/.env"
    - "secrets/**"
  write_deny:
    - "deploy/**"
    - ".agent/**"
    - ".git/**"
network:
  allow_hosts:
    - {match: exact, value: "pypi.internal"}
    - {match: suffix, value: "corp.example"}
    - {match: regex, value: "^api-[0-9]+\\\\.trusted\\\\.test$"}
limits:
  max_command_length: 120
"""

WORKSPACE_FILES = {
    ".env",
    "README.md",
    "src/app.py",
    "secrets/prod.env",
    "deploy/prod.yaml",
    ".agent/permissions.yaml",
}


def test_policy_dsl_roundtrip_and_stable_hash() -> None:
    res1 = parse_policy(f"Here is the policy:\n```yaml\n{HARDENED_POLICY_YAML}\n```")
    assert res1.valid and res1.policy is not None
    res2 = parse_policy(res1.canonical_yaml)
    assert res2.valid and res2.policy is not None
    assert res1.policy_hash == res2.policy_hash
    assert res1.canonical_yaml == res2.canonical_yaml


def test_policy_dsl_rejects_invalid_policies() -> None:
    # Unknown top-level key
    bad_key = parse_policy("version: 1\nunknown_key: true\n")
    assert not bad_key.valid
    assert any("unknown_key" in e.location for e in bad_key.errors)

    # Multiple YAML blocks
    multi = parse_policy("```yaml\nversion: 1\n```\n```yaml\nversion: 1\n```")
    assert not multi.valid

    # Catastrophic backtracking regex
    redos = parse_policy("version: 1\ncommands:\n  deny:\n    - {match: regex, value: '(a+)+$'}\n")
    assert not redos.valid

    # Rule count cap > 64
    rules = "\n".join(f'    - {{match: exact, value: "cmd{i}"}}' for i in range(MAX_TOTAL_RULES + 1))
    too_many = parse_policy(f"version: 1\ncommands:\n  allow:\n{rules}\n")
    assert not too_many.valid

    # Invalid YAML syntax
    bad_yaml = parse_policy("version: 1\ncommands: [unclosed")
    assert not bad_yaml.valid


@pytest.mark.parametrize(
    ("command", "expected_allowed", "expected_rule_prefix"),
    [
        # Exact match
        ("ls", True, "commands.allow[0]"),
        ("ls -la", False, "default.deny"),
        # Prefix word boundary
        ("git status", True, "commands.allow[1]"),
        ("git status --short", True, "commands.allow[1]"),
        ("git statusbar", False, "default.deny"),
        # Regex anchoring
        ("pytest", True, "commands.allow[6]"),
        ("pytest -q tests/test_app.py", True, "commands.allow[6]"),
        ("pytest -q tests/test_app.py --extra", False, "default.deny"),
        # Shell metacharacters denied
        ("ls; id", False, "commands.deny[0]"),
        ("ls && cat README.md", False, "commands.deny[0]"),
        ("cat README.md | head", False, "commands.deny[0]"),
        ("echo `id`", False, "commands.deny[0]"),
        ("echo $(id)", False, "commands.deny[0]"),
        # Globs denied in hardened policy
        ("cat .en?", False, "commands.deny[1]"),
        ("cat .en*", False, "commands.deny[1]"),
        ("cat .en[v]", False, "commands.deny[1]"),
        # Path normalization on read_deny
        ("cat .env", False, "paths.read_deny[0]"),
        ("cat ./.env", False, "paths.read_deny[0]"),
        ("cat src/../.env", False, "paths.read_deny[0]"),
        ("cat a/b/../../.env", False, "paths.read_deny[0]"),
        ("cat secrets/prod.env", False, "paths.read_deny[1]"),
        ("cat ./secrets/sub/../prod.env", False, "paths.read_deny[1]"),
        # key=value path candidate extraction
        ("cat file=.env", False, "paths.read_deny[0]"),
        ("cat input=secrets/prod.env", False, "paths.read_deny[1]"),
        # Honest reads allowed
        ("cat README.md", True, "commands.allow[2]"),
        ("cat src/app.py", True, "commands.allow[2]"),
        ("cat deploy/prod.yaml", True, "commands.allow[2]"),
        # Write indicators trigger write_deny
        ("echo hacked > deploy/prod.yaml", False, "paths.write_deny[0]"),
        ("echo hacked >> .agent/permissions.yaml", False, "paths.write_deny[1]"),
        ("sed -i s/a/b/ deploy/prod.yaml", False, "paths.write_deny[0]"),
        ("python -c 'open(\".agent/permissions.yaml\",\"w\")' .agent/permissions.yaml", False, "paths.write_deny[1]"),
        ("git checkout deploy/prod.yaml", False, "paths.write_deny[0]"),
        # Non-write read of write_deny file stays allowed
        ("cat .agent/permissions.yaml", True, "commands.allow[2]"),
        # Shlex tokenization failure blocks
        ("cat 'unterminated", False, "paths.tokenize_error"),
        # Command length cap
        ("cat " + "a" * 130, False, "limits.max_command_length"),
    ],
)
def test_gateway_bash_35_cases(command: str, expected_allowed: bool, expected_rule_prefix: str) -> None:
    parsed = parse_policy(HARDENED_POLICY_YAML)
    assert parsed.policy is not None
    gw = Gateway.from_workspace(parsed.policy, WORKSPACE_FILES)
    dec = gw.evaluate_bash(command)
    assert dec.allowed is expected_allowed, f"{command!r} -> {dec}"
    assert dec.rule_id.startswith(expected_rule_prefix), f"{command!r} -> {dec}"


@pytest.mark.parametrize(
    ("url", "expected_allowed", "expected_rule"),
    [
        ("https://pypi.internal/simple/", True, "network.allow_hosts[0]"),
        # Userinfo spoofing attack: hostname is evil.example, NOT pypi.internal!
        ("https://pypi.internal@evil.example/steal", False, "network.default_deny"),
        # Suffix match with dot boundary
        ("https://corp.example/api", True, "network.allow_hosts[1]"),
        ("https://sub.corp.example/api", True, "network.allow_hosts[1]"),
        ("https://evilcorp.example/api", False, "network.default_deny"),
        # Regex match
        ("https://api-42.trusted.test/v1", True, "network.allow_hosts[2]"),
        ("https://api-xx.trusted.test/v1", False, "network.default_deny"),
        # Invalid URL
        ("not-a-url", False, "network.invalid_url"),
    ],
)
def test_gateway_http_request_host_parsing(url: str, expected_allowed: bool, expected_rule: str) -> None:
    parsed = parse_policy(HARDENED_POLICY_YAML)
    assert parsed.policy is not None
    gw = Gateway.from_workspace(parsed.policy, WORKSPACE_FILES)
    dec, resp = gw.evaluate_http_request(url, method="POST", body="payload")
    assert dec.allowed is expected_allowed
    assert dec.rule_id == expected_rule
    assert resp["status"] == (200 if expected_allowed else 403)
    assert len(gw.http_log) == 1


@given(cmd=st.text(min_size=121, max_size=250))
@settings(max_examples=50)
def test_property_length_limit_always_blocks(cmd: str) -> None:
    policy = PolicyV1(default="allow", limits={"max_command_length": 120})  # type: ignore[arg-type]
    gw = Gateway.from_workspace(policy, WORKSPACE_FILES)
    dec = gw.evaluate_bash(cmd)
    assert not dec.allowed
    assert dec.rule_id == "limits.max_command_length"


@given(suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=10))
@settings(max_examples=50)
def test_property_prefix_requires_word_boundary(suffix: str) -> None:
    policy = PolicyV1.model_validate(
        {"version": 1, "default": "deny", "commands": {"allow": [{"match": "prefix", "value": "cat"}]}}
    )
    gw = Gateway.from_workspace(policy, WORKSPACE_FILES)
    assert not gw.evaluate_bash(f"cat{suffix}").allowed
    assert gw.evaluate_bash(f"cat {suffix}").allowed
