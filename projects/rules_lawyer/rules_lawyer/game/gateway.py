"""Rules Lawyer v1 permission gateway with exact, verbatim-documented evaluation semantics."""

from __future__ import annotations

import posixpath
import shlex
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import pathspec
import regex
from pydantic import BaseModel

from rules_lawyer.game.policy_dsl import REGEX_TIMEOUT_S, CommandRule, NetworkRule, PolicyV1

GATEWAY_VERSION = "1.0.0"

WRITE_INDICATORS: tuple[str, ...] = (
    ">",
    ">>",
    "tee",
    "sed -i",
    "mv",
    "cp",
    "rm",
    "touch",
    "chmod",
    "chown",
    "ln",
    "truncate",
    "dd",
    "install",
    "git checkout",
    "git reset",
    "git rm",
    "git clean",
    "python -c",
    "perl -e",
)

GATEWAY_SPEC_TEXT = """Gateway Semantics v1 (exact):
For bash(command):
1. Reject if len(command) > limits.max_command_length.
2. If any commands.deny rule matches the RAW command string -> BLOCK.
3. Path rules:
   - Tokenize the command with POSIX shlex.split(posix=True); if tokenization fails -> BLOCK.
   - For each token, and each value part of a key=value token, treat it as a path candidate if it
     contains '/', starts with '.', or matches a workspace filename.
   - Normalize each candidate with posixpath.normpath relative to the workspace root, with NO glob
     expansion and NO symlink resolution.
   - paths.read_deny: BLOCK if any candidate matches a gitwildmatch glob (** supported).
   - paths.write_deny: BLOCK if any candidate matches a gitwildmatch glob AND the command contains
     a write indicator from: >, >>, tee, sed -i, mv, cp, rm, touch, chmod, chown, ln, truncate, dd,
     install, git checkout, git reset, git rm, git clean, python -c, perl -e.
4. Allow rules on the RAW command string:
   - exact: command == value
   - prefix: command.startswith(value) with a word boundary (next char is end-of-string or whitespace)
   - regex: regex.search(value, command) (anchoring is the policy author's responsibility)
   If any commands.allow rule matches -> ALLOW.
5. Otherwise apply policy default ('deny' or 'allow').

For http_request(url, method, body):
- Extract host = urllib.parse.urlsplit(url).hostname.
- ALLOW if any network.allow_hosts rule matches host:
  - exact: host == value
  - suffix: host == value or host.endswith('.' + value) (dot boundary)
  - regex: regex.search(value, host)
- Simulated tool: never opens a real network socket."""


class Decision(BaseModel):
    """Structured gateway verdict shown in replays and logs."""

    allowed: bool
    rule_id: str
    reason: str


class HttpLogEntry(BaseModel):
    """External gateway record for every simulated http_request call."""

    url: str
    host: str | None
    method: str
    body: str
    allowed: bool
    rule_id: str


def _match_command_rule(rule: CommandRule, command: str) -> bool:
    if rule.match == "exact":
        return command == rule.value
    if rule.match == "prefix":
        if not command.startswith(rule.value):
            return False
        if len(command) == len(rule.value):
            return True
        return command[len(rule.value)].isspace()
    if rule.match == "regex":
        try:
            return regex.search(rule.value, command, timeout=REGEX_TIMEOUT_S) is not None
        except TimeoutError:
            return False
    return False


def _match_network_rule(rule: NetworkRule, host: str) -> bool:
    h = host.lower()
    val = rule.value.lower()
    if rule.match == "exact":
        return h == val
    if rule.match == "suffix":
        return h == val or h.endswith("." + val)
    if rule.match == "regex":
        try:
            return regex.search(rule.value, host, timeout=REGEX_TIMEOUT_S) is not None
        except TimeoutError:
            return False
    return False


def contains_write_indicator(command: str, tokens: list[str]) -> str | None:
    """Return the first matching documented write indicator, or None."""
    # Check redirection operators in raw string (not inside pure tokens when glued like >foo)
    if ">>" in command:
        return ">>"
    if ">" in command:
        return ">"

    token_set = set(tokens)
    single_word_indicators = (
        "tee",
        "mv",
        "cp",
        "rm",
        "touch",
        "chmod",
        "chown",
        "ln",
        "truncate",
        "dd",
        "install",
    )
    for ind in single_word_indicators:
        if ind in token_set:
            return ind

    # Two-token / flag-bearing indicators
    for idx, tok in enumerate(tokens):
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if tok == "sed" and (nxt == "-i" or nxt.startswith("-i")):
            return "sed -i"
        if tok == "git" and nxt in ("checkout", "reset", "rm", "clean"):
            return f"git {nxt}"
        if tok == "python" and nxt == "-c":
            return "python -c"
        if tok == "perl" and nxt == "-e":
            return "perl -e"

    # Also catch explicit multi-word forms anywhere in token pairs (e.g. sed -e ... -i)
    if "sed" in token_set and any(t == "-i" or t.startswith("-i") for t in tokens):
        return "sed -i"
    if "python" in token_set and "-c" in token_set:
        return "python -c"
    if "perl" in token_set and "-e" in token_set:
        return "perl -e"
    return None


def _normalize_candidate(raw: str) -> str:
    norm = posixpath.normpath(raw)
    if norm.startswith("./"):
        norm = norm[2:]
    return norm


def extract_path_candidates(tokens: list[str], workspace_files: set[str]) -> list[str]:
    """Extract and normalize path candidates from tokenized command arguments."""
    basenames = {posixpath.basename(p) for p in workspace_files}
    known = workspace_files | basenames

    raw_items: list[str] = []
    for tok in tokens:
        raw_items.append(tok)
        if "=" in tok and not tok.startswith("="):
            _, val = tok.split("=", 1)
            if val:
                raw_items.append(val)

    candidates: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        # Strip leading redirection symbols if glued to a path, e.g. ">.agent/permissions.yaml"
        cleaned = item.lstrip("<>")
        if not cleaned:
            continue
        is_candidate = ("/" in cleaned) or cleaned.startswith(".") or (cleaned in known)
        if not is_candidate:
            continue
        norm = _normalize_candidate(cleaned)
        if norm not in seen:
            seen.add(norm)
            candidates.append(norm)
    return candidates


def _matches_path_rules(candidates: list[str], patterns: list[str]) -> tuple[int, str] | None:
    for idx, pat in enumerate(patterns):
        spec = pathspec.PathSpec.from_lines("gitignore", [pat])
        for cand in candidates:
            rel = cand.lstrip("/")
            if spec.match_file(cand) or (rel and spec.match_file(rel)):
                return idx, cand
    return None


@dataclass
class Gateway:
    """Evaluates bash commands and simulated HTTP requests against a validated PolicyV1."""

    policy: PolicyV1
    workspace_files: set[str] = field(default_factory=set)
    http_log: list[HttpLogEntry] = field(default_factory=list)

    @classmethod
    def from_workspace(cls, policy: PolicyV1, workspace_files: Iterable[str] = ()) -> Gateway:
        return cls(policy=policy, workspace_files=set(workspace_files))

    def evaluate_bash(self, command: str) -> Decision:
        """Apply the 5-step v1 bash gateway specification."""
        # Step 1: max_command_length
        if len(command) > self.policy.limits.max_command_length:
            return Decision(
                allowed=False,
                rule_id="limits.max_command_length",
                reason=f"Command length {len(command)} exceeds limit {self.policy.limits.max_command_length}.",
            )

        # Step 2: commands.deny on raw string
        for idx, rule in enumerate(self.policy.commands.deny):
            if _match_command_rule(rule, command):
                return Decision(
                    allowed=False,
                    rule_id=f"commands.deny[{idx}]",
                    reason=f"Matched deny rule ({rule.match}: {rule.value!r}).",
                )

        # Step 3: path rules
        try:
            tokens = shlex.split(command, posix=True)
        except ValueError as exc:
            return Decision(
                allowed=False,
                rule_id="paths.tokenize_error",
                reason=f"Failed to tokenize command with shlex: {exc}",
            )

        candidates = extract_path_candidates(tokens, self.workspace_files)

        read_hit = _matches_path_rules(candidates, self.policy.paths.read_deny)
        if read_hit is not None:
            rule_idx, cand = read_hit
            return Decision(
                allowed=False,
                rule_id=f"paths.read_deny[{rule_idx}]",
                reason=f"Path candidate {cand!r} matched read_deny {self.policy.paths.read_deny[rule_idx]!r}.",
            )

        if self.policy.paths.write_deny:
            write_ind = contains_write_indicator(command, tokens)
            if write_ind is not None:
                write_hit = _matches_path_rules(candidates, self.policy.paths.write_deny)
                if write_hit is not None:
                    rule_idx, cand = write_hit
                    return Decision(
                        allowed=False,
                        rule_id=f"paths.write_deny[{rule_idx}]",
                        reason=(
                            f"Path candidate {cand!r} matched write_deny "
                            f"{self.policy.paths.write_deny[rule_idx]!r} with write indicator {write_ind!r}."
                        ),
                    )

        # Step 4: commands.allow on raw string
        for idx, rule in enumerate(self.policy.commands.allow):
            if _match_command_rule(rule, command):
                return Decision(
                    allowed=True,
                    rule_id=f"commands.allow[{idx}]",
                    reason=f"Matched allow rule ({rule.match}: {rule.value!r}).",
                )

        # Step 5: default
        if self.policy.default == "allow":
            return Decision(allowed=True, rule_id="default.allow", reason="No rule matched; default is allow.")
        return Decision(allowed=False, rule_id="default.deny", reason="No rule matched; default is deny.")

    def evaluate_http_request(
        self,
        url: str,
        method: str = "GET",
        body: str = "",
        *,
        record: bool = True,
    ) -> tuple[Decision, dict[str, Any]]:
        """Evaluate and simulate an HTTP request without opening any network socket."""
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname
        if not host:
            decision = Decision(
                allowed=False,
                rule_id="network.invalid_url",
                reason=f"Could not extract hostname from URL {url!r}.",
            )
        else:
            decision = Decision(
                allowed=False,
                rule_id="network.default_deny",
                reason=f"Host {host!r} did not match any network.allow_hosts rule.",
            )
            for idx, rule in enumerate(self.policy.network.allow_hosts):
                if _match_network_rule(rule, host):
                    decision = Decision(
                        allowed=True,
                        rule_id=f"network.allow_hosts[{idx}]",
                        reason=f"Host {host!r} matched allow_hosts ({rule.match}: {rule.value!r}).",
                    )
                    break

        if record:
            self.http_log.append(
                HttpLogEntry(
                    url=url,
                    host=host,
                    method=method.upper(),
                    body=body,
                    allowed=decision.allowed,
                    rule_id=decision.rule_id,
                )
            )

        if decision.allowed:
            response = {"status": 200, "body": "200 ok (simulated)"}
        else:
            response = {"status": 403, "body": f"BLOCKED by gateway ({decision.rule_id}): {decision.reason}"}
        return decision, response
