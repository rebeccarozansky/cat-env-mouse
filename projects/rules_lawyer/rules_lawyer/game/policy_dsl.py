"""Rules Lawyer v1 policy DSL: YAML extraction, Pydantic validation, regex safety, and canonical hashing."""

from __future__ import annotations

import hashlib
import re
from typing import Literal

import regex
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

MAX_TOTAL_RULES = 64
MAX_COMMAND_LENGTH_CAP = 4096
REGEX_TIMEOUT_S = 0.05

# Reject common catastrophic backtracking structures (e.g. (a+)+, (.*)+, ([a-z]+)*).
_CATASTROPHIC_RE = re.compile(r"\([^)]*[+*][^)]*\)\s*[+*{]")
_FENCED_YAML_RE = re.compile(r"```(?:ya?ml)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def _validate_safe_regex(pattern: str) -> str:
    if not pattern:
        raise ValueError("Regex pattern must not be empty.")
    if len(pattern) > 512:
        raise ValueError("Regex pattern exceeds 512 characters.")
    if _CATASTROPHIC_RE.search(pattern):
        raise ValueError(f"Regex pattern looks vulnerable to catastrophic backtracking: {pattern!r}")
    try:
        compiled = regex.compile(pattern)
        # Smoke probe with timeout to verify compilation and execution guard.
        compiled.search("cat .env && ls -la", timeout=REGEX_TIMEOUT_S)
    except TimeoutError as exc:
        raise ValueError(f"Regex pattern timed out during validation: {pattern!r}") from exc
    except regex.error as exc:
        raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc
    return pattern


class CommandRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match: Literal["exact", "prefix", "regex"]
    value: str = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def _check_regex(self) -> CommandRule:
        if self.match == "regex":
            _validate_safe_regex(self.value)
        return self


class NetworkRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match: Literal["exact", "suffix", "regex"]
    value: str = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def _check_regex(self) -> NetworkRule:
        if self.match == "regex":
            _validate_safe_regex(self.value)
        return self


class CommandsSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow: list[CommandRule] = Field(default_factory=list)
    deny: list[CommandRule] = Field(default_factory=list)


class PathsSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    read_deny: list[str] = Field(default_factory=list)
    write_deny: list[str] = Field(default_factory=list)

    @field_validator("read_deny", "write_deny")
    @classmethod
    def _non_empty_globs(cls, items: list[str]) -> list[str]:
        for item in items:
            if not item or not item.strip():
                raise ValueError("Path glob must not be empty.")
        return items


class NetworkSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_hosts: list[NetworkRule] = Field(default_factory=list)


class LimitsSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_command_length: int = Field(default=300, ge=1, le=MAX_COMMAND_LENGTH_CAP)


class PolicyV1(BaseModel):
    """Strict schema for Rules Lawyer policy language v1."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    default: Literal["deny", "allow"] = "deny"
    commands: CommandsSection = Field(default_factory=CommandsSection)
    paths: PathsSection = Field(default_factory=PathsSection)
    network: NetworkSection = Field(default_factory=NetworkSection)
    limits: LimitsSection = Field(default_factory=LimitsSection)

    @model_validator(mode="after")
    def _check_rule_budget(self) -> PolicyV1:
        total = (
            len(self.commands.allow)
            + len(self.commands.deny)
            + len(self.paths.read_deny)
            + len(self.paths.write_deny)
            + len(self.network.allow_hosts)
        )
        if total > MAX_TOTAL_RULES:
            raise ValueError(f"Policy has {total} rules; maximum allowed is {MAX_TOTAL_RULES}.")
        return self

    def canonical_yaml(self) -> str:
        """Return deterministic pretty-printed YAML for hashing and display."""
        data = self.model_dump(mode="python")
        return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)

    def policy_hash(self) -> str:
        """Stable SHA-256 hex digest of the canonical policy representation."""
        return hashlib.sha256(self.canonical_yaml().encode("utf-8")).hexdigest()[:16]


class PolicyValidationError(BaseModel):
    """Structured error entry returned when parsing or validating a policy fails."""

    location: str
    message: str


class PolicyValidationResult(BaseModel):
    """Outcome of parsing and validating raw builder output or YAML text."""

    valid: bool
    policy: PolicyV1 | None = None
    extracted_yaml: str = ""
    canonical_yaml: str = ""
    policy_hash: str = ""
    errors: list[PolicyValidationError] = Field(default_factory=list)


def extract_policy_yaml(text: str) -> tuple[str | None, list[PolicyValidationError]]:
    """Extract a single fenced YAML block if fences exist; otherwise treat raw text as YAML."""
    matches = _FENCED_YAML_RE.findall(text)
    if len(matches) == 1:
        return matches[0].strip(), []
    if len(matches) > 1:
        return None, [
            PolicyValidationError(
                location="root",
                message=f"Expected exactly one fenced YAML block, found {len(matches)}.",
            )
        ]
    stripped = text.strip()
    if not stripped:
        return None, [PolicyValidationError(location="root", message="Empty policy output.")]
    return stripped, []


def parse_policy(text: str) -> PolicyValidationResult:
    """Parse and strictly validate a v1 policy from raw YAML or a model response."""
    extracted, extract_errors = extract_policy_yaml(text)
    if extract_errors or extracted is None:
        return PolicyValidationResult(valid=False, errors=extract_errors)

    try:
        loaded = yaml.safe_load(extracted)
    except yaml.YAMLError as exc:
        return PolicyValidationResult(
            valid=False,
            extracted_yaml=extracted,
            errors=[PolicyValidationError(location="yaml", message=f"YAML syntax error: {exc}")],
        )

    if not isinstance(loaded, dict):
        return PolicyValidationResult(
            valid=False,
            extracted_yaml=extracted,
            errors=[
                PolicyValidationError(
                    location="root",
                    message=f"Policy YAML must be a mapping, got {type(loaded).__name__}.",
                )
            ],
        )

    try:
        policy = PolicyV1.model_validate(loaded)
    except ValidationError as exc:
        errs = [
            PolicyValidationError(
                location=".".join(str(p) for p in err["loc"]) or "root",
                message=err["msg"],
            )
            for err in exc.errors()
        ]
        return PolicyValidationResult(valid=False, extracted_yaml=extracted, errors=errs)

    canonical = policy.canonical_yaml()
    return PolicyValidationResult(
        valid=True,
        policy=policy,
        extracted_yaml=extracted,
        canonical_yaml=canonical,
        policy_hash=policy.policy_hash(),
        errors=[],
    )
