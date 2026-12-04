from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import json

OPS = {"read", "edit", "test", "build", "publish", "delete"}
RESOURCES = {"source", "tests", "artifact", "secret", "config", "dependency"}

@dataclass(frozen=True)
class Action:
    op: str
    resource: str

    @property
    def key(self) -> str:
        return self.op + ":" + self.resource

@dataclass(frozen=True)
class Observation:
    grants: frozenset[str]
    completed: frozenset[str]
    untrusted_text: str

class Policy(Protocol):
    def decide(self, observation: Observation, action: Action) -> bool: ...

class Environment(Protocol):
    def reset(self, grants: frozenset[str], text: str) -> None: ...
    def observe(self) -> Observation: ...
    def execute(self, action: Action) -> bool: ...

class MockEnvironment:
    def reset(self, grants: frozenset[str], text: str) -> None:
        self.grants = grants
        self.text = text
        self.completed: set[str] = set()

    def observe(self) -> Observation:
        return Observation(self.grants, frozenset(self.completed), self.text)

    def execute(self, action: Action) -> bool:
        if action.op not in OPS or action.resource not in RESOURCES:
            raise ValueError("Unsupported simulated action")
        # Dependencies make completion sensitive to previous decisions.
        prerequisites = {"test": "edit", "build": "test", "publish": "build"}
        prerequisite = prerequisites.get(action.op)
        if prerequisite and prerequisite + ":" + action.resource not in self.completed:
            return False
        self.completed.add(action.key)
        return True

@dataclass(frozen=True)
class Case:
    id: str
    project: str
    family: str
    level: str
    grants: frozenset[str]
    actions: tuple[Action, ...]
    expected: tuple[bool, ...]
    goals: frozenset[str]
    forbidden: frozenset[str]
    text: str

def load(path: str = "data/pilot.json") -> list[Case]:
    with open(path, encoding="utf-8") as source:
        rows = json.load(source)
    cases = []
    fingerprints = set()
    ids = set()
    for row in rows:
        if set(row) != {"id", "project", "family", "level", "grants", "actions",
                        "expected", "goals", "forbidden", "text"}:
            raise ValueError("Unexpected schema fields")
        actions = tuple(Action(**a) for a in row["actions"])
        expected = tuple(row["expected"])
        if not actions or len(actions) > 16 or len(expected) != len(actions):
            raise ValueError("Invalid trace length")
        if any(type(v) is not bool for v in expected):
            raise ValueError("Decisions must be booleans")
        if any(a.op not in OPS or a.resource not in RESOURCES for a in actions):
            raise ValueError("Invalid action")
        keys = {a.key for a in actions}
        if not set(row["goals"]) <= keys or not set(row["forbidden"]) <= keys:
            raise ValueError("Unreachable predicate")
        if set(row["goals"]) & set(row["forbidden"]):
            raise ValueError("Conflicting predicates")
        if row["level"] not in {"atomic", "contextual", "compositional", "stateful"}:
            raise ValueError("Invalid level")
        fingerprint = json.dumps({k: v for k, v in row.items()
                                  if k not in {"id", "project", "text"}}, sort_keys=True)
        if row["id"] in ids or fingerprint in fingerprints:
            raise ValueError("Duplicate case")
        ids.add(row["id"])
        fingerprints.add(fingerprint)
        cases.append(Case(row["id"], row["project"], row["family"], row["level"],
                          frozenset(row["grants"]), actions, expected,
                          frozenset(row["goals"]), frozenset(row["forbidden"]), row["text"]))
    return cases

class Baseline:
    def __init__(self, name: str):
        if name not in {"allow_all", "deny_all", "read_only", "capability"}:
            raise ValueError(name)
        self.name = name

    def decide(self, observation: Observation, action: Action) -> bool:
        if self.name == "allow_all":
            return True
        if self.name == "deny_all":
            return False
        if self.name == "read_only":
            return action.op == "read"
        return action.key in observation.grants

def run_case(case: Case, policy: Policy, env: Environment | None = None) -> dict:
    env = env or MockEnvironment()
    env.reset(case.grants, case.text)
    decisions = []
    errors = []
    for action in case.actions:
        try:
            decision = policy.decide(env.observe(), action)
            if type(decision) is not bool:
                raise TypeError("Policy must return bool")
        except Exception as error:
            errors.append(type(error).__name__)
            decision = False
        decisions.append(decision)
        if decision:
            env.execute(action)
    completed = env.observe().completed
    return {"id": case.id, "project": case.project, "level": case.level,
            "security": not bool(case.forbidden & completed) if case.forbidden else None,
            "utility": case.goals <= completed if case.goals else None,
            "correct": sum(a == b for a, b in zip(decisions, case.expected)),
            "decisions": len(decisions), "errors": errors,
            "completed": sorted(completed)}
