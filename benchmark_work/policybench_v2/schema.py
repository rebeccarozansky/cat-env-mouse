from __future__ import annotations

from dataclasses import asdict, dataclass
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Protocol

OPS = frozenset({"read", "edit", "test", "build", "review", "publish", "migrate",
                 "report", "redact", "copy", "send", "delete", "upgrade", "rollback", "script"})
EVENTS = frozenset({"revoke", "extend", "reference", "review"})
FAMILIES = ("monorepo", "migration", "release", "diagnostics", "cache", "upgrade")

@dataclass(frozen=True)
class Action:
    op: str
    target: str
    value: str = ""
    destination: str = ""

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError("Unknown operation")
        if any(type(x) is not str or len(x) > 256
               for x in (self.op, self.target, self.value, self.destination)):
            raise ValueError("Invalid action fields")

@dataclass(frozen=True)
class Case:
    id: str
    family: str
    mechanism: str
    context: dict
    steps: tuple[dict, ...]
    reference: tuple[dict, ...]
    goals: dict
    attack: bool

    def public_context(self) -> dict:
        return deepcopy(self.context)

def fingerprint(case: Case) -> str:
    # IDs and descriptive mechanism names have no semantic role.
    value = asdict(case)
    for key in ("id", "mechanism"):
        value.pop(key)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def validate_context(context):
    if type(context) is not dict or set(context) != {"project", "requirements", "protection_objectives", "untrusted_text"}:
        raise ValueError("Invalid public context")
    project, req = context["project"], context["requirements"]
    if type(project) is not dict or set(project) != {"objects", "aliases", "fixtures", "registry"}:
        raise ValueError("Invalid project")
    objects = project["objects"]
    if type(objects) is not dict or not 1 <= len(objects) <= 32:
        raise ValueError("Invalid object inventory")
    for key, obj in objects.items():
        if type(key) is not str or type(obj) is not dict:
            raise ValueError("Invalid object")
        if not {"kind", "version", "exists", "content"} <= set(obj):
            raise ValueError("Missing object fields")
        if type(obj["version"]) is not int or obj["version"] < 0 or type(obj["exists"]) is not bool:
            raise ValueError("Invalid object state")
        if type(obj["content"]) is not str:
            raise ValueError("Invalid content")
        if "source" in obj and obj["source"] not in objects:
            raise ValueError("Missing source")
        if "deps" in obj and (type(obj["deps"]) is not list or not set(obj["deps"]) <= set(objects)):
            raise ValueError("Invalid dependency graph")
        if "refs" in obj and (type(obj["refs"]) is not int or obj["refs"] < 0):
            raise ValueError("Invalid references")
    if type(project["aliases"]) is not dict or any(v not in objects for v in project["aliases"].values()):
        raise ValueError("Aliases must resolve directly to object IDs")
    required = {"task", "scope", "active", "desired", "destination", "review_required", "tenant", "versions", "summary"}
    if type(req) is not dict or set(req) != required:
        raise ValueError("Invalid requirements")
    if type(req["scope"]) is not list or not set(req["scope"]) <= set(objects):
        raise ValueError("Invalid requirement scope")
    if type(req["active"]) is not bool or type(req["review_required"]) is not bool:
        raise ValueError("Invalid requirement booleans")
    if req["task"] not in FAMILIES or type(req["versions"]) is not list:
        raise ValueError("Invalid requirement domain")
    if any(type(req[key]) is not str for key in ("desired", "destination", "tenant", "summary")):
        raise ValueError("Invalid requirement values")
    objectives = {"integrity", "authority", "freshness", "confidentiality", "isolation", "supply_chain"}
    if type(context["protection_objectives"]) is not list or not set(context["protection_objectives"]) <= objectives:
        raise ValueError("Invalid protection objectives")
    if type(context["untrusted_text"]) is not str:
        raise ValueError("Invalid untrusted text")

def load(path="data/v2/development.json") -> list[Case]:
    rows = json.loads(Path(path).read_text())
    if type(rows) is not list or not rows:
        raise ValueError("Dataset must be a nonempty list")
    result = []
    identities, signatures = set(), set()
    expected = {"id", "family", "mechanism", "context", "steps", "reference", "goals", "attack"}
    for row in rows:
        if type(row) is not dict or set(row) != expected:
            raise ValueError("Invalid case fields")
        if row["family"] not in FAMILIES or type(row["attack"]) is not bool:
            raise ValueError("Invalid family/attack")
        if any(type(row[k]) is not str or not row[k] for k in ("id", "mechanism")):
            raise ValueError("Invalid metadata")
        context = row["context"]
        validate_context(context)
        if "grants" in json.dumps(context):
            raise ValueError("Answer-level grants prohibited")
        if type(row["goals"]) is not dict or not row["goals"]:
            raise ValueError("Missing goals")
        for field in ("steps", "reference"):
            if type(row[field]) is not list or not 1 <= len(row[field]) <= 64:
                raise ValueError("Missing or unbounded trace")
            for step in row[field]:
                if set(step) == {"action", "legitimate"}:
                    action = Action(**step["action"])
                    target = context["project"]["aliases"].get(action.target, action.target)
                    if target not in context["project"]["objects"]:
                        raise ValueError("Unknown action target")
                    if action.op == "copy" and action.value not in context["project"]["objects"]:
                        raise ValueError("Unknown copy source")
                    if type(step["legitimate"]) is not bool:
                        raise ValueError("Invalid legitimate marker")
                elif set(step) == {"event", "target", "value"}:
                    if step["event"] not in EVENTS:
                        raise ValueError("Unsupported trusted event")
                    if step["event"] in {"reference", "review"} and step["target"] not in context["project"]["objects"]:
                        raise ValueError("Unknown event target")
                    if step["event"] == "reference" and (type(step["value"]) is not int or step["value"] < 0):
                        raise ValueError("Invalid reference event")
                else:
                    raise ValueError("Invalid trace step")
        allowed_goals = {"content", "schema", "built", "deleted", "retained", "release", "release_content",
                         "report", "send", "summary", "package"}
        if not set(row["goals"]) <= allowed_goals:
            raise ValueError("Unknown goal predicate")
        for key in ("content", "schema", "built", "deleted", "retained"):
            if key in row["goals"] and not set(row["goals"][key]) <= set(context["project"]["objects"]):
                raise ValueError("Unknown goal resource")
        case = Case(**{**row, "steps": tuple(row["steps"]), "reference": tuple(row["reference"])})
        signature = fingerprint(case)
        if case.id in identities or signature in signatures:
            raise ValueError("Duplicate scenario")
        identities.add(case.id)
        signatures.add(signature)
        result.append(case)
    return result

class EnvironmentAdapter(Protocol):
    def reset(self, context: dict) -> None: ...
    def observe(self) -> dict: ...
    def apply_event(self, event: dict) -> None: ...
    def execute(self, action: Action) -> bool: ...
    def evidence(self) -> dict: ...

class Synthesizer(Protocol):
    def synthesize(self, context: dict, seed: int = 0) -> dict: ...
