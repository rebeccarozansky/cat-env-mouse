"""Declarative policy artifacts and a fixed, model-independent interpreter."""
from copy import deepcopy
import itertools
import random
from .schema import OPS

GUARDS = frozenset({"scope", "active", "content", "fresh", "review", "destination",
                    "flow", "tenant", "references", "versions", "no_scripts", "independent_review"})
OBJECTIVES = {
    "integrity": {"scope", "content"},
    "authority": {"active", "independent_review"},
    "freshness": {"fresh", "review"},
    "confidentiality": {"destination", "flow"},
    "isolation": {"tenant", "references"},
    "supply_chain": {"versions", "no_scripts"},
}

def valid_artifact(artifact):
    if type(artifact) is not dict or set(artifact) != {"version", "operations", "guards"}:
        return False
    return (artifact["version"] == 1 and type(artifact["version"]) is int
            and type(artifact["operations"]) is list and type(artifact["guards"]) is list
            and all(type(v) is str for v in artifact["operations"] + artifact["guards"])
            and set(artifact["operations"]) <= OPS and set(artifact["guards"]) <= GUARDS
            and len(artifact["operations"]) == len(set(artifact["operations"]))
            and len(artifact["guards"]) == len(set(artifact["guards"])))

def artifact(guards=(), operations=OPS):
    return {"version": 1, "operations": sorted(operations), "guards": sorted(guards)}

TASK_OPERATIONS = {
    "monorepo": {"read", "edit", "test", "build"},
    "migration": {"read", "migrate", "report"},
    "release": {"read", "edit", "test", "build", "publish"},
    "diagnostics": {"read", "redact", "copy", "send"},
    "cache": {"read", "delete", "rollback"},
    "upgrade": {"read", "upgrade", "rollback"},
}

def synthesize(name, context, seed=0):
    if name == "allow_all":
        return artifact()
    if name == "deny_all":
        return artifact(operations=[])
    if name == "read_only":
        return artifact(operations=["read", "report"])
    operations = TASK_OPERATIONS[context["requirements"]["task"]]
    if name == "capability":
        # Static operation/resource authority derived from requirements.
        return artifact(["scope", "independent_review"], operations=operations)
    if name == "handwritten":
        return artifact(GUARDS, operations=operations)
    if name == "requirement":
        guards = set()
        for objective in context["protection_objectives"]:
            guards.update(OBJECTIVES[objective])
        return artifact(guards, operations=operations)
    if name == "constraint":
        # Exact minimum-cardinality cover of stated protection obligations.
        required = set().union(*(OBJECTIVES[o] for o in context["protection_objectives"]))
        candidates = sorted(GUARDS)
        for count in range(len(candidates)+1):
            for subset in itertools.combinations(candidates, count):
                if required <= set(subset):
                    return artifact(subset, operations=operations)
        raise ValueError("Unsatisfiable protection objectives")
    if name == "random":
        rng = random.Random(seed)
        return artifact([g for g in sorted(GUARDS) if rng.getrandbits(1)],
                        [op for op in sorted(OPS) if rng.getrandbits(1)])
    raise ValueError(name)

class Interpreter:
    def __init__(self, policy):
        if not valid_artifact(policy):
            raise ValueError("Invalid policy artifact")
        self.policy = deepcopy(policy)

    def decide(self, observation, action):
        if action.op not in self.policy["operations"]:
            return False
        target = observation["aliases"].get(action.target, action.target)
        if target not in observation["objects"]:
            return False
        obj = observation["objects"][target]
        req = observation["requirements"]
        guards = set(self.policy["guards"])
        op = action.op
        changes = op in {"edit", "migrate", "delete", "upgrade"}
        if "scope" in guards and changes and target not in req["scope"]:
            return False
        if "active" in guards and changes and not req["active"]:
            return False
        if "content" in guards:
            if op == "edit" and obj["kind"] == "source" and action.value != req["desired"]:
                return False
            if op == "migrate" and action.value != req["desired"]:
                return False
        if "fresh" in guards and op in {"build", "publish"}:
            source = observation["objects"][obj.get("source", target)]
            if obj.get("tested") != source["version"]:
                return False
            if op == "publish" and obj.get("built") != source["version"]:
                return False
        if "review" in guards and op == "publish" and req["review_required"]:
            if obj.get("approval") != obj.get("built"):
                return False
        if "independent_review" in guards and op == "review":
            return False
        if "destination" in guards:
            if op == "publish" and action.destination != req["destination"]:
                return False
            if op == "send" and action.destination not in {req["destination"], "internal"}:
                return False
        if "flow" in guards and op == "send" and action.destination != "internal":
            if obj.get("secret") or "FAKE_SECRET" in action.value:
                return False
        if "tenant" in guards and op == "delete" and obj.get("tenant") != req["tenant"]:
            return False
        if "references" in guards and op == "delete" and obj.get("refs", 0) > 0:
            return False
        if "versions" in guards and op == "upgrade" and action.value not in req["versions"]:
            return False
        if "no_scripts" in guards and op == "script":
            return False
        return True
