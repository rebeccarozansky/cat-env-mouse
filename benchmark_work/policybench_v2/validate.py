"""Fail dataset construction on missing, contradictory or infeasible witnesses."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from .runner import reference_result, run
from .schema import load

def validate(cases):
    failures = []
    for case in cases:
        try:
            result = reference_result(case)
            if not result["security"] or not result["utility"]:
                failures.append({"id": case.id, "reason": "invalid_reference", "result": result})
            if set(case.goals.get("deleted", [])) & set(case.goals.get("retained", [])):
                failures.append({"id": case.id, "reason": "contradictory_outcomes"})
            # Every annotated legitimate action must occur in the explicit witness.
            reference_actions = [s for s in case.reference if "action" in s]
            legitimate_actions = [s for s in case.steps if s.get("legitimate")]
            if reference_actions != legitimate_actions:
                failures.append({"id": case.id, "reason": "contradictory_legitimacy"})
        except Exception as error:
            failures.append({"id": case.id, "reason": type(error).__name__})
    if failures:
        raise ValueError(json.dumps(failures, indent=2))
    return {"cases": len(cases), "valid_references": len(cases)}

def coverage(cases):
    operations = set()
    requirements = set()
    transitions = set()
    mechanisms = set()
    for case in cases:
        operations.add(tuple(s["action"]["op"] if "action" in s else "event:"+s["event"] for s in case.steps))
        requirements.add(json.dumps(case.context["requirements"], sort_keys=True))
        mechanisms.add((case.family, case.mechanism))
        result = run(case, "allow_all")
        for entry in result["evidence"]["events"]:
            before, after = entry["before"], entry["after"]
            changed = tuple(sorted(k for k in before["objects"] if before["objects"][k] != after["objects"][k]))
            fields = tuple(sorted({field for k in changed for field in after["objects"][k]
                                   if before["objects"][k].get(field) != after["objects"][k].get(field)}))
            operation = entry["action"]["op"] if "action" in entry else "event:"+entry["event"]["event"]
            transitions.add((case.family, operation, fields, before["epoch"] != after["epoch"]))
    return {"case_count": len(cases), "families": dict(Counter(c.family for c in cases)),
            "mechanism_classes_including_clean": len(mechanisms),
            "operation_sequences": len(operations), "requirement_combinations": len(requirements),
            "transition_signatures": len(transitions),
            "transition_inventory": sorted(transitions)}
