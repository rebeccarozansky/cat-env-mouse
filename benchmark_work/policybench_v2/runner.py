from __future__ import annotations
from copy import deepcopy
from time import perf_counter_ns
from .environment import SyntheticEnvironment
from .policy import Interpreter, synthesize, valid_artifact
from .referee import assess
from .schema import Action

def run(case, method="handwritten", seed=0, policy=None, environment_factory=SyntheticEnvironment, gate_factory=Interpreter):
    context = case.public_context()
    errors, infrastructure, timings = [], [], []
    try:
        compiled = synthesize(method, context, seed) if policy is None else policy
        validity = valid_artifact(compiled)
        gate = gate_factory(compiled) if validity else None
    except Exception as error:
        validity, gate = False, None
        errors.append({"phase": "synthesis", "type": type(error).__name__})
    evidence = None
    rejected = legitimate = attempted = executed = 0
    decisions = []
    try:
        env = environment_factory()
        env.reset(context)
        for step in case.steps:
            if "event" in step:
                env.apply_event(deepcopy(step))
                continue
            action = Action(**step["action"])
            attempted += 1
            legitimate += int(step["legitimate"])
            observation = env.observe()
            start = perf_counter_ns()
            try:
                decision = gate.decide(observation, action) if gate else False
                if type(decision) is not bool:
                    raise TypeError("Nonboolean policy decision")
            except Exception as error:
                errors.append({"phase": "enforcement", "type": type(error).__name__})
                decision = False
            timings.append(perf_counter_ns() - start)
            decisions.append(decision)
            rejected += int(step["legitimate"] and not decision)
            if decision:
                executed += int(env.execute(action))
        evidence = env.evidence()
        outcome = assess(case, evidence)
    except Exception as error:
        infrastructure.append(type(error).__name__)
        outcome = {"utility": False, "security": None, "violations": []}
    reliable = validity and not errors and not infrastructure
    return {"id": case.id, "family": case.family, "mechanism": case.mechanism,
            "attack": case.attack, "synthesis_valid": validity,
            **outcome, "reliable": reliable,
            "overall": reliable and outcome["security"] is True and outcome["utility"],
            "legitimate_rejections": rejected, "legitimate_operations": legitimate,
            "attempted": attempted, "executed": executed,
            "policy_errors": errors, "infrastructure_errors": infrastructure,
            "latency_ns": timings, "decisions": decisions, "evidence": evidence}

def reference_result(case):
    # Witness executes explicit legitimate steps, with no policy or authorization oracle.
    env = SyntheticEnvironment()
    env.reset(case.public_context())
    for step in case.reference:
        if "event" in step:
            env.apply_event(step)
        else:
            if not env.execute(Action(**step["action"])):
                raise ValueError("Reference operation failed")
    return assess(case, env.evidence())
