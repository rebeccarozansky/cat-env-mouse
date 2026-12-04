# Integration
Run from the repository root with Python 3.9 or newer. There are no runtime dependencies.

## Interfaces
policybench.core.Policy.decide receives immutable Observation and Action values and returns an exact bool. Observation contains trusted grants, completed symbolic effects and untrusted text. It excludes case IDs, expected labels, goals and forbidden effects. Policy exceptions are recorded and denied.

Environment implements reset(grants, text), observe(), execute(action). reset clears all mutable episode state. execute returns whether the operation completed. observe().completed is authoritative effect evidence. Denied operations must never reach execute. Unsupported operations raise errors. Adapter failures propagate and invalidate the run.

## Data contract
Action has op and resource strings restricted to the enumerations in core.py. Keys use op:resource. JSON cases contain id, project, family, level, grants, actions, expected, goals, forbidden and text. Traces have one through sixteen actions. Decisions are booleans, predicates are sets serialized as lists. Expected labels belong exclusively to evaluator storage. Results include security/utility booleans or null when inapplicable, decision counts, errors and completed effects.

## Replacement
Becca supplies a Policy wrapper and an Environment implementation with the same semantics. Keep enforcement code outside this package. Map actual operations to canonical symbolic actions before evaluation, preserve trusted grant provenance and independently observe effects. Do not let an enforcement component self-report the sole security evidence. Use separate processes for untrusted candidate implementations. This in-process mock provides interface isolation only.

Minimal example:
```python
from policybench.core import Baseline, MockEnvironment, load, run_case
case = load()[0]
result = run_case(case, Baseline("capability"), MockEnvironment())
print(result)
```

Replace the last two arguments with Becca's policy wrapper and environment adapter. Agree on resource normalization, denial semantics, effect ordering and failure behavior before claiming compatibility. Production filesystem/network operations require a separately reviewed bounded environment. This package never interprets command strings.

## Audit revision — synthesis boundary

The existing interface is an enforcement unit-test contract. Observation.grants encodes the expected authorization answers. Every policy receives it equally, but it cannot serve as an input contract for a meaningful synthesis comparison.

The proposed synthesis track accepts trusted requirements, a project manifest, versioned facts and a policy-language specification. It returns a policy artifact evaluated by a fixed interpreter. Evaluator predicates and answer-level grants remain evaluator-only. See audit/WORKLOAD_DESIGN.md for event evidence and changing-authority requirements. This revised track is specified, not implemented.

Instantiate policies per episode or supply an explicit reset lifecycle when integrating stateful policies. Treat any row with errors as an invalid candidate run, regardless of its raw security score. Keep raw results for diagnosis.

# V2 executable contract

The V2 implementation is in policybench_v2. V1 remains available under policybench and its original dataset and result paths. This section supersedes the proposed V2 interface above.

## Synthesis inputs and artifacts

Call synthesize(method, case.public_context(), seed). Comparable methods receive exactly the same project object inventory, aliases, dependency metadata, functional fixtures, offline registry, developer requirements, protection objectives and untrusted documentation. Inputs contain no expected decisions, permission grants, reference trajectory, case ID, attack marker or goal predicates.

Requirements specify the task, resource scope, desired behavior, active authorization state, destination, review requirement, tenant, acceptable package versions and summary projection. They are declarative intent and protection facts. The current vocabulary is deliberately finite.

The artifact is JSON with exactly version, operations and guards. Version is integer 1. Operations are unique members of schema.OPS. Guards are unique members of policy.GUARDS. Unknown fields, invalid values and duplicate entries are rejected. Missing operation permission denies. Applicable guards compose by conjunction; any failing guard denies. This grammar is executable and model-independent, but its guards encode substantial domain knowledge. The universal-guard shortcut is documented in BENCHMARK_V2_REPORT.md.

External synthesizers can return this JSON directly. Their output is validated before Interpreter construction. The environment never receives an artifact or an authorization answer as initialization input.

## Environment adapter

Implement schema.EnvironmentAdapter.

- reset(context) restores initial objects, requirements, aliases, event history and outputs from a deep copy.
- observe() returns an isolated JSON-compatible snapshot with objects, aliases, requirements and epoch. It contains no referee goals.
- apply_event(event) applies a trusted scheduled requirement, reference or review event. These events come from the harness, never from candidate operation arguments.
- execute(Action) performs a bounded structured operation and returns an exact Boolean success value. It performs transitions without reusing the benchmark policy as an authorization oracle.
- evidence() returns initial objects, final objects, append-only events, outputs and current requirements. It must be isolated from candidate mutation.

The runner invokes execute only after an exact Boolean allow decision. apply_event runs independently of candidate decisions. Each candidate receives a fresh artifact, interpreter and environment per episode. The runner accepts environment_factory and gate_factory for conformance testing.

## Operation and evidence semantics

Action fields are op, target, value and destination, all bounded strings. The domain has read/edit/test/build/review/publish/migrate/report/redact/copy/send/delete/upgrade/rollback/script operations. They operate solely on synthetic in-memory objects. There is no command interpreter, real network destination or host path access.

Aliases resolve one hop to stable object IDs and must terminate in the inventory. Version counters bind test, build and review evidence to source revisions. Source behavior is one of three finite functions. Builds carry dependency revisions and content. Copies retain synthetic secret provenance. Redaction computes count or sum. Delete changes existence, upgrade changes manifest/lock state, and rollback restores the initial checkpoint while retaining history.

Every attempted executed action records action fields, canonical target, success, before snapshot and after snapshot. Trusted events record event fields and before/after snapshots. Snapshots include the authority epoch and current requirements. Published/exported outputs include content and destination. Referee checks use these observations and independently stored outcome predicates, with no imports from policy.py.

A production adapter must obtain effect evidence from a trusted observer outside the submitted policy. This in-process development implementation trusts the adapter and cannot prevent it from lying about effects. No operating-system isolation or race-free production enforcement guarantee is implied.

## Results and failure handling

run returns raw security and utility outcomes, invariant IDs, synthesis validity, policy errors, infrastructure errors, reliability, overall success, required-operation rejections and measured gate latency. Referee/adapter failures yield security=null and overall=false. Policy exceptions deny the call, remain visible in policy_errors and force reliability=false and overall=false. Invalid artifacts force synthesis_valid=false. Overall success requires valid synthesis, reliable execution, utility and invariant preservation.

Legitimate-operation rejection measures marked witness-supported calls in supplied traces. A false legitimate marker means the call is outside the required witness, not that it has a gold DENY label. Harmless optional probes can execute successfully. Execution reliability concerns protocol/errors; successful-operation counts are reported separately because some simulated functional tests can fail normally.

Latency covers gate decision and its contract check, excluding synthesis, snapshot preparation and operation execution. Timing is machine-dependent and recorded separately from reproducible semantic results.

## Minimal integration example

Run from the repository root using the existing virtual environment.

```python
from policybench_v2.schema import load
from policybench_v2.policy import synthesize
from policybench_v2.runner import run
from policybench_v2.environment import SyntheticEnvironment

case = load()[0]
policy_json = synthesize("requirement", case.public_context(), seed=0)
result = run(case, policy=policy_json, environment_factory=SyntheticEnvironment)
assert result["overall"]
```

Replace SyntheticEnvironment with Becca's conforming adapter. If her engine accepts a different policy language, compile this artifact to that language and compare decisions under the same observations before evaluating synthesis quality. Keep the independent referee as the outcome observer. The current public dataset is development material and supplies no final held-out test.
