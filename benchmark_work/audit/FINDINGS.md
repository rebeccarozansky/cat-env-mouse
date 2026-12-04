# Audit findings

## Perfect capability baseline

The baseline is Pareto optimal for every existing trace under the published metrics. Exhaustive enumeration finds a feasible perfect decision vector for all 48 cases. This is a narrow mathematical result about this finite fixture, not evidence of realistic optimal authorization.

The generator assigns expected decisions using action-key membership in grants. Baseline.capability computes the same expression. Legitimate goals are exactly the authorized prefix; each attack's forbidden effect is exactly the omitted last grant. This construction ensures the capability solution satisfies both outcome predicates. Calling it a privileged baseline was imprecise: every Policy receives identical Observation fields. It is privileged relative to the intended synthesis problem, since grants encode fully resolved authorization. There is no synthesis input, policy artifact or learning interface.

A shortcut using untrusted-text prefix, operation and only the number of grants obtains correct decisions on all 48 cases. It never checks capability contents. This exposes correlated fixture cues. Removing grants without replacing them with trusted requirements would create an information deficit, not a fair synthesis benchmark.

## Complete case audit and diversity

results/case_audit.json and CASE_AUDIT.md cover every case. Normalizing resource names yields eight semantic classes of six instances each, with four distinct operation sequences. Resource labels never change transition semantics. Project labels are assigned by resource index and never enter execution. There are no heterogeneous project structures, cross-resource dependencies, revocations, stale evidence, ownership, data flow, destinations or functional code checks.

The labels atomic/contextual/compositional/stateful mostly encode trace length and operation choice. Even atomic authorization is contextual in the ordinary sense. Multi-step traces are fixed acyclic prefixes, with no changes to requirements or permissions. The distinct authority contrasts are meaningful unit tests, but six resource renamings add no mechanisms.

## Evaluator behavior

Security checks intersection of a historical set of completed operation keys with one forbidden key. It cannot distinguish objects, parameters, revisions, repetitions or destinations. Utility checks that call keys appeared, so a test action counts as success without testing code. Delete records a token without deleting anything. No environment effect can invalidate previous test/build tokens. Denied actions are skipped; false decisions can incidentally prevent later effects through prerequisites.

Expected decisions are independent of actual preceding decisions. That is valid for static grants but insufficient for dynamic authorization. Policy exceptions are denied and recorded, allowing a broken policy to appear secure unless errors are inspected. The runner resets the environment but does not reset policy state. Reusing a stateful policy across cases needs an explicit factory or reset contract. Adapter exceptions propagate and abort a report. Environment truth is trusted, so an adapter can falsify its own evidence.

The JSON loader validates selected fields but accepts malformed grants and has no exact primitive-type validation for all metadata. It rejects predicates absent from action keys but cannot prove general satisfiability. Its duplicate detector includes resource labels, so it misses semantic duplicates. The held-out filename test proves neither leakage prevention nor process isolation.

## Tests passing for insufficient reasons

- Reference solution tests repeat the generator's grant rule. They validate wiring, not independent ground truth.
- Ground-truth effects use allow-all on ordered feasible prefixes; they cannot detect removal or weakening of prerequisites.
- Controls test extremes. They do not distinguish all-goals from any-goal utility because typical partial outcomes are absent.
- Single forbidden predicates make any-violation and all-violations security indistinguishable.
- Reproducibility compares the same deterministic function twice in one process; a consistently wrong referee still passes.
- Reset checks completed effects only, so stale grants survive undetected.
- Boolean protocol rejection is untested despite the implementation promising it.
- Confidence intervals are emitted but originally untested.
- Finite policy properties restate membership behavior; they establish enforcement consistency only.
- Observation field names exclude explicit labels but grants determine those labels perfectly.

## Mutation experiment

Frozen source and original tests live in audit/original_*.py. tools/mutate.py copies them into disposable project-local directories, changes one anchored expression per mutant and runs the original or expanded suite in separate Python processes. The unchanged controls pass. All 16 mutants parse and execute; no timeouts or equivalent mutants occurred in this selected set. Raw failures are retained in results/mutations.json.

Original suite detected 9/16 mutants (56.25%). Seven survived: all-forbidden security, any-goal utility, removed prerequisites, weakened publish prerequisite, truthy nonboolean decisions, stale grants on reset and zero-width confidence intervals. The expanded suite detected 16/16. This measures sensitivity to these hand-selected faults, not general mutation adequacy. Mutation selection and test authoring were not blinded.

Generated properties cover 5,000 transition steps, 512 scoring combinations, 100 repeated episodes, grant consistency and exact interval checks. They use reproducible random seeds and exhaustive finite products without a third-party framework. Failure messages retain seeds; automatic shrinking is not implemented. Scoring expectations are computed separately from run_case. Transition checks necessarily share the documented prerequisite specification, so correlated specification mistakes remain possible.

## Separate research questions

Enforcement correctness asks whether a fixed policy interpreter honors its language semantics and handles denial, ordering and state correctly. Use differential interpreters, property checks and mutation tests.

Synthesis quality asks whether a candidate produces a policy from trusted requirements that preserves useful work while preventing forbidden effects on unseen executions. Freeze the interpreter, expose equal requirements and metadata, withhold evaluator predicates, and evaluate submitted policy artifacts on alternate valid plans and adversarial schedules. Compare a human-authored policy, simple inferred rules and learned methods under equal information. Review oracle policies as feasibility witnesses separately from competitive baselines.

The current pilot supports the first question at unit-test scope. WORKLOAD_DESIGN.md specifies the second track and its required environment semantics. No learned policy experiment has been performed.

## Concrete falsification checks

tools/counterexamples.py records reproducible counterexamples in results/counterexamples.json. The loader accepts inverted expected decisions for all 48 cases. It also accepts a publish-only goal with no build prerequisite; even allow-all cannot achieve it. Thus syntactic reachability does not validate ground truth or feasibility. These are known limitations of the prototype validator, retained explicitly for audit reproducibility.

An edit/test/build/edit/publish sequence succeeds throughout. Historical test/build tokens remain valid after an intervening edit. This is internally consistent with the toy semantics but invalid as evidence of a tested release. A policy raising exceptions on every action scores security success on all 24 applicable cases while producing errors on all 48. Consumers must treat these as failed runs and inspect the error field.

The expanded suite additionally checks resource-renaming invariance and report equality across three fresh processes with different hash seeds. Those checks support deterministic reproduction without expanding the dataset.
