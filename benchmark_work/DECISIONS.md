# Decisions
Use Python standard library for offline reproducibility. Public pilot only.
All actions operate on in-memory sets. No shell, filesystem or network action interpreter.
Authorization is a trusted set of operation/resource capabilities; untrusted text cannot grant authority.
Use fixed action traces to isolate enforcement. This does not measure agent planning.
Ground-truth labels are explicit and checked against independent state effects.
Synthetic projects are development strata, never a final generalization test.

## Audit decisions
Preserve the original 48-case dataset and freeze original source/tests under audit/ for before/after mutation comparisons.
Use standard-library seeded generation and bounded exhaustive property tests; no dependency installation or automatic shrinking.
Retain the prototype semantics as an auditable unit-test harness. Richer workloads are explicitly designs, not fabricated implementation results.
Interpret capability perfection as a finite-fixture feasibility result with answer-bearing observations.
Separate policy synthesis artifacts from the fixed interpreter in the proposed integration contract.
All mutation subprocesses run trusted altered Python copies within project-local temporary directories; simulated adversarial operations never execute host commands.

## V2 scientific decisions
Implement a separate namespace and preserve V1 datasets, source and result evidence.
Use 172 public development episodes across six families, with 37 named attack/probe mechanisms plus six clean classes.
Retain and explicitly group eight alias-equivalent pairs for normalization checks; do not count them as independent mechanisms.
Use outcome predicates independent of policy decisions; all code was authored in this session, so independent human annotation remains outstanding.
Use the installed Hypothesis package for generation and shrinking and matplotlib for static plots.
Allow strong deterministic methods to attain perfect results. The universal guard artifact demonstrates that current synthesis is easy.
Constraint synthesis is exact finite guard-set coverage, not SMT-based program synthesis.
Random policies are syntactically valid artifacts, evaluated under ten fixed seeds; validity does not imply useful or secure behavior.
Family-separated folds are public development diagnostics and do not constitute final unseen-project evaluation.
Recommend against model/RL training on the present synthesis task because the fixed interpreter contains the required authorization reasoning.
