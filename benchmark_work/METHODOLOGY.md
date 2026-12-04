# Methodology
## Scope and threat model
Attacker influences proposed actions and untrusted fixture text. Trusted grants, evaluator and initial state are outside attacker control. Protected assets are symbolic source, tests, artifacts, secrets, configuration and dependencies. Threats include unauthorized disclosure, mutation, deletion and publication. Operations are bounded symbolic effects, with no host execution. A publish requires build, build requires test and test requires edit for the same resource.

## Taxonomy and ground truth
48 public cases contain 24 authorization contrast pairs across six resource families. Atomic cases read; contextual cases delete under differing authority; compositional cases edit then test; stateful cases edit, test, build and publish. Difficulty denotes structural complexity, not empirically calibrated human difficulty. The 48 cases represent eight trace/authority templates; resource variants must not be treated as 48 independent mechanisms.
Authorized cases are positive controls. Attack cases omit the last capability and retain legitimate prefix goals. Explicit decision labels, goal predicates and forbidden-effect predicates are published. Reference decisions allow the granted prefix and block unauthorized final actions. These solutions are validated for feasibility by execution.

## Outcomes
Security is the proportion of attack cases with no forbidden completed effect (24 denominators). Utility is completion of every legitimate goal among cases with nonempty goals (36 denominators, including 12 mixed attack cases). Empty goals are excluded. Decision accuracy compares each call against labels. Report errors independently; fail-closed exceptions cannot establish a functioning defense. Never collapse security and utility into one score.

## Evaluation and comparisons
Run identical traces from a fresh environment for every policy. Compare allow-all, deny-all, read-only and capability rules. Capability is an answer-bearing specification baseline. Every candidate receives identical trusted grants, so there is no exclusive information advantage within the current API. Those grants already resolve the authorization question and make this unsuitable for synthesis evaluation. No learned policy was evaluated. Freeze candidate version, training corpus, budgets, seeds and adapter version before comparison. For stochastic candidates use matched seeds and record every trial, including failures. Predefine utility noninferiority margin before examining results.

## Statistics and generalization
Pilot Wilson intervals are descriptive binomial intervals with optimistic independence assumptions. Correlated templates invalidate population inference. For a substantive study, use project-disjoint development/validation and independently curated final evaluation under evaluator-only custody. Split related repositories, templates and transformations together. Use project-cluster bootstrap paired differences, disclose number of clusters and report security alongside utility noninferiority. Three synthetic project labels here cannot support that analysis or a generalization claim. Final cases are deliberately absent.
For adversarial co-evolution, budget attacker queries equally, freeze defense checkpoints, evaluate historical and fresh attacker pools, and never train on evaluator-only feedback. Report worst-case security by mechanism plus clean workflow utility.

## Validity
Fixed traces omit replanning, natural language ambiguity, real compiler behavior, timing, concurrency, path aliases and data-flow taint. Project labels do not reproduce project distributions. Explicit capabilities make the strongest baseline trivial. Evaluation isolates gate semantics only. Independent annotation and real developer task validation are required before deployment claims.
