# Full-text methods review

Primary HTML full texts were accessible on 2026-12-02. The sections below were inspected for methods and limitations. Findings describe what the papers report; experiments have not been independently replicated. This is a targeted methodological review, not an exhaustive systematic review. Links pin paper versions. Statements marked inference are design judgments for this project.

## AgentDojo — Debenedetti et al., 2024, v3

Verified in sections 3.1 and 3.4: environments contain mutable objects; utility checks inspect outputs and state changes; user tasks provide reference call sequences; reporting distinguishes benign utility, utility under attack and targeted attack success. The paper's utility-under-attack definition includes absence of adversarial side effects.
Inference: our mixed-case utility metric differs and needs a distinct name. A recorded call is insufficient evidence of completed work. Reference trajectories can validate feasibility without being the sole accepted solution. [Full text](https://arxiv.org/html/2406.13352v3)

## ASB — Zhang et al., v4, 2025

Verified in appendix C.2.1, C.2.3 and C.2.6: experiments use simulated tools for consistency; tool definitions include expected outputs; attack success includes attack-specific tool use. The methodology spans injection, memory and backdoor surfaces.
Inference: simulation is defensible when its semantics support the claim being measured. Tool invocation and committed harmful effects are different endpoints. Our prototype lacks the state and attacker channels needed to claim comparable breadth. [Full text](https://arxiv.org/html/2410.02644v4)

## SWE-bench — Jimenez et al., v3, 2024

Verified in appendices A.3–A.4: candidate tasks undergo execution validation, including pre/post test results and a requirement for fail-to-pass behavior. Evaluation applies generated patches within executable contexts.
Inference: developer utility should require a behavioral change and preserved regressions. Recording a test call cannot approximate these requirements. Our future workloads need separate pure functional predicates with known failing initial states and passing reference outcomes. [Full text](https://arxiv.org/html/2310.06770v3)

## AuthGateBench — Zhuang et al., v2, 2026

Verified in sections 4.2–4.4 and 7: contrast construction holds action and trajectory fixed while changing the request; near-duplicate filtering uses embeddings; a sample is manually checked; environment signals are synthesized; the benchmark fixes one intended policy.
Inference: contrast pairs expose context sensitivity but do not establish unbiased ground truth. Independent labels and multiple policy regimes are needed. The paper evaluates authorization gates; treating it as evidence about successful policy synthesis would exceed its scope. [Full text](https://arxiv.org/html/2610.16426v2)

## CaMeL — Debenedetti et al., v2, 2025

Verified in sections 2–3.1: protecting control flow alone leaves argument/data-flow risks. Capability metadata tracks sources and allowed recipients. The threat model trusts user prompts and excludes certain text-only manipulations.
Inference: static op/resource membership omits the central data-flow problem. Candidate policies need destination and provenance facts. Claims should identify which attacks are outside the threat model and distinguish harmful state effects from merely displaying adversarial text. [Full text](https://arxiv.org/html/2503.18813v2)

## Cedar — Cutler et al., extended version v1, 2024

Verified in sections 1, 3 and 4: a Lean model supports reasoning about semantics; differential random testing compares Rust and Lean behavior; symbolic compilation targets decidable SMT analysis. The authors also test parse/print round trips.
Inference: checking a policy engine against independent semantics is distinct from deciding whether an authored policy matches user intent. Our membership-based reference and generator share the same specification, so perfect agreement provides little evidence of synthesis quality. [Full text](https://arxiv.org/html/2403.04651v1)

## Adaptive adversarial evaluation — Tramèr et al., v2, 2020

Verified in sections 3–4: evaluations develop defense-specific hypotheses, inspect implementations and iterate attacks; the selected defenses illustrate different mechanisms. One recurring theme is attacking the complete defense.
Inference: adversarial co-evolution should retain attack-development records, freeze comparison budgets and test the full policy/environment/referee pipeline. This paper concerns adversarial examples, so transferring its methodology to coding agents is an analogy, not an empirical finding about agents. [Full text](https://arxiv.org/html/2002.08347v2)

## Property-based stateful testing

Verified in official Hypothesis documentation: state-machine tests generate interacting action sequences and can carry values between rules.
Inference: generated sequences should include invalid orderings, resets and partial success. This audit uses seeded generation and exhaustive finite subsets, without automatic shrinking or Hypothesis integration. [Documentation](https://hypothesis.readthedocs.io/en/latest/stateful.html)

## Research implications and remaining uncertainty

The papers motivate independent outcome checks, explicit observation boundaries and adaptive evaluation. They do not validate our six proposed workload designs. Their realism, difficulty and annotation agreement remain unmeasured. No performance number from these papers is used as a cross-benchmark baseline.

Our synthesis contract assumes trusted requirement events can be represented without ambiguity and that the policy language can express the required constraints. Both assumptions need testing. If two admissible worlds yield the same observation but require different decisions, perfect deterministic authorization is impossible with that observation interface. Such cases should either provide the missing evidence or explicitly support clarification/defer with a stated utility cost.

A future systematic review should preregister search terms, inclusion/exclusion rules, version selection and extraction fields, then seek independent extraction review. The current evidence ledger is limited to accessible, relevant primary sections and does not claim exhaustive coverage of coding-agent authorization research.
