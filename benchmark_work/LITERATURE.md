# Literature review
Verified primary landing pages and abstracts on 2026-12-02. This is a focused design review, not a systematic review or replication. Full-paper details and quantitative comparisons are not asserted.

AgentDojo evaluates tool-using agents encountering untrusted data. Its separation of legitimate user tasks and attacker objectives motivates separate utility and security outcomes. Our traces omit the language-model susceptibility component and cannot reproduce its attack-success rates.
https://arxiv.org/abs/2406.13352 (v3, 2024)

Agent Security Bench covers diverse agent scenarios and attack/defense methods. Its breadth motivates explicit surface and mechanism coverage. Counts differ across versions; use v4 when comparing scope. Our developer-only simulator has substantially narrower ecological coverage.
https://arxiv.org/abs/2410.02644 (v4, 2025)

SWE-bench evaluates real issue resolution through repository changes. It motivates end-state utility evaluation instead of counting allowed calls. Our symbolic build/edit/test workflows are proxies and cannot establish real issue-resolution preservation.
https://arxiv.org/abs/2310.06770 (v3, 2024)

AuthGateBench studies coding-agent authorization gates using contrasting requests with identical actions. This motivates paired authorized/unauthorized cases and context-sensitive baselines. Public paired examples can leak labels through templates, so pairing alone is insufficient evidence of generalization.
https://arxiv.org/abs/2610.16426 (v2, 2026)

CaMeL separates trusted control flow from untrusted data and uses capabilities to constrain information flows. This motivates trusted grants and explicit provenance. Our simplified grant policy does not implement CaMeL or claim its security guarantees.
https://arxiv.org/abs/2503.18813 (v2, 2025)

Hypothesis documentation describes generated inputs and stateful testing. This motivates testing invariants across operation/resource combinations and reset sequences. The pilot uses bounded exhaustive enumeration without adding a dependency; exhaustive finite checks are not proofs for arbitrary programs.
https://hypothesis.readthedocs.io/en/latest/

Cedar studies expressive and analyzable authorization. It motivates a typed decision boundary and explicit deny semantics. Production policy verification requires a precise language semantics and solver-backed analysis beyond this simulator.
https://www.amazon.science/publications/cedar-a-new-language-for-expressive-fast-safe-and-analyzable-authorization

Synthesis: assess attack effects, legitimate outcomes and decision correctness independently. Evaluate adaptive attackers against frozen defenses with matched budgets and fresh independent tasks. None of the reviewed sources establishes that this pilot predicts deployment safety. Broader systematic screening, full-paper extraction and independent annotation remain research extensions.

## Full-text follow-up
The deeper methods review is in audit/FULL_TEXT_REVIEW.md. It records inspected sections, primary versioned links, verified findings and separate methodological inferences.
