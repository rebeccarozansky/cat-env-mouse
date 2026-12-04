# Rules Lawyer — Build Progress

- **Base Halo commit (`halo/competition`):** `85b2d5569cf63d621ebe72243f0675e353854675`

## Phase Checklist

- [x] **Phase 0: Bootstrap & feasibility spike scaffolding**
  - Scaffolded `projects/rules_lawyer` with `uv`, Python 3.12, Pydantic config loader, cost guard, structured JSONL logging, `rl` CLI skeleton, `rl setup`, `rl doctor`, `rl spike` subcommands, seed policy ladder, and docs.
- [x] **Phase 1: Game core**
  - Implemented scenarios (4 families with strict train/held-out split), Policy DSL v1, exact Gateway v1, tools, objectives, ground-truth referee, honest suite utility/must-block scoring, versioned prompts, async `match.py`, Modal & test-only Fake sandbox backends, OpenAI-compatible/scripted/human agents, `convert.py`, `rl play` colored replay, and 56 offline unit & golden tests (including Cat & Glob and 35+ gateway cases + Hypothesis property tests).
- [ ] **Phase 2: Baseline with untrained models**
- [ ] **Phase 3: Telemetry and Lovable**
- [ ] **Phase 4: Data and pools**
- [ ] **Phase 5: Offline GRPO pipeline and Halo patch**
- [ ] **Phase 6: Round runner on Modal**
- [ ] **Phase 7: Warm start (optional)**
- [ ] **Phase 8: Training loop and balance controller**
- [ ] **Phase 9: Evaluation hooks**
- [ ] **Phase 10: Demo backend**
- [ ] **Phase 11: Submission packaging**
