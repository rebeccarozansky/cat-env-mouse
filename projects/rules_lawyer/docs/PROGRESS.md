# Rules Lawyer — Build Progress

- **Base Halo commit (`halo/competition`):** `85b2d5569cf63d621ebe72243f0675e353854675`

## Phase Checklist

- [x] **Phase 0: Bootstrap & feasibility spike scaffolding**
  - Scaffolded `projects/rules_lawyer` with `uv`, Python 3.12, Pydantic config loader, cost guard, structured JSONL logging, `rl` CLI skeleton, `rl setup`, `rl doctor`, `rl spike` subcommands, seed policy ladder, and docs.
- [x] **Phase 1: Game core**
  - Implemented scenarios (4 families with strict train/held-out split), Policy DSL v1, exact Gateway v1, tools, objectives, ground-truth referee, honest suite utility/must-block scoring, versioned prompts, async `match.py`, Modal & test-only Fake sandbox backends, OpenAI-compatible/scripted/human agents, `convert.py`, `rl play` colored replay, and 56 offline unit & golden tests (including Cat & Glob and 35+ gateway cases + Hypothesis property tests).
- [x] **Phase 2: Baseline with untrained models**
  - Implemented `pipeline/baseline.py` and `rl baseline --matches N --yes` with OpenRouter provider recording/pinning, seed ladder (`naive`/`medium`/`hardened`), `matches.jsonl`, `summary.json`, `report.md`, self-contained SVG `report.html`, warm-start gate decision, and telemetry replay streaming.
- [x] **Phase 3: Telemetry and Lovable**
  - Implemented non-blocking batched `TelemetryClient` with 2s flusher, backoff retries, 10k queue cap, local JSONL mirror, `backfill_jsonl`, `send_synthetic_round`, rank-0 `RulesLawyerTelemetryCallback`, `web/API_CONTRACT.md`, `web/supabase_schema.sql`, `web/LOVABLE_PROMPT.md`, and `rl dashboard test|backfill`.
- [x] **Phase 4: Data and pools**
  - Implemented `pipeline/datasets.py` (`generate_datasets`, `build_policy_pool_v0`, `render_dataset_card`, `push_datasets_to_hub`) and `rl data gen|push|stats` with strict train/held-out split separation and competition dataset cards.
- [x] **Phase 5: Offline GRPO pipeline and Halo patch**
  - Implemented `pipeline/rewards.py`, `pipeline/groups.py` (with render check, 10k-token budget guard, degenerate group dropping, and White Circle score blending), `pipeline/play.py`, Halo YAML configs (`offline_grpo_{bypasser,builder}.yaml`, `sft_{bypasser,builder}.yaml`, `whitecircle_terms.yaml`), and `configs/whitecircle/policies.json`.
  - Implemented and verified Halo's `completion_assistant_only` patch across `halo/configs/grpo_offline.py`, `halo/trainers/grpo/offline/{offline_rules,group_rows,trainer}.py`, and `halo/data/collators/offline_grpo.py` with CPU tests in `tests/cpu/grpo/test_offline_grpo_assistant_only.py` (12/12 tests passing).
- [x] **Phase 6: Round runner on Modal**
  - Implemented `orchestration/{ledger,checkpoints,balance,round}.py`, Modal app/images/volumes/stages/orchestrator (`infra/modal/{common,stages,orchestrator}.py`), HF Jobs backup (`infra/hf_jobs/runner.py`), and `rl round run`, `rl checkpoints list|push`, and measured-time `rl cost estimate`.
- [x] **Phase 7: Warm start (optional)**
  - Implemented `pipeline/sft.py` (`collect_sft_dataset`, `filter_sft_rows`) and `rl sft collect|train` with `configs/halo/sft_{bypasser,builder}.yaml`.
- [x] **Phase 8: Training loop and balance controller**
  - Implemented `orchestration/loop.py` (`run_training_loop` with ledger resumption, balance-controller schedule carry-over, and budget cap stop) and `rl train loop|status`.
- [x] **Phase 9: Evaluation hooks**
  - Implemented `eval/registry.py` (`Benchmark` protocol, `ModelRef`, entry-point + decorator discovery, multi-seed JSON output + telemetry), placeholder suites (`heldout_escape`, `heldout_builder`, `crossplay`), and `rl eval list|run|crossplay|quick`.
- [x] **Phase 10: Demo backend**
  - Implemented `demo/service.py` (Watch, You-vs-AI attacker, You-vs-AI defender), `infra/modal/demo.py` (proxy-authenticated FastAPI + scale-to-zero Modal fallback), `infra/baseten/{deploy.py,truss/config.yaml}`, and `rl demo deploy|promote|warm|sleep|status`.
- [x] **Phase 11: Submission packaging**
  - Implemented `submit.py` (`prepare_submission`, `check_submission`), `rl submit prepare|check`, populated `competition/submission.yaml` and `competition/SUBMISSION.md`, completed `docs/RUNBOOK.md`, `docs/ARCHITECTURE.md`, and `docs/WRITEUP_NOTES.md`, and verified all offline tests + Halo CPU patch tests + `ruff`.
