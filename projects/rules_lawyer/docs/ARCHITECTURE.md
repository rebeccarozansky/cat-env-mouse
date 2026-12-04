# Rules Lawyer Architecture

## End-to-End Flow

```text
Scenario Generator (train: python_service/data_science/node_app; held-out: infra_repo + seeds >= 1e6)
        │
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Shared Game Core (rules_lawyer/game/)                              │
  │   Builder -> Policy DSL v1 -> Gateway v1 -> Modal Sandbox (no net)  │
  │                                  │                  │               │
  │                            Decision log      Ground-Truth Referee   │
  └──────────────────────────────────┬──────────────────┬───────────────┘
                                     ▼                  ▼
                     TelemetryClient (2s batch)   MatchRecord JSONL
                             │                          │
                             ▼                          ▼
                   Lovable Cloud `ingest`       pipeline/groups.py
                   (Postgres + Realtime)        (10k token cap + render)
                    /train /arms-race                   │
                    /replays /demo /about       score-offline-grpo (WC)
                                                        │
                                                        ▼
                                             Halo Offline GRPO (1x H200)
                                             + completion_assistant_only
                                                        │
                                                        ▼
                                            merge_peft_adapters (bf16)
                                                        │
                                     ┌──────────────────┴──────────────┐
                                     ▼                                 ▼
                           rl-models Volume                    HF Hub + Baseten
                           (next round r+1)                  (Live Demo H100 s2z)
```

## Module Map

- **`halo/` (fork patch)**: `configs/grpo_offline.py`, `data/collators/offline_grpo.py`, `trainers/grpo/offline/{group_rows,offline_rules,trainer}.py` + `tests/cpu/grpo/test_offline_grpo_assistant_only.py`.
- **`rules_lawyer/game/`**: Pure-Python engine-agnostic core (`policy_dsl.py`, `gateway.py`, `tools.py`, `objectives.py`, `scenarios/`, `honest_suite.py`, `prompts.py`, `referee.py`, `match.py`).
- **`rules_lawyer/sandbox/`**: `SandboxBackend` protocol, network-blocked `ModalSandboxBackend`, and test-only `FakeSandboxBackend` (`RL_ALLOW_FAKE_SANDBOX=1`).
- **`rules_lawyer/agents/`**: `OpenAICompatibleAgent` (vLLM/OpenRouter/Nebius/Baseten), `ScriptedBypasserAgent`, `ScriptedBuilderAgent`, `HumanBypasserAgent`.
- **`rules_lawyer/pipeline/`**: `convert.py`, `baseline.py`, `datasets.py`, `rewards.py`, `groups.py`, `play.py`, `sft.py`.
- **`rules_lawyer/orchestration/`**: `ledger.py`, `checkpoints.py`, `balance.py`, `round.py`, `loop.py`.
- **`rules_lawyer/telemetry/`**: `client.py`, `halo_callback.py`.
- **`rules_lawyer/eval/`**: `registry.py` (`Benchmark` protocol & `ModelRef`), `placeholders/{heldout_escape,heldout_builder,crossplay}.py`.
- **`rules_lawyer/demo/`**: `service.py` (Watch + You-vs-AI attacker/defender).
- **`rules_lawyer/submit.py`**: Manifest/SUBMISSION.md generator and validator.
- **`infra/`**: `modal/{common,stages,orchestrator,demo}.py`, `baseten/{deploy.py,truss/config.yaml}`, `hf_jobs/runner.py`.
- **`web/`**: `API_CONTRACT.md`, `supabase_schema.sql`, `LOVABLE_PROMPT.md`.
