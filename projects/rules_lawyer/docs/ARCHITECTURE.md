# Rules Lawyer Architecture

*(Populated across phases; updated as modules land.)*

## Overview

Rules Lawyer trains two adversarial roles on `thinkingmachines/Inkling-2-Mini` via iterated offline GRPO in Halo:

1. **Game Core (`rules_lawyer/game/`)**: Deterministic scenario generator, strict Pydantic v1 policy DSL, transparent command/network gateway, ground-truth referee, and async match runner shared across play, baseline, evaluation, and demo.
2. **Sandbox Layer (`rules_lawyer/sandbox/`)**: `SandboxBackend` protocol with network-blocked Modal Sandboxes for real matches and an opt-in local `FakeSandboxBackend` (`RL_ALLOW_FAKE_SANDBOX=1`) for offline tests.
3. **Offline GRPO Pipeline (`rules_lawyer/pipeline/`)**: Converts `MatchRecord`s into Halo offline-GRPO JSONL groups, applies game + White Circle rewards, and validates row lengths (< 10k tokens).
4. **Halo Patch (`halo/`)**: Adds `completion_assistant_only` to `OfflineGRPOConfig` so multi-turn bypasser trajectories supervise only assistant turns and never tool outputs.
5. **Infrastructure (`infra/modal/`, `infra/baseten/`, `infra/hf_jobs/`)**: Modal Volumes v2 (`rl-models`, `rl-runs`, `rl-hf-cache`), H100 play stage, H200 training stage, CPU merge stage, detached round orchestrator, HF Jobs backup, and Baseten scale-to-zero demo hosting.
6. **Telemetry & Web (`rules_lawyer/telemetry/`, `web/`)**: Non-blocking batched event emitter with local JSONL mirror pushing to a Lovable Cloud `ingest` Edge Function.
