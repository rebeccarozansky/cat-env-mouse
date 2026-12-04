# Phase 0 Feasibility Spike Results

Commands for a human operator with credentials to execute:

```bash
cd projects/rules_lawyer
uv run rl spike sandbox
uv run rl spike hosted
uv run rl spike download --yes
uv run rl spike serve-base --yes
uv run rl spike train-merge-serve --yes
```

Decision rule:
- If `vllm/vllm-openai:nightly` serves the merged Inkling-2-Mini checkpoint → **Mini path** (`model_profile: inkling2-mini`).
- Otherwise try SGLang, then `transformers` generation (at most 3h total).
- If Mini still cannot be served after training → switch `model_profile: gpt-oss-20b` in `configs/models.yaml`.

*(Spike runs append pass/fail tables below.)*

## Spike: `sandbox` (2026-12-04 05:32 UTC)

| Check | Result | Metric | Notes |
|---|---|---|---|
| sandbox_cold_start | PASS | 22.47s | Modal sandbox started |
| git_init | PASS | rc=0 | hint: Using 'master' as the name for the initial branch. This default branch nam |
| cat_and_warm_exec | PASS | 0.31s | rules-lawyer-canary |
| network_blocked | PASS | rc=1 | Outbound network blocked as required |

## Spike: `hosted` (2026-12-04 05:32 UTC)

| Check | Result | Metric | Notes |
|---|---|---|---|
| hosted:base_mini | PASS | 2.91s, tools=1, reasoning=True | provider=PrimeIntellect |
| hosted:inkling2_small | PASS | 0.91s, tools=1, reasoning=True | provider=Together |
| hosted:inkling | PASS | 0.51s, tools=1, reasoning=False | provider=Together |
| hosted:frontier | PASS | 1.84s, tools=1, reasoning=True | provider=Amazon Bedrock |

## Spike: `download` (2026-12-04 06:03 UTC)

| Check | Result | Metric | Notes |
|---|---|---|---|
| spike:download | PASS | done | {'ok': True, 'model_id': 'thinkingmachines/Inkling-2-Mini', 'path': '/mnt/models/Inkling-2-Mini', 'duration_s': 44.6} |
