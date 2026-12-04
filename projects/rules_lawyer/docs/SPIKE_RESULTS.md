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
