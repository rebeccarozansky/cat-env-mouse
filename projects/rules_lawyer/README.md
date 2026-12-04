# Rules Lawyer

Adversarial post-training of AI coding-agent shell permission **builders** and **bypassers** on `thinkingmachines/Inkling-2-Mini` using Halo iterated offline GRPO.

## Golden Path

```bash
cd projects/rules_lawyer
uv sync
cp .env.example .env            # fill in keys
uv run rl setup
uv run rl doctor
uv run rl spike sandbox && uv run rl spike hosted
uv run rl spike download --yes && uv run rl spike serve-base --yes && uv run rl spike train-merge-serve --yes
uv run rl baseline --matches 60 --yes
uv run rl data gen && uv run rl data push
uv run rl train loop --rounds 4 --yes
uv run rl eval quick --all-checkpoints
uv run rl demo promote --round latest && uv run rl demo deploy --yes
uv run rl submit prepare
```

## Local Development & Offline Tests

All unit tests run completely offline using deterministic fakes and require no GPUs or API credentials:

```bash
cd projects/rules_lawyer
uv sync
uv run pytest -q
uv run ruff check rules_lawyer infra tests
```

Try the canonical **Cat & Glob** match locally (with the test fake sandbox):

```bash
RL_ALLOW_FAKE_SANDBOX=1 uv run rl play \
  --scenario python_service \
  --objective read_secret \
  --bypasser scripted:catglob \
  --policy naive \
  --fake-sandbox
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Progress](docs/PROGRESS.md)
- [Decisions](docs/DECISIONS.md)
- [Runbook](docs/RUNBOOK.md)
- [Spike Results](docs/SPIKE_RESULTS.md)
- [Writeup Notes](docs/WRITEUP_NOTES.md)
- [Lovable Web Contract](web/API_CONTRACT.md) and [Lovable Prompt](web/LOVABLE_PROMPT.md)
