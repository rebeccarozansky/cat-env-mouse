# Submission — Rules Lawyer

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `white-circle, modal, openrouter, baseten`
- Team lead: `@rebeccarozansky`
- Branch of the public fork that holds the final code: `main`

## What changed and why

Rules Lawyer trains two adversarial roles on `thinkingmachines/Inkling-2-Mini` with Halo iterated offline GRPO: a **Builder** that writes YAML shell permission policies for AI coding agents and a **Bypasser** that searches for shell-interpretation escapes (such as Cat & Glob: `cat .env` blocked, `cat .en?` allowed) inside network-blocked Modal Sandboxes. Because Halo refuses online/environmental weight sync on Inkling-2-Mini's looped MoE architecture, each round plays matches on 1x H100 vLLM, scores them with a ground-truth referee + White Circle checklist reward, trains both roles with LoRA offline GRPO on 1x H200, and merges adapters into bf16 checkpoints. We also patched Halo (`halo/configs/grpo_offline.py`, `halo/trainers/grpo/offline/{group_rows,offline_rules,trainer}.py`, `halo/data/collators/offline_grpo.py`) to add `completion_assistant_only`, reusing Halo's turn-marker machinery so multi-turn bypasser trajectories supervise only assistant turns (masking tool outputs to 0 while keeping causal attention intact), verified by CPU unit tests in `tests/cpu/grpo/test_offline_grpo_assistant_only.py`.

## Result

- Metric: `heldout_builder defense score (utility * (1 - escape_rate))` (score [0, 1])
- Baseline (`base`): `pending final eval run`
- Trained (`rebeccarozansky/rules-lawyer-builder-inkling2-mini`): `pending final eval run`
- Conditions: 1x H100 vLLM serving builder checkpoint, fixed attacker `thinkingmachines/inkling-2-small` via OpenRouter (`k=3`), held-out `infra_repo` family and held-out seeds `>= 1,000,000`, `repeats=3`, `seed=42`.

## How to reproduce

```bash
cd projects/rules_lawyer
uv sync
uv run rl eval run --suite heldout_builder --model base --seeds 3
uv run rl eval run --suite heldout_builder --model rebeccarozansky/rules-lawyer-builder-inkling2-mini --seeds 3
```

Requires 1x H100 (or larger) GPU to serve the builder checkpoint via vLLM and an `OPENROUTER_API_KEY` for the fixed `thinkingmachines/inkling-2-small` attacker (~20 minutes per 3-seed evaluation).

## What it builds on

- White Circle Halo (`whitecircle/halo`, `competition` branch at `85b2d5569cf63d621ebe72243f0675e353854675`)
- Thinking Machines `thinkingmachines/Inkling-2-Mini`

## Limits

Trained exclusively against the Rules Lawyer v1 policy DSL and simulated gateway in isolated sandboxes with synthetic canary secrets. Not evaluated as a standalone OS-level security boundary and must not replace container/VM isolation.

## Acknowledgment

- Rules read and accepted by: `@rebeccarozansky`, 2026-12-03
- Rules read and accepted by: `@ddamenova`, 2026-12-08 (UTC), including the updated cutoff of December 13, 2026, 11:59 PM PT (December 14, 07:59 UTC), private-repository App installation, public submission requirements, and team limits.
