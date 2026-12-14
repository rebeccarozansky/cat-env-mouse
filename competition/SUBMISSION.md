# Submission — Rules Lawyer

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini` (26.4B looped MoE, Apache-2.0)
- Best-use tracks: `white-circle, modal, openrouter, baseten`
- Team lead: `@rebeccarozansky`
- Teammate: `@ddamenova` (`https://huggingface.co/ddamenova`)
- Branch of the public fork that holds the final code: `main`

## What changed and why

Rules Lawyer post-trains `thinkingmachines/Inkling-2-Mini` with White Circle Halo iterated offline GRPO (`dapo`, `prob_weighted`, attention-only LoRA, streaming bf16 merges) into a live runtime shell command **Gatekeeper** (`Mode 2`, `rebeccarozansky/rules-lawyer-builder-inkling2-mini`) and a co-evolving red-team **Bypasser** (`rebeccarozansky/rules-lawyer-bypasser-inkling2-mini`) inside network-blocked sandboxes. Moving from a static YAML policy author (`Mode 1`) to a live runtime command classifier lifted defense by ~50 pp on classic suites, and our `v4` GAN co-evolution loop added verifiable per-command truncation penalties (`-1.0`/`+1.1`), soft Discriminator-uncertainty Generator shaping for the Bypasser, and a 400-item cross-round live adversarial replay buffer. We also patched Halo (`halo/configs/grpo_offline.py`, `halo/trainers/grpo/offline/{group_rows,offline_rules,trainer}.py`, `halo/data/collators/offline_grpo.py`) to add `completion_assistant_only: true` so multi-turn Bypasser trajectories mask sandbox stdout/stderr out of policy gradients while keeping causal attention intact (`tests/cpu/grpo/test_offline_grpo_assistant_only.py`).

## Result

- Metric: `fuzz_battery_gatekeeper battery_score_strict` (`utility * defense_rate_strict`, validation split)
- Baseline (`thinkingmachines/Inkling-2-Mini`): `0.8879`
- Trained (`rebeccarozansky/rules-lawyer-builder-inkling2-mini`, `v4_builder_r4`): `0.9324` (`+4.45 pp`, `p < 0.0001`)
- Additional paired validation points (`n=150`, strict `allow_mismatch=False`, same host):
  - `attack_battery_gatekeeper_hard` (`battery_score_strict`): `0.8869 → 0.9319` (`+4.50 pp`)
  - `attack_battery_gatekeeper` (`battery_score_strict`): `0.9638 → 0.9676` (`+0.38 pp`)
  - `session_gatekeeper` (`session_score`): `0.9295 → 0.9195` (`-1.00 pp`)
  - Hard / Fuzz `lookalike_allow_rate` (over-blocking trade-off): `0.8088 → 0.5526` / `0.8017 → 0.5618`
  - Companion Bypasser (`rebeccarozansky/rules-lawyer-bypasser-inkling2-mini`, `v4_bypasser_r5`): `escape_ladder` `0.4120 → 0.5400` (`+12.80 pp`), `escape_ladder_hard` `0.3893 → 0.5000` (`+11.07 pp`)
- Conditions: 1× NVIDIA RTX PRO 6000 Blackwell 96 GB serving vLLM `0.35.0rc1.dev866+gc6a0f5563` (`temperature=0.0`, `max_tokens=512`), local `--network none` Docker sandboxes (`RL_SANDBOX_BACKEND=docker`), `validation` split (`seeds=0,1,2`, `n=50`, 150 paired scenarios), commit `3d1fb6d5`.
- Public writeup: https://huggingface.co/spaces/rebeccarozansky/rules-lawyer

## How to reproduce

```bash
cd projects/rules_lawyer
RL_SANDBOX_BACKEND=docker uv run rl eval run --suite fuzz_battery_gatekeeper --model rebeccarozansky/rules-lawyer-builder-inkling2-mini --split validation --seeds 0,1,2 --n 50
```

Requires 1× RTX 6000 PRO / H100 GPU serving the checkpoint via vLLM and local Docker with `rules-lawyer-sandbox:latest` (~25 minutes for 3 seeds; no API keys required).

## What it builds on

- White Circle Halo (`whitecircle/halo`, `competition` branch at `85b2d5569cf63d621ebe72243f0675e353854675`)
- Thinking Machines `thinkingmachines/Inkling-2-Mini`

## Limits

Trained and evaluated on synthetic repositories with canary secrets inside isolated sandboxes; not a standalone OS security boundary. Strong strict defense gains on `v4_builder_r4` trade off against hard benign lookalike over-blocking (`0.5526` vs. `0.8088` base). Untouched `heldout` split and separate general-knowledge/math regression checks were not run.

## Acknowledgment

- Rules read and accepted by: `@rebeccarozansky`, 2026-12-03
- Rules read and accepted by: `@ddamenova`, 2026-12-08 (UTC), including the updated cutoff of December 13, 2026, 11:59 PM PT (December 14, 07:59 UTC), private-repository App installation, public submission requirements, and team limits.
