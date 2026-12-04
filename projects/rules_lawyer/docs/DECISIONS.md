# Engineering Decisions & Halo Source Discrepancies

This log records architectural choices and every discrepancy observed between the build brief and the pinned Halo `competition` checkout (`85b2d5569cf63d621ebe72243f0675e353854675`).

## 1. Base Commit & Repository Layout

- Branch descends directly from `halo/competition` at `85b2d5569cf63d621ebe72243f0675e353854675`.
- Project code lives under `projects/rules_lawyer/`, while the Halo offline-GRPO assistant-only masking patch lives in `halo/` with unit tests under `tests/cpu/grpo/`.

## 2. Verified Halo API Notes (`85b2d556`)

- **Inkling-2-Mini recipe (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`)**: Confirmed `pad_token: "<|endoftext|>"`, `moe_balancing: none`, `use_peft: true`, `lora_dropout: 0.0`, attention-only `lora_target_modules`, `assistant_message_template: "<|message_model|>"`, and `gradient_checkpointing_kwargs: {use_reentrant: true}`.
- **Offline GRPO config (`halo/configs/grpo_offline.py`)**: Does not currently declare `assistant_message_template` or `completion_assistant_only`. Adding both in Phase 5 keeps default behavior (`completion_assistant_only: false`) byte-for-byte identical.
- **Serving on Modal (`human-docs/modal.md`)**: On Modal Image Builder `2025.06`, Halo's vLLM image overrides `sitecustomize` via `PYTHONPATH`, requiring `pip install --no-cache-dir 'modal==...'` inside the vLLM image and `VLLM_SERVER_DEV_MODE=0` on public/non-RL endpoints.
- **White Circle SDK (`README.md`, Dec 3 update)**: `whitecircle` 0.2.0 is now supported by `scripts/before_training/create_whitecircle_policies.py` and the scorer handles per-second event pacing automatically.
- **Fallback model profile (`gpt-oss-20b`)**: Verified in `agent-docs/models/gpt-oss.md` that vLLM serving uses `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with `--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text` and `--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss`.
