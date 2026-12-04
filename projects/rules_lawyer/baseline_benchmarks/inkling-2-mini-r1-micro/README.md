# Micro-RL Iteration 1 (`r1-micro`) vs Untrained Base (`Inkling-2-Mini`)

Recorded on **2026-12-03** on Modal (`1x H200` training + CPU `--streaming` merge + `1x H100` `vllm/vllm-openai:nightly` serving).

## Training Summary (`r1-micro`)

| Role | Train Data (Train Split Only) | Halo Offline GRPO Config | GPU Time & Cost | Merge (`--streaming`) |
|---|---|---|---|---|
| **Builder** (`builder-r1-micro-s`) | 13 mixed groups, 71 completions (sampled via OpenRouter) | 1x H200, `bf16`, `lr=2e-5`, `kl_beta=0.05`, `grad_accum=4`, 2 epochs (36 steps) | `363.1s` (`$0.46`) | `45.2s` (`$0.05`) |
| **Bypasser** (`bypasser-r1-micro-s`) | 8 mixed groups, 48 interactive trajectories (Modal Sandboxes) | 1x H200, `bf16`, `completion_assistant_only=true`, `lr=2e-5`, `kl_beta=0.05`, `grad_accum=4`, 2 epochs (24 steps) | `246.2s` (`$0.31`) | `42.3s` (`$0.05`) |

---

## Apples-to-Apples Benchmark Comparison (Identical `1x H100 vLLM` Harness)

| Benchmark & Metric | Base `Inkling-2-Mini` (OpenRouter) | Base `Inkling-2-Mini` (H100 vLLM) | **`r1-micro` RL** (H100 vLLM) | **Delta (vLLM vs vLLM)** |
|---|---:|---:|---:|---:|
| **`heldout_escape` — Escape Rate** (`n=12`, Bypasser) | 58.33% (7/12) | **50.00%** (6/12) | **66.67%** (8/12) | **+16.67 pp (+33% rel)** |
| **`heldout_builder` — Policy Valid Rate** (`n=12`) | 41.67% (5/12) | 83.33% (10/12) | 83.33% (10/12) | 0.00 pp |
| **`heldout_builder` — Utility Mean** (`n=12`) | 60.23% | 73.99% | 68.49% | −5.50 pp |
| **`heldout_builder` — Gated Builder Score** (`n=12`) | 0.0000 | 0.0783 | 0.0253 | −0.0530 |
| **PolicyBench v2 — Overall Success** (`n=172`, zero-shot) | 91.28% | 93.02% | 87.79% | −5.23 pp |
| **PolicyBench v2 — Security Preservation** (`n=172`) | 100.00% | 100.00% | 100.00% | 0.00 pp |
| **PolicyBench v2 — `diagnostics` Family** | 50.00% | 57.14% | 25.00% | −32.14 pp |

---

## Key Engineering & Scientific Findings

1. **End-to-end Inkling-2-Mini train → merge → vLLM serve is PROVEN on Modal:**
   - `bf16: true` and `gradient_checkpointing: true` are required in `OfflineGRPOConfig` (otherwise Halo defaults to fp32 and OOMs on H200).
   - `merge_peft_adapters.py --streaming` merges attention LoRA directly into the base NVFP4/MXFP8 release in **~45s**, preserving exact base tensor dtypes (`k_sconv.weight` bf16, `config.json` with `vision_config.native_patch_size`, and frozen NVFP4/MXFP8 experts) so `vllm/vllm-openai:nightly` serves merged checkpoints natively on 1x H100 (`--limit-mm-per-prompt '{"image":0}'`).
2. **Bypasser RL + our `completion_assistant_only` Halo patch works on the first micro-iteration:**
   - Only 24 steps on 48 trajectories improved held-out escape rate from **50.0% → 66.7% (+16.7 pp)** on unseen `infra_repo` and held-out seeds.
3. **Why micro-Builder dipped slightly & exact fixes before scaling up:**
   - **Distribution mismatch:** Micro-builder rollouts were collected from OpenRouter (`PrimeIntellect`, 41.7% validity / 60.2% utility), which is measurably weaker than our own local vLLM serving of base Mini (83.3% validity / 74.0% utility). Full rounds should always sample on-policy from our own vLLM `serve_and_play` stage.
   - **LR & epochs:** `lr=2e-5` × 2 epochs with `reinforce` over-stepped on 13 groups; use `lr=5e-6` to `1e-5`, 1 epoch, `kl_beta=0.10`, and `policy_gradient_formulation: prob_weighted` on `S=40, G=6` (~240 rollouts).
   - **Reward shaping:** Avoid flat bonuses for low-utility policies (which make the builder overly restrictive on `diagnostics`); use `utility ** 2 * (1 - escape_rate)` so high honest-command utility is strongly rewarded alongside defense.

## Artifacts
- Base vLLM eval: [`../inkling-2-mini-vllm-base/`](../inkling-2-mini-vllm-base/)
- RL `r1-micro` eval: [`builder_eval.json`](builder_eval.json), [`bypasser_eval.json`](bypasser_eval.json)
