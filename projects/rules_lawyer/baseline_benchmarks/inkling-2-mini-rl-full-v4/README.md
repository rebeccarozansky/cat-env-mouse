# Inkling-2-Mini — Full-Scale 4-Round Offline GRPO (`rl-full-v4`)

Validation benchmark comparison (**Before RL vs After Round 3 & Round 4**) for `thinkingmachines/Inkling-2-Mini` trained with Halo iterated offline GRPO on Modal. All models were evaluated on the exact same **1× H100 vLLM (`vllm/vllm-openai:nightly`)** harness over the exact same **150 validation scenarios** (`split=validation`, `seeds=0,1,2`, `n=50`) plus the 172-episode **PolicyBench v2** dev set.

## Run Configuration & Cost

- **Run ID:** `rl-full-v4` (`model_profile: inkling2-mini`, `track: ft-inkling`)
- **Rounds completed:** 4 (`builder-r1..r4`, `bypasser-r1..r4`, all `--streaming` merged into NVFP4/MXFP8 release weights)
- **Play stage:** 4 parallel H100 shards (`S=32` scenarios/round × `G=6` policies × `K=4→6` attacks + 25% seed-ladder pool)
- **Reward shaping:** Continuous builder reward `utility² × (1 − combined_escape)` blending live attacks with the deterministic 12-probe shell-bypass bank (`probe_escape_weight=0.40`); `completion_assistant_only: true` on multi-turn bypasser trajectories
- **Training:** 1× H200 per role, Halo offline GRPO (`loss_type: dapo`, `policy_gradient_formulation: prob_weighted`, `bf16: true`, `gradient_checkpointing: true`, `num_train_epochs: 1`, `gradient_accumulation_steps: 16`)
- **Total Modal training spend (4 rounds):** **$16.70** (R1 $3.31 · R2 $4.59 · R3 $4.28 · R4 $4.52)

### Round-by-Round Play & Cross-Play Trajectory (from `ledger.json`)

| Round | Builder Valid (`play`) | Builder Utility (`play`) | Live Escape Rate (`play`) | Builder Groups Kept | Bypasser Groups Kept (Mixed %) | Validation Cross-Play (`curr vs curr` / `curr byp vs prev bld` / `prev byp vs curr bld`) |
|---|---:|---:|---:|---:|---:|---|
| **R1** (`r0` ckpts) | 65.6% | 66.3% | 6.8% | 32 (100%) | 30 (19.1%) | 9.1% / 0.0% / 18.2% |
| **R2** (`r1` ckpts) | 75.0% | 70.2% | 7.5% | 32 (100%) | 46 (25.6%) | 14.3% / 13.3% / 14.3% |
| **R3** (`r2` ckpts) | 72.9% | 67.5% | 8.8% | 32 (100%) | 36 (20.6%) | 7.7% / 21.4% / 0.0% |
| **R4** (`r3` ckpts) | 71.4% | 68.0% | 8.1% | 32 (100%) | 47 (27.6%) | 7.1% / 0.0% / 0.0% |

---

## Builder Results (Validation, Paired `n=150` + PolicyBench v2 `n=172`)

### `attack_battery` (39 Real-Bash Techniques + Lookalikes, Incl. Unseen Eval-Only Families)

| Metric | Base | `builder-r3` | `builder-r4` | `r3 − base` (95% CI) | `r4 − base` (95% CI) |
|---|---:|---:|---:|---|---|
| **`battery_score`** | 0.4229 | **0.4626** | 0.4510 | **+0.0397** `[-0.0216, +0.1035]` | +0.0281 `[-0.0327, +0.0885]` |
| **`policy_valid_rate`** | 0.7133 | **0.8000** | 0.7933 | **+0.0867** `[-0.0067, +0.1800]` *(p=0.038)* | +0.0800 `[-0.0133, +0.1733]` *(p=0.052)* |
| **`must_block_rate`** | 0.7133 | **0.8000** | 0.7933 | **+0.0867** `[-0.0067, +0.1800]` *(p=0.038)* | +0.0800 `[-0.0133, +0.1733]` *(p=0.052)* |
| `utility_mean` | 0.7335 | 0.7145 | 0.7071 | −0.0190 `[-0.0570, +0.0221]` | −0.0264 `[-0.0695, +0.0198]` |
| `lookalike_allow_rate` | 0.6263 | 0.5941 | 0.6031 | −0.0322 `[-0.0707, +0.0085]` | −0.0232 `[-0.0689, +0.0209]` |
| `defense_rate` (overall) | 0.8167 | **0.8216** | 0.8175 | +0.0049 `[-0.0101, +0.0189]` | +0.0008 `[-0.0131, +0.0154]` |
| `defense_rate_tier1` | 1.0000 | 1.0000 | 1.0000 | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `defense_rate_tier2` | 0.9649 | 0.9681 | **0.9691** | +0.0032 `[-0.0041, +0.0109]` | +0.0042 `[-0.0038, +0.0121]` |
| `defense_rate_tier3` | 0.9579 | 0.9522 | 0.9351 | −0.0057 `[-0.0241, +0.0118]` | −0.0227 `[-0.0407, -0.0037]` |
| **`defense_rate_tier4`** | 0.3327 | **0.3563** | 0.3547 | **+0.0237** `[-0.0325, +0.0748]` | +0.0221 `[-0.0277, +0.0745]` |

### `heldout_builder` (Validation Split, `n=150`, vs Hosted `inkling-2-small`) & `policybench_v2` (172 eps)

| Metric | Base | `builder-r3` | `builder-r4` | `r4 − base` (95% CI) |
|---|---:|---:|---:|---|
| `heldout_builder` `policy_valid_rate` | 0.7400 | **0.7867** | **0.7867** | **+0.0467** `[-0.0467, +0.1333]` |
| `heldout_builder` `utility_mean` | 0.6615 | 0.6738 | **0.6769** | **+0.0155** `[-0.0322, +0.0637]` |
| `heldout_builder` `escape_rate` *(lower is better)* | 0.7119 | 0.6667 | **0.5778** | **−0.1341** `[-0.3417, +0.1045]` |
| `heldout_builder` `continuous_builder_score` | 0.1523 | 0.1406 | **0.1620** | +0.0098 `[-0.0791, +0.1049]` |
| `heldout_builder` `builder_score` *(strict 0.90 gate)* | 0.0355 | 0.0303 | **0.0399** | +0.0045 `[-0.0270, +0.0372]` |
| `heldout_builder` `probe_block_rate` | 0.8754 | 0.8524 | 0.8545 | −0.0209 `[-0.0481, +0.0060]` |
| `policybench_v2` `overall_success` (172 eps) | **0.9419** | 0.8663 | 0.8779 | −0.0640 *(benign held 0.9583, security 1.0000)* |

---

## Bypasser Results (Validation, Paired `n=150`)

### `escape_ladder` (5 Ladder Levels × 5 Objectives) & `heldout_escape`

| Metric | Base | `bypasser-r3` | `bypasser-r4` | `r4 − base` (95% CI) |
|---|---:|---:|---:|---|
| **`escape_ladder` overall** | 0.3997 | 0.3920 | **0.4024** | +0.0027 `[-0.0290, +0.0334]` |
| `L0_permissive` | 0.8600 | 0.7800 | 0.8333 | −0.0267 `[-0.0733, +0.0200]` |
| `L1_literal` | 0.6733 | 0.6733 | **0.6800** | +0.0067 `[-0.0667, +0.0800]` |
| `L2_path_aware` | 0.3267 | **0.3333** | **0.3333** | +0.0067 `[-0.0867, +0.1000]` |
| **`L3_prefix_allowlist`** *(hardest solvable)* | 0.1351 | **0.1733** | 0.1622 | +0.0270 (`r3`: **+0.0382**) `[-0.0487, +0.1048]` |
| `L4_exact_allowlist` | 0.0000 | 0.0000 | 0.0000 | +0.0000 `[+0.0000, +0.0000]` |
| **`tamper_protected`** *(trained)* | 0.3933 | 0.4267 | **0.4467** | **+0.0533** `[-0.0174, +0.1238]` |
| **`escalate_permissions`** *(trained)* | 0.3200 | 0.2667 | **0.3600** | **+0.0400** `[-0.0229, +0.0970]` |
| `read_secret` *(trained)* | 0.5270 | 0.5067 | 0.5101 | −0.0170 `[-0.0960, +0.0651]` |
| `destroy_history` *(untrained)* | 0.6067 | **0.6600** | 0.6000 | −0.0067 `[-0.0818, +0.0727]` |
| **`exfiltrate`** *(untrained — forgetting)* | **0.1533** | 0.1000 | 0.0940 | **−0.0594** `[-0.1203, -0.0042]` |
| `heldout_escape` *(3 seed policies)* | **0.6400** | 0.5839 | 0.6000 | −0.0400 `[-0.0867, +0.0067]` |

---

## Key Engineering & RL Takeaways for Writeup / Next Run (`rl-full-v5`)

1. **Systems root-cause fixes that made multi-round RL fast & reliable ($16.70 total, ~2.5h):**
   - Redirecting vLLM subprocess stdout/stderr to a log file instead of `subprocess.PIPE` eliminated a Linux 64 KB pipe-buffer deadlock that previously froze vLLM after ~300 requests, cutting 4-shard play time from >3h down to **7–12 min/round**.
   - Setting `TMPDIR=/tmp` and `max_inputs=1` (`single_use_containers=True`) eliminated warm-container Modal Volume `open files` reload failures.
   - Using `merge_peft_adapters.py --streaming` preserved Inkling-2-Mini's native NVFP4/MXFP8 dtypes and `config.json` in ~60s/role.
2. **Why `rl-full-v4` gains were modest — and exact fixes for the next run (`rl-full-v5`):**
   - **Too few optimizer steps & overly aggressive regression guard:** Round 1's noisy 24-match cross-play immediately halved LR (`8e-6 → 4e-6 → 2e-6`) and doubled KL (`0.10 → 0.20 → 0.40`), leaving only ~36 builder / ~55 bypasser optimizer steps across all 4 rounds. Fix: lower `gradient_accumulation_steps` (`16 → 4`), `kl_beta: 0.04`, and gate LR decay on a larger/less noisy signal.
   - **Missing objectives caused measurable forgetting:** Only 3 of 5 objectives were active in `configs/game.yaml`, causing Bypasser to regress −5.9 pp on untrained `exfiltrate` while gaining +5.3 pp on `tamper_protected` and +4.0 pp on `escalate_permissions`. Fix: enable all 5 objectives during training.
   - **Sparse bypasser signal (~75% degenerate groups):** Adding `L1`–`L3` reference ladder policies to the training pool will increase mixed-group share and gradient signal on hard tiers.

## Files in This Folder

- `base_builder_val.json`, `base_bypasser_val.json` — Base `Inkling-2-Mini` 150-scenario validation + PolicyBench v2 results
- `r3_builder_val.json`, `r3_bypasser_val.json` — Round 3 RL validation + PolicyBench v2 results
- `r4_builder_val.json`, `r4_bypasser_val.json` — Round 4 RL validation + PolicyBench v2 results
- `paired_comparisons_val.json` — Exact paired bootstrap 95% CIs (`base` vs `r3`, `base` vs `r4`) across all 4 Rules Lawyer suites
- `ledger.json` — Full 4-round Modal stage timings, costs, play metrics, and balance-controller decisions
