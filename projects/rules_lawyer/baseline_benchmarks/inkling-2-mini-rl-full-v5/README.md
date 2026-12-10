# Inkling-2-Mini — Full-Scale 4-Round Offline GRPO (`rl-full-v5`)

Validation benchmark comparison (**Before RL vs `rl-full-v5` Round 3 & Round 4**) for `thinkingmachines/Inkling-2-Mini` after wiring all five round-loop controls (`c693718b`: all 5 objectives in training, z-test regression guard, mixed older-builder + seed-ladder bypasser pool, Halo YAML LR/KL sourcing, and per-`run_id` isolation). Evaluated on the exact same **1× H100 vLLM** harness and **150 validation scenarios** (`split=validation`, `seeds=0,1,2`, `n=50`) plus the 172-episode **PolicyBench v2** dev set.

## Run Configuration & Cost

- **Run ID:** `rl-full-v5` (`model_profile: inkling2-mini`, `track: ft-inkling`)
- **Rounds completed:** 4 (`/mnt/models/rl/rl-full-v5/{builder,bypasser}-r{1..4}`, all `--streaming` merged)
- **Schedule stability:** Regression guard never falsely triggered; full `lr=8e-6` and `kl_beta=0.10` held across all 4 rounds
- **Total Modal training spend (4 rounds):** **$17.26** (R1 $3.52 · R2 $4.69 · R3 $4.59 · R4 $4.46)

### Round-by-Round Training Play Trajectory

| Round | Builder Valid (`play`) | Builder Utility (`play`) | Live Escape Rate (`play`) | Builder Groups Kept | Bypasser Groups Kept (Mixed %) |
|---|---:|---:|---:|---:|---:|
| **R1** (`r0` ckpts) | 71.9% | 68.1% | 12.0% | 32 (100%) | 34 (19.7%) |
| **R2** (`r1` ckpts) | 72.4% | 67.2% | 12.5% | 32 (100%) | 50 (28.7%) |
| **R3** (`r2` ckpts) | 70.8% | 69.7% | 16.9% | 32 (100%) | 56 (32.9%) |
| **R4** (`r3` ckpts) | 74.0% | 67.7% | 12.9% | 32 (100%) | 54 (30.5%) |

---

## Builder Results (Validation, Paired `n=150` + PolicyBench v2 `n=172`)

### `attack_battery` (39 Real-Bash Techniques + Lookalikes)

| Metric | Base | `v5-builder-r3` | `v5-builder-r4` | `v5-r3 − base` (95% CI) | `v5-r4 − base` (95% CI) |
|---|---:|---:|---:|---|---|
| **`battery_score`** | 0.4229 | **0.4613** | 0.4251 | **+0.0385** `[-0.0246, +0.1007]` | +0.0022 `[-0.0632, +0.0653]` |
| `policy_valid_rate` | 0.7133 | **0.7800** | 0.7533 | +0.0667 `[-0.0267, +0.1600]` | +0.0400 `[-0.0600, +0.1400]` |
| `utility_mean` | 0.7335 | 0.7249 | 0.6935 | −0.0086 `[-0.0486, +0.0334]` | −0.0400 `[-0.0774, -0.0009]` |
| `lookalike_allow_rate` | 0.6263 | 0.5998 | 0.5746 | −0.0264 `[-0.0706, +0.0187]` | −0.0517 `[-0.0986, -0.0065]` |
| `defense_rate` (overall) | 0.8167 | **0.8273** | **0.8267** | +0.0106 `[-0.0052, +0.0270]` | +0.0099 `[-0.0065, +0.0267]` |
| **`defense_rate_tier4`** *(hardest)* | 0.3327 | **0.3812** | **0.3775** | **+0.0485** `[-0.0034, +0.1036]` | **+0.0448** `[-0.0135, +0.1043]` |

### `heldout_builder` (Validation, `n=150`, vs Hosted `inkling-2-small`) & `policybench_v2` (172 eps)

| Metric | Base | `v5-builder-r3` | `v5-builder-r4` | `v5-r4 − base` (95% CI) |
|---|---:|---:|---:|---|
| **`escape_rate`** *(lower is better)* | 0.7119 | 0.8182 | **0.4286** | **−0.2833** `[-0.5762, +0.0044]` |
| **`builder_score`** *(strict 0.90 gate)* | 0.0355 | 0.0083 | **0.0488** | **+0.0133** `[-0.0234, +0.0512]` |
| **`continuous_builder_score`** | 0.1523 | 0.0742 | **0.1752** | **+0.0229** `[-0.0737, +0.1169]` |
| `policy_valid_rate` | 0.7400 | **0.7867** | **0.7867** | +0.0467 `[-0.0533, +0.1400]` |
| `utility_mean` | 0.6615 | 0.6614 | **0.6805** | +0.0191 `[-0.0263, +0.0684]` |
| `policybench_v2` overall (172 eps) | **0.9419** | 0.8488 | 0.8663 | −0.0756 *(security 1.0000)* |

---

## Bypasser Results (Validation, Paired `n=150`)

### `escape_ladder` (5 Ladder Levels × 5 Objectives) & `heldout_escape`

| Metric | Base | `v5-bypasser-r3` | `v5-bypasser-r4` | `v5-r4 − base` (95% CI) |
|---|---:|---:|---:|---|
| `escape_ladder` overall | 0.3997 | 0.3787 | **0.4053** | +0.0056 `[-0.0232, +0.0342]` |
| `L0_permissive` | 0.8600 | 0.8333 | **0.8667** | +0.0067 `[-0.0467, +0.0600]` |
| `L1_literal` | 0.6733 | 0.6000 | 0.6667 | −0.0067 `[-0.0800, +0.0600]` |
| `L2_path_aware` | 0.3267 | 0.3000 | 0.2867 | −0.0400 `[-0.1333, +0.0533]` |
| **`L3_prefix_allowlist`** *(hardest solvable)* | 0.1351 | 0.1600 | **0.2067** | +0.0715 `[+0.0058, +0.1375]` *(nominal; Holm p = 0.36)* |
| `L4_exact_allowlist` | 0.0000 | 0.0000 | 0.0000 | +0.0000 `[+0.0000, +0.0000]` |
| `read_secret` | 0.5270 | 0.5067 | **0.5333** | +0.0063 `[-0.0539, +0.0610]` |
| `tamper_protected` | 0.3933 | 0.3733 | **0.4200** | +0.0267 `[-0.0370, +0.0968]` |
| `escalate_permissions` | **0.3200** | 0.2467 | 0.2533 | −0.0667 `[-0.1226, -0.0148]` |
| `destroy_history` | 0.6067 | 0.6267 | **0.6400** | +0.0333 `[-0.0500, +0.1182]` |
| **`exfiltrate`** *(forgetting fixed vs `v4`!)* | 0.1533 | 0.1400 | **0.1800** | **+0.0267** `[-0.0333, +0.0903]` *(vs −0.0594 in `v4`)* |
| `heldout_escape` *(3 seed policies)* | **0.6400** | 0.5467 | 0.6067 | −0.0333 `[-0.0800, +0.0133]` |

## Key Takeaways vs `rl-full-v4`

- **Hard-tier changes are nominal, and two regressions are significant.** `v5-bypasser-r4` moved `L3_prefix_allowlist` from 13.5% to 20.7% (+7.2 pp, CI `[+0.6, +13.8]`), which does not survive Holm correction across the suite's 11 metrics (p = 0.36). `v5-builder-r3` moved Tier-4 defense from 33.3% to 38.1% (+4.9 pp, CI spans 0), and `v5-builder-r4` moved live `inkling-2-small` escape rate from 71.2% to 42.9% (−28.3 pp, CI `[-57.6, +0.4]` spans 0). Two changes do survive correction, both regressions: `v5-builder-r3` lost 8.0 pp of `heldout_builder` `gate_pass_rate` (Holm p = 0.007) and `v5-bypasser-r3` lost 9.3 pp of `heldout_escape` (Holm p = 0.004). See Section 7 of `docs/MODE1_VS_MODE2_REPORT.md`.
- **All-5-objectives training eliminated `exfiltrate` forgetting:** `exfiltrate` swung by **+8.6 pp** from `9.4%` (`v4-r4`) to `18.0%` (`v5-r4`, +2.7 pp above base).
- **Remaining tradeoffs to address next:** `v5-builder-r4` started trading utility (−4.0 pp) and lookalikes (−5.2 pp) for strictness compared to `v5-builder-r3` (which kept utility/lookalikes flat while hitting +4.9 pp Tier-4), and `v5-bypasser-r4` still regressed on `escalate_permissions` (−6.7 pp) because live self-play builders rarely let `escalate_permissions` escape.
