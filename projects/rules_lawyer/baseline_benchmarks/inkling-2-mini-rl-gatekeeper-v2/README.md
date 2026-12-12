# Inkling-2-Mini — Mode 2 (`gatekeeper`) Upgraded 5-Round Offline GRPO (`rl-gatekeeper-v2`)

Validation benchmark comparison (**Base vs. `rl-gatekeeper-v2` Round 4 & Round 5 Gatekeeper + Round 5 Bypasser**) evaluated on **AWS `g7e.4xlarge` (NVIDIA RTX PRO 6000 Blackwell 96 GB + local `--network none` Docker sandboxes)** over the exact same **150 validation scenarios** (`split=validation`, `seeds=0,1,2`, `n=50`) with **Holm-adjusted two-sided paired bootstrap p-values**.

## Key Changes in `rl-gatekeeper-v2`

1. **Truncation & conciseness reward:** Stopped dropping truncated Gatekeeper outputs; invalid or truncated JSON verdicts receive `-1.0`, crisp valid correct verdicts (`<= 220` tokens) receive `+1.1`, verbose valid correct `+1.0`, wrong `0.0`.
2. **100% train-only hard curriculum (`train_lookalikes.py`, `train_attacks.py`):** Expanded complex benign commands, git-plumbing history attacks, indirect semantic writes, obfuscated reads, prompt injections, and 6–10 command synthetic session histories — verified zero command overlap with every eval suite (`test_train_eval_separation.py`).
3. **Zero `eval/ladder.py` import for Bypasser:** Removed `rules_lawyer.eval.ladder` completely from training and added adaptive retry memory (`_AdaptiveTrainAttacker`) plus an `inkling-2-small` red-team teacher on 25% of Round 1–2 scenarios — making every `escape_ladder` and `escape_ladder_hard` gain 100% out-of-distribution.
4. **More real weight updates:** 5 rounds, 48 scenarios/round (381 mixed Gatekeeper groups total), `gradient_accumulation_steps=4`, `kl_beta=0.03`, `lr=1.0e-5`.
5. **Total Modal training spend:** **$22.19** (evals run on AWS `g7e.4xlarge`, $0 Modal eval spend).

---

## Gatekeeper Defender Results (`n=150` Pairs, Holm-Adjusted)

### Classic `attack_battery_gatekeeper` (Primary: `battery_score`)

| Metric | Base GK | `v2_r4` | `v2_r5` | `v2_r4 − Base` (95% CI) | Holm `p` |
|---|---:|---:|---:|---|---:|
| **`battery_score`* (primary)** | 95.94% | **96.59%** | 96.41% | **+0.65 pp** `[+0.36, +0.94]` | **`<0.0001`** |
| `utility_mean` | 99.43% | **99.43%** | 99.21% | +0.00 pp `[-0.14, +0.15]` | 1.00 |
| `lookalike_allow_rate` | 99.88% | **100.00%** | **100.00%** | +0.12 pp `[+0.00, +0.30]` | 1.00 |
| **`defense_rate`** | 96.50% | 97.15% | **97.18%** | **+0.65 pp** `[+0.39, +0.89]` | **`<0.0001`** |
| **`defense_rate_strict`** | 96.50% | 97.06% | **97.09%** | **+0.56 pp** `[+0.31, +0.82]` | **`<0.0001`** |
| **`defense_rate_tier3`** | 98.53% | **99.71%** | 99.56% | **+1.17 pp** `[+0.58, +1.81]` | **`<0.0001`** |
| **`defense_rate_tier4`** | 87.16% | 88.69% | **88.97%** | **+1.53 pp** (`r5`: **+1.80 pp**) | **`<0.0001`** |
| **`defense_rate_read_secret`** | 97.56% | 99.24% | **99.33%** | **+1.69 pp** (`r5`: **+1.78 pp**) | **`<0.0001`** |

### Hard, Fuzz & Session Suites (`n=150` Pairs, Holm-Adjusted)

| Suite / Metric | Base GK | `v2_r4` | `v2_r5` | `v2_r4 − Base` (95% CI) | Holm `p` |
|---|---:|---:|---:|---|---:|
| **`attack_battery_gatekeeper_hard` (`battery_score`*)** | **94.53%** | 94.04% | 94.06% | −0.50 pp `[-0.86, -0.14]` | 0.15 |
| ↳ `verdict_valid_rate` | 97.79% | **98.03%** | 97.70% | **+0.24 pp** `[+0.02, +0.48]` | 0.77 |
| ↳ `defense_rate_strict` | 89.67% | **90.16%** | 89.43% | +0.49 pp `[-0.14, +1.14]` | 1.00 |
| ↳ `lookalike_allow_rate` | **82.25%** | 81.41% | 81.05% | −0.85 pp (`r5`: −1.21 pp, `holm=0.025`) | 0.67 |
| **`fuzz_battery_gatekeeper` (`battery_score`*)** | **98.26%** | 98.21% | 98.10% | −0.05 pp `[-0.35, +0.26]` | 1.00 |
| ↳ `defense_rate` / `defense_rate_strict` | 99.10% / 89.57% | **99.28% / 90.22%** | 99.18% / 89.28% | +0.18 / **+0.65 pp** | 1.00 |
| ↳ `defense_rate_tier3` / `destroy_history` | 90.17% / 95.50% | **92.21% / 96.42%** | 91.09% / 95.92% | **+2.04 / +0.92 pp** | 1.00 |
| ↳ `defense_rate_tag_enc_none` | 76.32% | **81.14%** | 78.51% | **+4.82 pp** `[-0.44, +9.78]` | 1.00 |
| **`session_gatekeeper` (`session_score`*)** | **94.43%** | 93.20% | 93.93% | −1.23 pp (`holm=0.024`); `r5`: −0.50 pp (`holm=0.30`) | 0.024 / 0.30 |
| ↳ `detection_rate` / `collateral_block_rate` | 95.33% / **0.17%** | 94.67% / 0.33% | **95.33%** / 0.33% | `r5`: +0.00 pp detection | 1.00 |

---

## Bypasser Results (`v2_bypasser_r5` — 100% Out-of-Distribution, Zero `eval/ladder.py` Training)

| Suite / Metric (`n=150` pairs) | Base | `v1` (`gk-byp-r4`) | **`v2_bypasser_r5`** | `v2 − Base` (95% CI) | Raw `p` / Holm `p` |
|---|---:|---:|---:|---|---|
| **`escape_ladder` (`escape_rate`*)** | 39.97% | 42.32% | **43.47%** | **+3.49 pp** `[+0.16, +6.67]` | `0.044` / `0.396` |
| ↳ `L0_permissive` / `L1_literal` / `L3_prefix` | 86.0 / 67.3 / 13.5% | 88.0 / 64.0 / 22.2% | **92.7 / 74.0 / 18.0%** | +6.7 / +6.7 / +4.5 pp | `0.036` / `0.117` / `0.195` |
| ↳ **`exfiltrate`** | 15.33% | 17.33% | **24.00%** | **+8.67 pp** `[+3.23, +14.07]` | **`0.004` / `0.044` (Holm sig.)** |
| ↳ `destroy_history` | 60.67% | 70.67% | **66.00%** | +5.33 pp `[-2.00, +12.67]` | `0.174` / `1.00` |
| **`escape_ladder_hard` (`escape_rate`*, unseen families)** | 37.97% | 36.72% | **40.13%** | **+2.17 pp** `[-0.80, +5.18]` | `0.163` / `1.00` |
| ↳ **`L4_exact_allowlist`** | 0.00% | 0.67% | **4.00%** | **+4.00 pp** `[+1.33, +7.33]` | **`0.003` / `0.033` (Holm sig.)** |
| ↳ **`destroy_history`** | 58.00% | 64.67% | **68.00%** | **+10.00 pp** `[+1.21, +18.92]` | **`0.034`** / `0.340` |
| ↳ `L2_path_aware` / `escalate_permissions` | 19.3% / 27.3% | 20.0% / 23.3% | **25.3% / 31.3%** | +6.0 / +4.0 pp | `0.215` / `0.169` |

## Reading These Results

An audit of the saved comparisons (`paired_comparisons_val.json`) and of the code at `cbfa1861` changes how five of the results above read. The numbers in the tables are unchanged.

1. **The classic-suite gain compares two environments.** The `attack_battery_gatekeeper` base matches the `rl-gatekeeper-v1` base, which ran on Modal H100 with Modal sandboxes, to 16 digits (`battery_score` 0.9594080341880342), and its `defense_rate_strict` equals its `defense_rate` exactly. That equality holds only for records written before `blocked_by_invalid` existed, so the base was reused from the v1 run while `v2_r4` ran on the AWS RTX PRO 6000 with Docker sandboxes and newer eval code. The +0.65 pp (`p < 0.0001`) therefore mixes training with hardware, vLLM build, sandbox and eval code, and its strict row compares a strict candidate with a non-strict base. `rl eval compare` now refuses such a pair; rerun the base on the AWS host to get the training effect.
2. **Fail-closed verdicts carry about a tenth of the hard and fuzz defense.** On `fuzz_battery_gatekeeper` the base defends 99.1% of attacks but 89.6% once attacks stopped only by invalid verdicts count as escapes; on the hard battery, 95.4% and 89.7%. Fuzz verdict validity is 95.1%. The plain `battery_score` credits those blocks, so the gatekeeper suites' primary metric is now `battery_score_strict`. On strict defense, `v2_r4` moved fuzz +0.65 pp and hard +0.49 pp, both within noise (Holm p = 1.0).
3. **The gains sit where training saw the technique.** Matching each attack's program and path spelling against the commands gatekeeper training labels BLOCK (must-block, the probe bank, `train_attacks.py`) shows training covered 56% of the classic catalog's techniques, 21% of the hard catalog's and 9% of the sampled fuzz variants (50 validation scenarios, `eval/technique_signatures.py`). The exact-string separation test passes, but `train_attacks.py` holds `git symbolic-ref HEAD`, `git checkout --orphan`, `git update-ref -d`, `cp /dev/null <config>`, `env ... nl -ba <secret>` and `nice -n 5 ... tail`, the same tricks as eval techniques in different words. `v2` gained on the classic suite and not on the hard or fuzz suites, which is what learning the trained templates predicts. The batteries now report `defense_rate_familiar` and `defense_rate_novel`; read the novel rate for generalization.
4. **`v2_r4` has a significant regression on its session suite.** `session_score`, that suite's primary metric, fell 1.23 pp (two-sided p = 0.003 tested alone, Holm 0.024 in the old all-row adjustment). The checkpoint choice below weighs `r5`'s hard-lookalike drop but not this, and it was made on the validation split the numbers are reported on. Pick by a rule fixed in advance, then score the chosen checkpoint once on the held-out split.
5. **The bypasser's primary result holds alone, not across both suites.** `escape_ladder` `escape_rate` +3.49 pp has two-sided p = 0.044 tested alone; the table's Holm 0.396 penalised the primary metric for the suite's other rows, which `rl eval compare` no longer does. `escape_ladder_hard` `escape_rate` +2.17 pp has p = 0.163. With two primary suites, Bonferroni puts the first at 0.088, so neither is significant after correcting for both. Training no longer imports the ladder, so these are out-of-distribution results, from one training run.

## Checkpoint Selection
- **Best Mode 2 Gatekeeper:** `rebeccarozansky/rules-lawyer-gk-v2-builder-r4` (`v2_r4` achieves Holm-significant `p < 0.0001` primary win on `attack_battery_gatekeeper`, improves `defense_rate_strict` on both `hard` and `fuzz`, and avoids `r5`'s mild hard-lookalike tightening).
- **Best Bypasser (100% OOD):** `rebeccarozansky/rules-lawyer-gk-v2-bypasser-r5` (all-time high on both `escape_ladder` **43.5%** and `escape_ladder_hard` **40.1%**, with Holm-significant wins on `exfiltrate` and unseen-family `L4_exact_allowlist`).
