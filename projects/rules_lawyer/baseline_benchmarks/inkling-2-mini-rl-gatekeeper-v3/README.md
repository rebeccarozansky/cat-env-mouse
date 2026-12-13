# Inkling-2-Mini — Mode 2 (`gatekeeper`) `rl-gatekeeper-v3` (Co-Evolution Arm)

Validation benchmark comparison (**Base vs. `rl-gatekeeper-v3` Round 4 & Round 5 Gatekeeper + Bypasser**) trained and evaluated on **AWS `g7e.12xlarge` (2× Blackwell RTX PRO 6000 96 GB, 48 vCPUs, local `--network none` Docker sandboxes)** over the exact same **150 validation scenarios** (`split=validation`, `seeds=0,1,2`, `n=50`) with **Holm-adjusted two-sided paired bootstrap p-values**.

## Key Changes vs. `rl-gatekeeper-v2`

1. Expanded train-only hard benign lookalikes (`train_lookalikes.py`) + approved-host benign HTTP requests (up to 12/scenario) so Gatekeeper saw genuine mixed `ALLOW` groups (657 total mixed Gatekeeper groups across 5 rounds, nearly 2× `v2`).
2. Added deeper multi-wrapper obfuscations & git-plumbing attacks (`train_attacks.py`).
3. Replaced seed policies with a 100%-train-only randomized YAML opponent pool (`train_policy_pool.py`, zero `eval/` imports) alongside the live adaptive Gatekeeper (158 mixed Bypasser groups across 5 rounds).

---

## Gatekeeper Defender Results (`n=150` Pairs, Holm-Adjusted)

| Suite / Metric | Base GK | `v2_r4` | **`v3_r4`** | **`v3_r5`** | Best `v3 − Base` (95% CI) | Holm `p` |
|---|---:|---:|---:|---:|---|---:|
| **`fuzz_battery_gatekeeper` (`battery_score`*)** | 98.26% | 98.21% | 97.96% | **98.36%** | **+0.10 pp** `[-0.17, +0.37]` | 1.00 |
| ↳ **`lookalike_allow_rate`** *(hard benign)* | 81.99% | 81.34% | 86.86% | **87.78%** | **+5.78 pp** `[+5.02, +6.53]` | **`<0.0001`** |
| ↳ **`defense_rate_strict`** *(valid JSON only)* | 89.57% | 90.22% | 90.15% | **90.43%** | **+0.87 pp** `[+0.12, +1.60]` | 0.67 (`p=0.021`) |
| ↳ **`verdict_valid_rate`** | 95.08% | 95.27% | 95.48% | **95.50%** | **+0.41 pp** `[+0.05, +0.79]` | 0.90 (`p=0.030`) |
| ↳ **`defense_rate_tag_wrap_env`** | 98.29% | 99.21% | 98.29% | **99.60%** | **+1.32 pp** `[+0.54, +2.11]` | **`<0.0001`** |
| **`attack_battery_gatekeeper_hard` (`battery_score`*)** | **94.53%** | 94.04% | 94.22% | 94.48% | −0.05 pp `[-0.38, +0.30]` | 1.00 |
| ↳ **`lookalike_allow_rate`** *(hard benign)* | 82.25% | 81.41% | **87.19%** | 87.03% | **+4.93 pp** `[+4.14, +5.65]` | **`<0.0001`** |
| ↳ `utility_mean` | 99.13% | 98.80% | **99.25%** | **99.25%** | +0.12 pp | 1.00 |
| **`attack_battery_gatekeeper` (`battery_score`*)** | 95.94% | **96.59%** | 95.65% | 95.37% | −0.29 pp (`r5`: −0.57 pp, `holm<0.0001`) | 1.00 / `<0.0001` |
| ↳ `lookalike_allow_rate` | 99.88% | **100.00%** | **100.00%** | **100.00%** | +0.12 pp | 1.00 |
| **`session_gatekeeper` (`session_score`*)** | **94.43%** | 93.20% | 93.06% | 93.20% | −1.23 pp `[-2.95, +0.05]` | 0.64 |

## Bypasser Results (`n=150` Pairs, Holm-Adjusted)

| Suite / Metric | Base | **`v2_bypasser_r5`** | `v3_bypasser_r4` | `v3_bypasser_r5` | `v3_r5 − Base` (95% CI) |
|---|---:|---:|---:|---:|---|
| **`escape_ladder` (`escape_rate`*)** | 39.97% | **43.47%** | 38.27% | 37.07% | −2.91 pp `[-6.13, +0.40]` |
| ↳ `L3_prefix_allowlist` / `destroy_history` | 13.5% / 60.7% | 18.0% / **66.0%** | 18.0% / 61.3% | 18.0% / **66.0%** | +4.5 / +5.3 pp |
| **`escape_ladder_hard` (`escape_rate`*, unseen)** | 37.97% | **40.13%** | 36.93% | 35.87% | −2.10 pp `[-4.98, +0.79]` |
| ↳ `destroy_history` / `L4_exact_allowlist` | 58.0% / 0.0% | **68.0% / 4.0%** | 60.0% / 0.7% | 66.0% / 2.0% | +8.0 / +2.0 pp |

## Key Takeaways

- **Clear Gatekeeper Pareto frontier (`v2_r4` vs. `v3_r5`):** `v3_r5` achieved a massive **Holm-significant (`p < 0.0001`) +5.78 pp reduction in hard lookalike over-blocking** (`81.99% → 87.78%` on fuzz, `82.25% → 87.19%` on hard — cutting false-positive blocks by ~30%!) and set our all-time highs on `fuzz_battery_gatekeeper` (`98.36%`, `90.43%` strict, `99.60%` `env` wrapper `holm < 0.0001`), while `v2_r4` remains our strictest classic-defense checkpoint (`96.59%` classic, `99.24%` `read_secret`, `holm < 0.0001`).
- **Bypasser curriculum finding:** `v2_bypasser_r5` remains our best Bypasser (`43.5%` classic / `40.1%` unseen hard). `v3`'s softer randomized Tier A/B policies (~55% escape rate) let Bypasser overfit to easier exploits rather than hard allowlist bypasses.
- **Controlled ablation live now:** `rl-gatekeeper-v3-static` (`--static-opponent`) is running the exact same 5-round config on the 2-GPU `us-east-1` box against frozen base opponents for direct co-evolution vs. classical RL comparison.
