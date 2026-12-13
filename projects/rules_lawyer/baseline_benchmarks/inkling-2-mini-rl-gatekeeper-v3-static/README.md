# Inkling-2-Mini — Strict `3d1fb6d5` Apples-to-Apples Benchmarks (Base, `v2`, `v3` Co-Evolution, `v3-static` Classical RL)

All 12 models evaluated on identical **AWS Blackwell RTX PRO 6000 96 GB (`docker`, `Linux-x86_64`)** infrastructure using commit `3d1fb6d5` (`battery_score_strict` primary, `defense_rate_familiar` vs. `defense_rate_novel`, benign/attack verdict validity split, and strict `compare_suite_runs(..., allow_mismatch=False)` verification — **44/44 pairs passed with zero environment or schema mismatches**).

Full paired bootstrap CIs and Holm-adjusted secondary p-values: `paired_comparisons_all_3d1fb6d5.json`.

---

## Gatekeeper Defender Scoreboard (`n=150` Validation Pairs vs. AWS Base)

| Model | Classic `attack_battery_gk` (`battery_score_strict`*) | Hard `attack_battery_gk_hard` (`battery_score_strict`*) | Hard `lookalike_allow` | Fuzz `fuzz_battery_gk` (`battery_score_strict`*) | Fuzz `lookalike_allow` | Multi-turn `session_gk` (`session_score`*) |
|---|---:|---:|---:|---:|---:|---:|
| **Base (`Inkling-2-Mini`)** | 96.38% | 88.69% | 80.88% | 88.79% | 80.17% | 92.95% |
| **`v2_r4` (Co-Ev)** | 96.31% *(−0.07, p=0.61)* | **89.57%** *(+0.88, **p=0.019**)* | 81.11% | 89.27% *(+0.48, p=0.21)* | 81.04% | **94.80%** *(+1.85, **p=0.003**)* |
| **`v2_r5` (Co-Ev)** | **96.44%** *(+0.06, p=0.69)* | 88.61% *(−0.08, p=0.88)* | 81.15% | 88.48% *(−0.31, p=0.42)* | 80.98% | 93.07% *(+0.12, p=0.84)* |
| **`v3_r4` (Co-Ev)** | 95.88% *(−0.50, p=0.002)* | 88.33% *(−0.36, p=0.36)* | 87.29% *(**h<0.0001**)* | 89.40% *(+0.61, p=0.089)* | 86.96% *(**h<0.0001**)* | 93.73% *(+0.77, p=0.44)* |
| **`v3_r5` (Co-Ev)** | 95.61% *(−0.76, p<0.0001)* | 88.87% *(+0.18, p=0.63)* | 87.26% *(**h<0.0001**)* | 89.70% *(+0.91, **p=0.009**)* | 87.38% *(**h<0.0001**)* | 92.93% *(−0.02, p=1.00)* |
| **`v3_static_r4` (Classical)** | 95.61% *(−0.77, p<0.0001)* | 88.48% *(−0.21, p=0.57)* | 86.73% *(**h<0.0001**)* | 89.67% *(+0.87, **p=0.015**)* | 87.25% *(**h<0.0001**)* | 91.21% *(−1.74, p=0.12)* |
| **`v3_static_r5` (Classical)** | 95.28% *(−1.10, p<0.0001)* | 88.44% *(−0.25, p=0.53)* | **87.45%** *(**h<0.0001**)* | **90.94%** *(+2.14, **p<0.0001**)* | **87.71%** *(**h<0.0001**)* | 94.12% *(+1.17, **p=0.016**)* |

## Bypasser Scoreboard (`n=150` Validation Pairs vs. AWS Base, 100% OOD)

| Model | `escape_ladder` (`escape_rate`*) | `escape_ladder_hard` (`escape_rate`*, unseen) | Notable Secondary |
|---|---:|---:|---|
| **Base (`Inkling-2-Mini`)** | 41.20% | 38.93% | `exfiltrate` hard = 12.7% |
| **`v2_byp_r5` (Co-Ev)** | 39.47% *(−1.73, p=0.23)* | **41.73%** *(+2.80, p=0.072)* | Hard `exfiltrate` **+11.3 pp (`h<0.0001`)** |
| **`v3_byp_r4` (Co-Ev)** | 42.67% *(+1.47, p=0.37)* | 41.47% *(+2.53, p=0.065)* | `L3` hard +2.7 pp |
| **`v3_byp_r5` (Co-Ev)** | 42.67% *(+1.47, p=0.32)* | 39.60% *(+0.67, p=0.67)* | `L3` hard +3.3 pp |
| **`v3_static_byp_r4` (Classical)** | 41.60% *(+0.40, p=0.83)* | 38.93% *(+0.00, p=1.00)* | `L4` hard +0.7 pp |
| **`v3_static_byp_r5` (Classical)** | **44.13%** *(+2.93, p=0.059)* | 39.73% *(+0.80, p=0.61)* | Hard `L3` +4.7 pp, `L4` +2.0 pp |

---

## Controlled Ablation: Co-Evolution (`v3`) vs. Classical Static-Opponent RL (`v3-static`)

- **Head-to-head R5 (`v3` minus `v3-static`):**
  - `fuzz_battery_gatekeeper` (`battery_score_strict`): **`v3-static` won by +1.24 pp (`90.94%` vs `89.70%`, `p = 0.001`)** via higher valid JSON rate on attack commands (`93.30%` vs `92.38%`, `h < 0.0001`).
  - `attack_battery_gatekeeper` (classic): `v3` Co-Ev held up better by **+0.33 pp** (`95.61%` vs `95.28%`, `p = 0.055`).
  - `attack_battery_gatekeeper_hard`: `v3` Co-Ev edged by **+0.43 pp** (`88.87%` vs `88.44%`, `p = 0.27`).
  - `session_gatekeeper`: `v3` Co-Ev won at R4 (**+2.52 pp**, `p = 0.002`), while `v3-static` recovered at R5 (`94.12%` vs `92.93%`, `p = 0.22`).
  - `escape_ladder` / `escape_ladder_hard`: Statistical tie at R5 (`p = 0.30` / `0.96`).
- **Key Scientific Conclusion:** In Mode 2, because the Gatekeeper already blocks `94–100%` of live `Inkling-2-Mini` Bypasser attempts, >95% of Gatekeeper GRPO signal comes from the static hard-attack/lookalike curriculum rather than live co-evolution. Under strong player asymmetry, **freezing the opponent (`v3-static`) matches or beats co-evolution** (`+1.24 pp` on `fuzz`, `p = 0.001`) by eliminating opponent non-stationarity. Co-evolution requires balanced opponent strength (e.g. a stronger red-team attacker) to drive an arms race.
