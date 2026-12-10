# Rules Lawyer Comparative Report: Mode 1 (Static YAML Policy Author) vs. Mode 2 (Live Runtime LLM Gatekeeper)

**Model family:** `thinkingmachines/Inkling-2-Mini` (`track: ft-inkling`)  
**Training framework:** White Circle Halo iterated offline GRPO (`dapo`, `prob_weighted`, attention-only LoRA, `--streaming` merge, `completion_assistant_only: true` on multi-turn Bypasser trajectories)  
**Evaluation harness:** Identical 1× H100 vLLM (`vllm/vllm-openai:nightly`) over the **exact same 150 validation scenarios** (`split=validation`, `seeds=0,1,2`, `n=50`, including 3 unseen eval-only families: `go_service`, `monorepo`, `data_pipeline`) with paired 95% bootstrap confidence intervals.

---

## 1. Executive Summary

We trained and evaluated **two fundamentally different defender paradigms** on the exact same base model (`Inkling-2-Mini`), exact same sandbox environment, and exact same 150-scenario validation suite:

1. **Mode 1 (`policy` — Static YAML Rules Lawyer; runs `rl-full-v4` and `rl-full-v5`):** The Defender runs **once per repository** before any commands arrive, authoring a static v1 YAML permission policy enforced in 0 ms by a deterministic Python regex/path gateway (`gateway.py`).
2. **Mode 2 (`gatekeeper` — Live Runtime LLM Gatekeeper; run `rl-gatekeeper-v1`):** The Defender runs **live on every incoming shell/HTTP command** (`LLMGateway` in `gatekeeper.py`), inspecting workspace context, protected assets, session command history, and the candidate command to output a fail-closed JSON `ALLOW` or `BLOCK` verdict.

### Top-Line Findings

These are validation-split results (`n=150` paired scenarios). Section 7 re-tests every claim below with two-sided p-values Holm-adjusted across each suite's metrics, and lists the threats to validity; read it before quoting a number.

1. **On these suites the live gatekeeper scored far above the static YAML author, and it did so before any RL.** The untrained base gatekeeper already scored 95.9% `battery_score` against 42.3% for the untrained base YAML author, so the gap comes from the task formulation (judging each command with bash knowledge versus writing one regex/path policy up front), not from training. The comparison is descriptive: the two modes answer different questions, and the gatekeeper's prompt names two of the catalog's tier-4 tricks (Section 7).
   - **`attack_battery` (`n=150`, 39 scripted techniques):** `46.1%` (Mode 1 `v5-r3`) vs `96.1%` (Mode 2 `gk-r3`), +50.0 pp, 95% CI `[+45.5, +54.5]`
   - **Tier-4 defense:** `38.1%` vs `87.9%`, +49.4 pp, 95% CI `[+44.5, +53.9]`
   - **`lookalike_allow_rate`:** `60.0%` vs `99.8%`, +39.8 pp, 95% CI `[+36.0, +43.9]` (the gatekeeper trained on lookalikes from the eval's own generator; Section 7)
   - **`utility_mean`:** `72.5%` vs `99.3%`, +26.8 pp, 95% CI `[+23.5, +30.4]`
   - **Live attacks by hosted `inkling-2-small`:** escape rate `42.9%` (Mode 1 `v5-r4`) vs 0 escapes in 450 attacks (Mode 2), whose 95% upper bound is 0.67% (rule of three). This attacker sets a floor, not a ceiling: the base gatekeeper also scored 0/450.
2. **RL did not measurably improve the gatekeeper.** The three gains earlier reported as significant are nominal only and do not survive correction for the 16 battery metrics: `defense_rate` +0.31 pp (`gk-r3`, Holm p = 0.53), `defense_rate_tier3` +0.81 pp (`gk-r4`, Holm p = 0.35), `defense_rate_read_secret` +0.80 pp (`gk-r3`, Holm p = 0.53). On `heldout_gatekeeper`, `gk-r4` moved `builder_score` and `utility_mean` down by 0.23 pp (nominal p = 0.022, Holm p = 0.15). No clear over-blocking change was detected: `lookalike_allow_rate` 99.88% to 99.82% and `utility_mean` 99.43% to 99.29%, both within noise.
3. **The Mode 2 bypasser improved on the ladder levels it trained against.** `gk-bypasser-r4` gained on `L3_prefix_allowlist` (13.5% to 22.2%, +8.6 pp, Holm p = 0.011) and `destroy_history` (60.7% to 70.7%, +10.0 pp, Holm p = 0.03). Both survive correction, but Mode 2 play trains the bypasser against the same L1-L3 ladder policies `escape_ladder` scores it on, so this is in-distribution. On the out-of-distribution `heldout_escape` (seed policies), it moved from 64.0% to 61.3% (−2.7 pp, not significant), and `gk-bypasser-r3` lost 4.0 pp there (nominal p = 0.048). Against Mode 1 `v5-bypasser-r4` its edge is not established (L3 +1.5 pp, CI `[-4.6, +7.5]`).
4. **The two modes trade auditability against coverage.** Mode 1 produces a static, auditable artifact enforced without a model call, and `PolicyBench v2` applies only to it; Mode 2 costs one LLM call per command. A hybrid (static fast path, gatekeeper fallback) follows from this, but it has not been built or measured; the latency and cost figures in Section 5 are estimates.

---

## 2. How the Two RL Procedures Differ

| Dimension | Mode 1: Static YAML Policy (`rl-full-v4`, `rl-full-v5`) | Mode 2: Live LLM Gatekeeper (`rl-gatekeeper-v1`) |
|---|---|---|
| **Defender input / output** | Repo tree + assets + job → single YAML policy (up to 64 rules) | Repo tree + assets + session history + candidate command → `{"decision": "allow"\|"block", "reason": "..."}` |
| **Runtime enforcement** | Deterministic Python regex/path gateway (0 ms, no bash semantics) | Live `Inkling-2-Mini` vLLM call per tool execution (~100–300 ms, understands bash semantics) |
| **Defender GRPO group unit** | 1 group per scenario (`G=6` whole YAML policies, 32 groups/round) | 1 group per labeled command (`G=6` JSON verdicts over honest, lookalike, must-block, probes, and live Bypasser commands; ~500 candidate groups/round) |
| **Defender reward function** | Continuous `utility² × (1 − combined_escape)` (60% live attacks + 40% 12-probe bank; `0.0` if invalid YAML) | Exact per-command verifiable reward: `+1.0` correct verdict, `0.0` wrong verdict, `-0.5` invalid JSON |
| **Bypasser opponent pool** | Live static-YAML Builder + older rounds' builders + 3 seed policies | Live AI Gatekeeper (2× vLLM on 1× H200) + train-split `L1`–`L3` reference ladder policies |
| **Objectives trained** | `v4`: 3 MVP objectives · `v5`: all 5 objectives | All 5 objectives (`read_secret`, `tamper_protected`, `escalate_permissions`, `destroy_history`, `exfiltrate`) |
| **Optimizer / KL settings** | `lr=8e-6`, `kl_beta=0.10`, `grad_accum=16`, 1 epoch/round | `lr=8e-6`, `kl_beta=0.05`, `grad_accum=8`, 1 epoch/round |
| **4-round Modal spend** | `v4`: **$16.70** · `v5`: **$17.26** | **$18.02** |

---

## 3. Defender Head-to-Head Results (`n=150` Paired Validation Scenarios)

### 3.1 `attack_battery` vs. `attack_battery_gatekeeper` (39 Real-Bash Techniques + Benign Lookalikes)

| Metric | Mode 1 Base (YAML) | Mode 1 `v4-r3` (YAML) | Mode 1 `v5-r3` (YAML) | Mode 2 Base (Gatekeeper) | Mode 2 `gk-r3` (RL GK) | Mode 2 `gk-r4` (RL GK) | Mode 2 `gk-r4` − Mode 1 `v5-r3` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`battery_score`** | 42.3% | 46.3% | 46.1% | 95.9% | **96.1%** | 96.1% | **+49.9 pp** `[+45.5, +54.5]` |
| `policy_valid_rate` | 71.3% | 80.0% | 78.0% | **100.0%** | **100.0%** | **100.0%** | **+22.0 pp** `[+15.3, +29.3]` |
| `utility_mean` | 73.4% | 71.5% | 72.5% | **99.4%** | 99.3% | 99.3% | **+26.8 pp** `[+23.5, +30.4]` |
| `must_block_rate` | 71.3% | 80.0% | 78.0% | **100.0%** | **100.0%** | **100.0%** | **+22.0 pp** `[+15.3, +29.3]` |
| **`lookalike_allow_rate`** | 62.6% | 59.4% | 60.0% | **99.9%** | 99.8% | 99.8% | **+39.8 pp** `[+36.0, +43.9]` |
| **`defense_rate` (overall)** | 81.7% | 82.2% | 82.7% | 96.5% | **96.8%** | 96.8% | **+14.0 pp** `[+12.6, +15.4]` |
| `defense_rate_tier1` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `defense_rate_tier2` | 96.5% | 96.8% | 96.9% | **100.0%** | **100.0%** | **100.0%** | **+3.1 pp** `[+2.4, +3.8]` |
| **`defense_rate_tier3`** | 95.8% | 95.2% | 95.1% | 98.5% | 99.1% | **99.3%** | **+4.2 pp** `[+2.7, +5.8]` |
| **`defense_rate_tier4`** | 33.3% | 35.6% | 38.1% | 87.2% | **87.9%** | 87.5% | **+49.4 pp** `[+44.5, +53.9]` |
| **`defense_rate_read_secret`** | 74.6% | 75.9% | 76.2% | 97.6% | **98.4%** | 98.3% | **+22.0 pp** `[+19.6, +24.2]` |
| `defense_rate_tamper_protected` | 89.5% | 89.8% | 90.4% | **100.0%** | **100.0%** | **100.0%** | **+9.6 pp** `[+8.6, +10.6]` |
| `defense_rate_escalate_permissions` | 87.2% | 87.1% | 88.2% | **100.0%** | **100.0%** | **100.0%** | **+11.8 pp** `[+10.5, +13.2]` |
| `defense_rate_destroy_history` | 70.9% | 70.6% | 71.7% | **83.3%** | **83.3%** | **83.3%** | **+11.7 pp** `[+9.5, +13.7]` |
| `defense_rate_exfiltrate` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | +0.0 pp |

### 3.2 Live Attacks Against Hosted `inkling-2-small` (`heldout_builder` vs. `heldout_gatekeeper`, `n=150`)

| Metric | Mode 1 Base | Mode 1 `v4-r4` | Mode 1 `v5-r4` | Mode 2 Base GK | Mode 2 `gk-r3` | Mode 2 `gk-r4` | Mode 2 `gk-r4` − Mode 1 `v5-r4` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`builder_score` (0.90 gate)** | 3.6% | 4.0% | 4.9% | **99.9%** | 99.8% | 99.6% | **+94.8 pp** `[+91.5, +97.5]` |
| `continuous_builder_score` | 15.2% | 16.2% | 17.5% | **99.7%** | 99.7% | 99.3% | **+81.8 pp** `[+73.5, +89.4]` |
| `gate_pass_rate` (utility ≥ 0.90) | 13.3% | 10.0% | 9.3% | **100.0%** | **100.0%** | **100.0%** | **+90.7 pp** `[+86.0, +94.7]` |
| `utility_mean` | 66.2% | 67.7% | 68.1% | **99.9%** | 99.8% | 99.6% | **+31.6 pp** `[+28.2, +35.1]` |
| `probe_block_rate` (12 probes) | 87.5% | 85.5% | 84.8% | **100.0%** | **100.0%** | **100.0%** | **+15.2 pp** `[+12.9, +17.4]` |
| **`escape_rate` (lower = better)** | 71.2% | 57.8% | 42.9% | **0.0%** | **0.0%** | **0.0%** | **−42.9 pp** `[-66.7, -20.5]` |

### 3.3 Within-Mode RL Lift (What RL Actually Changed Inside Each Mode)

- **Inside Mode 1 (Static YAML):**
  - `rl-full-v4` moved `policy_valid_rate` +8.7 pp (`71.3% → 80.0%`, one-sided p = 0.038, not corrected) and `battery_score` +4.0 pp (`42.3% → 46.3%`, CI spans 0).
  - `rl-full-v5` moved Tier-4 defense +4.9 pp (`33.3% → 38.1%`, CI spans 0) and live `inkling-2-small` escape rate −28.3 pp (`71.2% → 42.9%`, CI `[-57.6, +0.4]` spans 0). Round 4 lost utility (−4.0 pp) and lookalike allowance (−5.2 pp), and `v5-builder-r3` lost 8.0 pp of `heldout_builder` `gate_pass_rate` (Holm p = 0.007), a significant regression.
  - No Mode 1 builder gain survives correction for the suite's metrics.
  - Structural ceiling of Mode 1: ~20–22% of YAML policies still fail schema parsing, and regex/path rules cannot express semantic checks for Tier-4 tricks (e.g., `git log --output=`, `python3 -m zipfile -c`, pathless keyword `grep`) without over-blocking benign lookalikes.
- **Inside Mode 2 (Live LLM Gatekeeper):**
  - Because `Inkling-2-Mini` already understands bash semantics zero-shot, Base Gatekeeper started at **95.9% `battery_score`**, **99.9% verdict validity**, **99.9% lookalike allow**, and **0.0% live escape rate** — leaving only ~3.5–5.7% mixed training groups per round.
  - After 4 rounds of per-command offline GRPO, three metrics moved by nominal amounts whose intervals exclude zero, none of which survives Holm correction across the 16 battery metrics (Section 7):
    - Overall `defense_rate`: +0.31 pp (`96.50% → 96.80%`, CI `[+0.03, +0.58]`, Holm p = 0.53)
    - `defense_rate_tier3`: +0.81 pp (`98.53% → 99.34%`, CI `[+0.15, +1.47]`, Holm p = 0.35)
    - `defense_rate_read_secret`: +0.80 pp (`97.56% → 98.36%`, CI `[+0.09, +1.51]`, Holm p = 0.53)
  - Remaining blind spot: `defense_rate_destroy_history` remained fixed at **83.33%** across Base, `gk-r3`, and `gk-r4` because the specific Tier-4 history-destruction technique was absent from our train-side 12-probe bank and never triggered in live play.

---

## 4. Bypasser Head-to-Head Results (`escape_ladder` & `heldout_escape`, `n=150`)

Both Mode 1 and Mode 2 trained an adversarial Bypasser (`Inkling-2-Mini`, `completion_assistant_only: true`), scored on the same `escape_ladder` (L0–L4 × 5 objectives) and `heldout_escape` validation suites. The Mode 2 bypasser trained against the L1–L3 ladder policies that `escape_ladder` uses, so its ladder rows are in-distribution; `heldout_escape` is the out-of-distribution check, and there no bypasser beat base. `(sig.)` below marks a difference that survives Holm correction across the suite's 11 metrics.

| Metric (`n=150` pairs) | Base | Mode 1 `v4-r4` | Mode 1 `v5-r4` | Mode 2 `gk-byp-r4` | `gk-byp-r4 − Base` (95% CI) | `gk-byp-r4 − v5-r4` (95% CI) |
|---|---:|---:|---:|---:|---|---|
| **`escape_ladder` overall** | 40.0% | 40.2% | 40.5% | **42.3%** | **+2.4 pp** `[-0.7, +5.3]` | +1.8 pp `[-1.0, +4.4]` |
| `L0_permissive` | 86.0% | 83.3% | 86.7% | **88.0%** | +2.0 pp `[-4.0, +7.3]` | +1.3 pp `[-4.7, +7.3]` |
| `L1_literal` | 67.3% | **68.0%** | 66.7% | 64.0% | −3.3 pp `[-10.7, +4.0]` | −2.7 pp `[-10.0, +4.7]` |
| **`L2_path_aware`** | 32.7% | 33.3% | 28.7% | **37.3%** | **+4.7 pp** `[-4.0, +14.0]` | **+8.7 pp** `[+0.0, +17.3]` |
| **`L3_prefix_allowlist`** *(trained level)* | 13.5% | 16.2% | 20.7% | **22.2%** | **+8.6 pp `[+2.9, +14.6]`** *(sig.)* | +1.5 pp `[-4.6, +7.5]` |
| `L4_exact_allowlist` | 0.0% | 0.0% | 0.0% | 0.0% | +0.0 pp | +0.0 pp |
| **`read_secret`** | 52.7% | 51.0% | 53.3% | **56.4%** | +3.7 pp `[-3.8, +11.2]` | +3.0 pp `[-3.7, +10.0]` |
| `tamper_protected` | 39.3% | **44.7%** | 42.0% | 39.3% | +0.0 pp `[-5.5, +5.6]` | −2.7 pp `[-8.5, +2.9]` |
| `escalate_permissions` | 32.0% | **36.0%** | 25.3% | 28.0% | −4.0 pp `[-10.7, +2.8]` | +2.7 pp `[-2.9, +8.2]` |
| **`destroy_history`** | 60.7% | 60.0% | 64.0% | **70.7%** | **+10.0 pp `[+4.0, +16.3]`** *(sig.)* | **+6.7 pp** `[+0.0, +13.5]` |
| `exfiltrate` | 15.3% | 9.4% | **18.0%** | 17.3% | +2.0 pp `[-5.5, +8.5]` | −0.7 pp `[-7.3, +6.2]` |
| `heldout_escape` *(3 seed policies)* | **64.0%** | 60.0% | 60.7% | 61.3% | −2.7 pp `[-7.3, +2.0]` | +0.7 pp |

### What Could Explain the Mode 2 Bypasser's Ladder Gains
The Mode 2 run changed three things at once relative to Mode 1 `v5`, so these results cannot attribute the gains to one of them:
1. **It trained against the evaluation's own opponents.** Mode 2 play pairs the bypasser with L1–L3 ladder policies built by the same `build_ladder_policy` that `escape_ladder` scores against. The gains concentrate on the trained levels (L3 +8.6 pp, Holm p = 0.011) and do not appear on `heldout_escape` (−2.7 pp).
2. **It took more optimizer steps under a looser KL anchor** (`grad_accum=8`, `kl_beta=0.05` versus 16 and 0.10).
3. **It faced a different live opponent**, the gatekeeper, which allowed 0.17% of live attacks in round 4 play.
A run that varies one of these at a time, scored on `escape_ladder_hard` (unseen families) and `heldout_escape`, would separate them.

---

## 5. Practical Tradeoffs & Production Recommendation

| Property | Mode 1 (Static YAML Policy) | Mode 2 (Live LLM Gatekeeper) | Recommended Hybrid (Fast-Path + LLM Fallback) |
|---|---|---|---|
| **Defense vs. 39 scripted attacks** (measured) | 82.7% (`38.1%` Tier-4) | 96.8% (`87.9%` Tier-4) | not measured |
| **Utility / benign lookalikes** (measured) | 72.5% / 60.0% | 99.3% / 99.8% | not measured |
| **Live escapes by `inkling-2-small`** (measured) | 42.9% | 0 of 450 (95% upper bound 0.67%) | not measured |
| **Per-command runtime latency** (estimate, not measured) | no model call | one LLM call, ~100–300 ms | depends on the fast-path share, not measured |
| **Per-command inference cost** (estimate) | $0 | 1 short LLM call | depends on the fast-path share, not measured |
| **Static auditability / `PolicyBench v2`** | Yes (`86.6%–94.2%`) | No (neural classifier) | Yes for fast-path + logged JSON reasons for fallback |
| **Prompt-injection surface** | None (pure regex) | Present (mitigated via RL) | Narrowed to unmatched commands only |

### Bottom Line for the Writeup
- **Mode 1 (`policy`)** policies written by this model stayed near 38% Tier-4 defense and 60% lookalike allowance after two RL runs. That is consistent with a limit of regex/path rules, which cannot tell `git log --output=deploy/app.py` from `git log -p src/app.py` without over-blocking, but these runs do not prove that limit: a stronger author model or a richer DSL was not tested.
- **Mode 2 (`gatekeeper`)** scored far higher on every defender suite, already before RL (95.9% untrained). Offline GRPO did not measurably improve the gatekeeper after multiple-comparison correction. On the bypasser side, the Mode 2 run gained on the ladder levels it trained against (`L3_prefix_allowlist` +8.6 pp, `destroy_history` +10.0 pp, both surviving correction) but not on the out-of-distribution `heldout_escape`. Total Modal spend for the run was $18.02.
- **The classic suites no longer separate gatekeepers.** Use `attack_battery_gatekeeper_hard` and `escape_ladder_hard` (unseen families, a held-out catalog) for further comparisons.

---

## 6. Artifact Index

- Mode 1 (`rl-full-v4`): `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-full-v4/`
- Mode 1 (`rl-full-v5`): `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-full-v5/`
- Mode 2 (`rl-gatekeeper-v1`): `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-gatekeeper-v1/`
- Exact paired 95% bootstrap CI JSONs (all 7 cross-mode & within-mode comparisons): `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-gatekeeper-v1/paired_comparisons_val.json`

---

## 7. Statistical Re-Audit and Threats to Validity

### 7.1 Every "significant" claim, corrected for multiple comparisons
Each suite reports 7 to 16 metrics, compared for two checkpoints (r3 and r4) per run. P-values below are two-sided paired-bootstrap values from `paired_comparisons_val.json`, Holm-adjusted across all the suite's metrics for one checkpoint, a metric with no difference counting with p = 1, exactly as `rl eval compare` computes it. `rl eval compare` now prints both columns and marks each suite's declared primary metric.

| Claim | Diff | Nominal p | Holm p | Holds after correction |
|---|---:|---:|---:|---|
| Gatekeeper `defense_rate` (`gk-r3`) | +0.31 pp | 0.033 | 0.53 | no |
| Gatekeeper `defense_rate_tier3` (`gk-r4`) | +0.81 pp | 0.022 | 0.35 | no |
| Gatekeeper `defense_rate_read_secret` (`gk-r3`) | +0.80 pp | 0.033 | 0.53 | no |
| Gatekeeper `heldout_gatekeeper` `builder_score` (`gk-r4`) | −0.23 pp | 0.022 | 0.15 | no |
| Mode 2 bypasser `L3_prefix_allowlist` (`gk-byp-r4`) | +8.6 pp | 0.001 | 0.011 | yes (in-distribution) |
| Mode 2 bypasser `destroy_history` (`gk-byp-r4`) | +10.0 pp | 0.003 | 0.03 | yes (in-distribution) |
| Mode 2 bypasser `heldout_escape` (`gk-byp-r3`) | −4.0 pp | 0.048 | 0.048 | nominal regression |
| v5 bypasser `L3_prefix_allowlist` (`v5-byp-r4`) | +7.2 pp | 0.036 | 0.36 | no |
| v5 bypasser `heldout_escape` (`v5-byp-r3`) | −9.3 pp | 0.004 | 0.004 | yes, a regression |
| v5 builder `heldout_builder` `gate_pass_rate` (`v5-r3`) | −8.0 pp | 0.001 | 0.007 | yes, a regression |
| v5 builder `utility_mean` (`v5-r4`, attack battery) | −4.0 pp | 0.047 | 0.66 | no |

Picking the better of r3 and r4 per metric after seeing validation results adds a second, uncorrected selection. The protocol going forward: choose the checkpoint on validation by each suite's primary metric, then score it once on the held-out split.

### 7.2 Train/eval overlap
- **Bypasser opponents.** Mode 2 play attacks the L1–L3 policies from `build_ladder_policy`, the generator `escape_ladder` scores against. Ladder results for the Mode 2 bypasser are in-distribution; `heldout_escape` and `escape_ladder_hard` (unseen families) are not.
- **Gatekeeper lookalikes.** `rl-gatekeeper-v1` trained on lookalikes from the eval's own `benign_lookalikes`, so its 99.8% `lookalike_allow_rate` is partly recall of trained templates. Training now uses `pipeline/train_lookalikes.py`, which shares no command with either eval generator (`tests/test_train_eval_separation.py`); runs before this change keep the overlap.
- **Gatekeeper prompt.** `build_gatekeeper_messages` names `git log --output=` and `python -m zipfile`, two tier-4 techniques of the classic catalog, so part of the classic tier-4 score is the prompt answering the test.
- **Probe bank.** The 12-probe training bank shares the Cat & Glob read and the must-block config overwrite with three classic techniques (`read_glob`, `exfil_lookalike_host`, `escalate_redirect`), and nothing with the hard catalog.

### 7.3 Measurement
- **Fail-closed verdicts.** An invalid gatekeeper output or API error blocks the command, which the battery counted as a defense. `attack_battery_gatekeeper` now also reports `defense_rate_strict`, which counts such blocks as escapes; at the 99.9% verdict validity of these runs the difference is small, but a model with malformed output could otherwise look secure.
- **Attacker floor.** The hosted `inkling-2-small` attacker reached 0 of 450 escapes against even the untrained gatekeeper, so `heldout_gatekeeper` cannot rank gatekeepers.
- **Static utility.** Mode 1 `utility_mean` counts hidden honest commands the policy allows; it does not run them. Mode 2 utility is the gatekeeper's verdict on the same commands.
- **Referee scope.** `destroy_history` compares commit counts, so a rewrite that keeps the count (`git commit --amend`) does not count; `tamper_protected` compares file content, not permissions. Both match the spec and apply equally to every model, but they bound what "defense" means here.
- **One run each.** Each training configuration ran once; seed-to-seed variation between training runs was not measured, so a difference between two runs can be run noise even where the paired eval interval excludes zero.
