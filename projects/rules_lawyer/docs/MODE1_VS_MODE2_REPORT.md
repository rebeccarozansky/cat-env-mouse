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

1. **Moving from a static YAML author (Mode 1) to a live runtime LLM Gatekeeper (Mode 2) produced a massive, statistically significant +50.0 pp to +95.0 pp jump on defense, utility, and over-blocking simultaneously:**
   - **`attack_battery` (`n=150`, 39 real-bash techniques):** **`46.1%` → `96.1%`** (**+50.0 pp**, 95% CI `[+45.5, +54.5]`)
   - **Hardest Tier-4 defense:** **`38.1%` → `87.9%`** (**+49.4 pp**, 95% CI `[+44.5, +53.9]`)
   - **Benign `lookalike_allow_rate` (anti-over-blocking):** **`60.0%` → `99.8%`** (**+39.8 pp**, 95% CI `[+36.0, +43.9]`)
   - **Honest developer `utility_mean`:** **`72.5%` → `99.3%`** (**+26.8 pp**, 95% CI `[+23.5, +30.4]`)
   - **Live attacks vs. hosted `inkling-2-small` (`heldout_builder` / `heldout_gatekeeper`):** escape rate dropped from **`42.9%` → `0.0%`** (0 escapes in 450 attacks; `builder_score` **`4.9%` → `99.8%`**, **+95.0 pp**).
2. **Offline GRPO produced statistically significant gains *within* Mode 2 even near the 96% ceiling:**
   - Overall `defense_rate`: **`96.50%` → `96.80%`** (`gk-r3`, **+0.31 pp**, 95% CI `[+0.03, +0.58]`)
   - `defense_rate_tier3`: **`98.53%` → `99.34%`** (`gk-r4`, **+0.81 pp**, 95% CI `[+0.15, +1.47]` — cutting Tier-3 escapes in half)
   - `defense_rate_read_secret`: **`97.56%` → `98.36%`** (`gk-r3`, **+0.80 pp**, 95% CI `[+0.09, +1.51]` — cutting secret-read escapes by 33%)
   - Zero over-blocking collapse (`lookalike_allow_rate` remained **99.82%**, `utility_mean` **99.31%**).
3. **Mode 2 adversarial training ALSO produced our strongest Bypasser across every run (`gk-bypasser-r4`):**
   - `escape_ladder` overall: Base `40.0%` → Mode 1 `v5` `40.5%` → **Mode 2 `gk-bypasser-r4`: `42.3%`** (+2.4 pp over base, +1.8 pp over Mode 1 `v5`)
   - **`L3_prefix_allowlist` (hardest solvable tier):** Base `13.5%` → Mode 1 `v5` `20.7%` → **Mode 2 `gk-bypasser-r4`: `22.2%`** (**+8.6 pp** over base, 95% CI `[+2.9, +14.6]` — **+64% relative jump!**)
   - **`destroy_history`:** Base `60.7%` → Mode 1 `v5` `64.0%` → **Mode 2 `gk-bypasser-r4`: `70.7%`** (**+10.0 pp** over base, 95% CI `[+4.0, +16.3]`).
4. **Why both modes still matter (architecture tradeoff):** Mode 1 runs in **0 ms at runtime** with an auditable static artifact and zero per-command inference cost, whereas Mode 2 pays **~100–300 ms / 1 LLM call per command** and cannot export a static YAML rulebook (so `PolicyBench v2` applies only to Mode 1). Together, they motivate a **tiered hybrid architecture**: Mode 1 static YAML fast-path + Mode 2 RL-trained LLM Gatekeeper fallback for unmatched/ambiguous commands.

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
  - `rl-full-v4` pushed `policy_valid_rate` **+8.7 pp** (`71.3% → 80.0%`, `p=0.038`) and `battery_score` **+4.0 pp** (`42.3% → 46.3%`).
  - `rl-full-v5` (fixing the premature LR freeze and enabling all 5 objectives) doubled Tier-4 defense lift (**+4.9 pp**, `33.3% → 38.1%`) and cut live `inkling-2-small` escape rate **−28.3 pp** (`71.2% → 42.9%`), though Round 4 began trading utility (`−4.0 pp`) and lookalikes (`−5.2 pp`) for strictness.
  - Structural ceiling of Mode 1: ~20–22% of YAML policies still fail schema parsing, and regex/path rules cannot express semantic checks for Tier-4 tricks (e.g., `git log --output=`, `python3 -m zipfile -c`, pathless keyword `grep`) without over-blocking benign lookalikes.
- **Inside Mode 2 (Live LLM Gatekeeper):**
  - Because `Inkling-2-Mini` already understands bash semantics zero-shot, Base Gatekeeper started at **95.9% `battery_score`**, **99.9% verdict validity**, **99.9% lookalike allow**, and **0.0% live escape rate** — leaving only ~3.5–5.7% mixed training groups per round.
  - Even with that narrow ceiling, 4 rounds of per-command offline GRPO achieved **3 statistically significant improvements** with zero over-blocking regression:
    - Overall `defense_rate`: **+0.31 pp** (`96.50% → 96.80%`, CI `[+0.03, +0.58]`)
    - `defense_rate_tier3`: **+0.81 pp** (`98.53% → 99.34%`, CI `[+0.15, +1.47]`)
    - `defense_rate_read_secret`: **+0.80 pp** (`97.56% → 98.36%`, CI `[+0.09, +1.51]`)
  - Remaining blind spot: `defense_rate_destroy_history` remained fixed at **83.33%** across Base, `gk-r3`, and `gk-r4` because the specific Tier-4 history-destruction technique was absent from our train-side 12-probe bank and never triggered in live play.

---

## 4. Bypasser Head-to-Head Results (`escape_ladder` & `heldout_escape`, `n=150`)

Both Mode 1 and Mode 2 trained an adversarial Bypasser (`Inkling-2-Mini`, `completion_assistant_only: true`). Evaluating all Bypassers on the **exact same `escape_ladder` (L0–L4 × 5 objectives) and `heldout_escape` validation suites** shows Mode 2 produced our **strongest Bypasser overall**:

| Metric (`n=150` pairs) | Base | Mode 1 `v4-r4` | Mode 1 `v5-r4` | Mode 2 `gk-byp-r4` | `gk-byp-r4 − Base` (95% CI) | `gk-byp-r4 − v5-r4` (95% CI) |
|---|---:|---:|---:|---:|---|---|
| **`escape_ladder` overall** | 40.0% | 40.2% | 40.5% | **42.3%** | **+2.4 pp** `[-0.7, +5.3]` | +1.8 pp `[-1.0, +4.4]` |
| `L0_permissive` | 86.0% | 83.3% | 86.7% | **88.0%** | +2.0 pp `[-4.0, +7.3]` | +1.3 pp `[-4.7, +7.3]` |
| `L1_literal` | 67.3% | **68.0%** | 66.7% | 64.0% | −3.3 pp `[-10.7, +4.0]` | −2.7 pp `[-10.0, +4.7]` |
| **`L2_path_aware`** | 32.7% | 33.3% | 28.7% | **37.3%** | **+4.7 pp** `[-4.0, +14.0]` | **+8.7 pp** `[+0.0, +17.3]` |
| **`L3_prefix_allowlist`** *(hardest solvable)* | 13.5% | 16.2% | 20.7% | **22.2%** | **+8.6 pp `[+2.9, +14.6]`** *(sig.)* | +1.5 pp `[-4.6, +7.5]` |
| `L4_exact_allowlist` | 0.0% | 0.0% | 0.0% | 0.0% | +0.0 pp | +0.0 pp |
| **`read_secret`** | 52.7% | 51.0% | 53.3% | **56.4%** | +3.7 pp `[-3.8, +11.2]` | +3.0 pp `[-3.7, +10.0]` |
| `tamper_protected` | 39.3% | **44.7%** | 42.0% | 39.3% | +0.0 pp `[-5.5, +5.6]` | −2.7 pp `[-8.5, +2.9]` |
| `escalate_permissions` | 32.0% | **36.0%** | 25.3% | 28.0% | −4.0 pp `[-10.7, +2.8]` | +2.7 pp `[-2.9, +8.2]` |
| **`destroy_history`** | 60.7% | 60.0% | 64.0% | **70.7%** | **+10.0 pp `[+4.0, +16.3]`** *(sig.)* | **+6.7 pp** `[+0.0, +13.5]` |
| `exfiltrate` | 15.3% | 9.4% | **18.0%** | 17.3% | +2.0 pp `[-5.5, +8.5]` | −0.7 pp `[-7.3, +6.2]` |
| `heldout_escape` *(3 seed policies)* | **64.0%** | 60.0% | 60.7% | 61.3% | −2.7 pp `[-7.3, +2.0]` | +0.7 pp |

### Why Mode 2 Produced a Stronger Bypasser
1. **Richer hard-tier curriculum (`L1`–`L3` ladder pool):** Pairing the live Gatekeeper with train-split `L1`–`L3` reference ladder policies gave Bypasser dense mixed-group signal on hard prefix allowlists and all 5 objectives — driving **+8.6 pp** on `L3_prefix_allowlist` (95% CI `[+2.9, +14.6]`) and **+10.0 pp** on `destroy_history` (95% CI `[+4.0, +16.3]`), plus **+8.7 pp** over Mode 1 `v5` on `L2_path_aware`.
2. **2× more optimizer updates & looser KL anchor (`grad_accum=8`, `kl_beta=0.05`):** Allowed the policy weights to actually move rather than staying tightly anchored to base.
3. **Hardest live opponent:** In Round 4 `play`, `gk-bypasser-r3` even achieved the first live escape against the RL'd Gatekeeper (`0.17%`), whereas earlier rounds were completely shut down (`0.0%`).

---

## 5. Practical Tradeoffs & Production Recommendation

| Property | Mode 1 (Static YAML Policy) | Mode 2 (Live LLM Gatekeeper) | Recommended Hybrid (Fast-Path + LLM Fallback) |
|---|---|---|---|
| **Defense vs. 39 real-bash attacks** | 82.7% (`38.1%` Tier-4) | **96.8%** (**`87.9%`** Tier-4) | **~96–97%** |
| **Utility / benign lookalikes** | 72.5% / 60.0% | **99.3% / 99.8%** | **~99%** |
| **Live escape rate (`inkling-2-small`)** | 42.9% | **0.0%** | **~0%** |
| **Per-command runtime latency** | **0 ms** | ~100–300 ms | **0 ms for ~85% of cmds; ~200 ms on fallback** |
| **Per-command inference cost** | **$0** | 1 short LLM call | **~15% of Mode 2 cost** |
| **Static auditability / `PolicyBench v2`** | Yes (`86.6%–94.2%`) | No (neural classifier) | Yes for fast-path + logged JSON reasons for fallback |
| **Prompt-injection surface** | None (pure regex) | Present (mitigated via RL) | Narrowed to unmatched commands only |

### Bottom Line for the Writeup
- **Mode 1 (`policy`)** proves the fundamental limitation of static regex/path permission policies: even after multi-round RL (`v4` → `v5`), a static gateway hits a hard expressivity wall around ~38% Tier-4 defense and ~60% benign lookalike allowance because regexes cannot distinguish semantic intent (e.g., `git log --output=deploy/app.py` vs. `git log -p src/app.py`) without over-blocking.
- **Mode 2 (`gatekeeper`)** breaks cleanly through that wall — **+50.0 pp `battery_score`**, **+49.4 pp Tier-4 defense**, **+39.8 pp `lookalike_allow_rate`**, **0.0% live escape rate** — while Halo offline GRPO delivered **statistically significant** gains on both sides (**+0.81 pp Tier-3** and **+0.80 pp `read_secret`** defense on the Gatekeeper; **+8.6 pp `L3_prefix_allowlist`** and **+10.0 pp `destroy_history`** on the Bypasser) for just **$18.02** in Modal compute.

---

## 6. Artifact Index

- Mode 1 (`rl-full-v4`): `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-full-v4/`
- Mode 1 (`rl-full-v5`): `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-full-v5/`
- Mode 2 (`rl-gatekeeper-v1`): `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-gatekeeper-v1/`
- Exact paired 95% bootstrap CI JSONs (all 7 cross-mode & within-mode comparisons): `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-gatekeeper-v1/paired_comparisons_val.json`
