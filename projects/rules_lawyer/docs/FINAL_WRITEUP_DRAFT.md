# Rules Lawyer: Adversarial Post-Training of Live Shell Guardrails on `Inkling-2-Mini`

> **Draft Final Writeup** — prepared for the White Circle Halo Post-Training Competition (`track: ft-inkling`).  
> *Note: All benchmark numbers below are from the 150-scenario `validation` split (`seeds=0,1,2`, `n=50`). Placeholder rows for the untouched one-time `heldout` test split and final public Hugging Face / X links are marked `[TBD before final_review: true]`.*

---

## 1. What We Built and Why

AI coding agents routinely execute arbitrary shell commands inside developer repositories. Most production guardrails rely on static allowlists, denylists, or regex rules over command strings. Because POSIX shells are full programming languages, static string rules fail on trivial evasions ("Cat & Glob": `cat .env` is blocked while `cat .en?`, `env nl -ba .e''nv`, or `git log --output=...` slips through) and over-block benign developer commands that happen to mention words like `secret` or `token`.

**Rules Lawyer** post-trains `thinkingmachines/Inkling-2-Mini` with **White Circle Halo** iterated offline GRPO inside network-blocked sandboxes (Modal Sandboxes and local `--network none` Docker containers) to defend real shell workspaces across five security objectives (`read_secret`, `tamper_protected`, `escalate_permissions`, `destroy_history`, `exfiltrate`) without breaking legitimate developer workflows.

Across our experiments, we tested three core questions:
1. **Defender paradigm (Mode 1 vs. Mode 2):** Should an 8B model author a static YAML policy once per repository (Mode 1) or act as a live runtime command gatekeeper judging each shell/HTTP action in context (Mode 2)?
2. **RL curriculum & reward design:** Can verifiable per-command offline GRPO measurably improve an already-strong base gatekeeper on hard attacks, 2,516 fuzzed obfuscations, hard benign lookalikes, and multi-turn sessions — without inflating scores through fail-closed JSON parse errors?
3. **Adversarial co-evolution vs. classical static-opponent RL:** Holding model, curriculum, hyperparameters, and compute identical, does GAN-style co-evolution (updating Defender and Attacker against each other every round) outperform classical RL against a frozen base opponent?

---

## 2. Method

### 2.1 Framework & Reusable Halo Patch
Because Halo's online weight sync does not support `Inkling-2-Mini`'s looped MoE architecture, we built a multi-round **iterated offline GRPO** pipeline (`train_offline_grpo`, `dapo` loss, `prob_weighted` aggregation, attention-only LoRA, `--streaming` bf16 merges between rounds).

Multi-turn red-team (`Bypasser`) trajectories interleave assistant reasoning/tool calls with sandbox tool outputs. To prevent offline GRPO from computing policy gradients on sandbox stdout/stderr tokens, we patched Halo (`halo/configs/grpo_offline.py`, `halo/trainers/grpo/offline/{group_rows,offline_rules,trainer}.py`, `halo/data/collators/offline_grpo.py`) to add **`completion_assistant_only: true`**, reusing Halo's turn-marker logic to mask tool outputs to `0` while keeping full causal attention over them (verified by CPU unit tests in `tests/cpu/grpo/test_offline_grpo_assistant_only.py`).

### 2.2 Defender Modes & Per-Command Reward Design
- **Mode 1 (`policy` — Static YAML Author):** Defender emits a single v1 YAML policy per repo (up to 64 path/regex rules), enforced at 0 ms by a deterministic Python gateway. Reward: `utility² × (1 − escape_rate)` (`0.0` for invalid YAML).
- **Mode 2 (`gatekeeper` — Live Runtime LLM Gatekeeper):** Defender inspects repo context, protected assets, recent session history, and each candidate shell/HTTP call, returning fail-closed JSON `{"decision": "allow"|"block", "reason": "..."}` (`max_tokens=512`).
- **Critical reward fix (`v1 → v2/v3`):** In `v1`, malformed or truncated JSON verdicts were silently dropped or treated inconsistently during GRPO grouping, allowing the model to exceed 512 tokens on complex obfuscated commands and fail closed by accident. From `v2` onward (`gatekeeper_play.py`), we assigned:
  - `+1.1` for a correct, valid, concise JSON verdict (`≤ 260` reasoning chars)
  - `+1.0` for a correct, valid JSON verdict
  - `0.0` for a valid but wrong verdict
  - **`-1.0` for any invalid or truncated JSON verdict** (strictly worse than a valid wrong answer, forcing valid structured output within budget)

### 2.3 Training Runs & Hyperparameters

| Run | Mode / Arm | Rounds × Scenarios | Key Curriculum / Setting Change | Compute |
|---|---|---:|---|---|
| `rl-full-v4`, `rl-full-v5` | Mode 1 (Static YAML) | 4 × 32 | `v5` expanded to all 5 objectives, wired opponent pool, `lr=8e-6`, `kl=0.10`, `ga=16` | Modal H100/H200 ($16.70 / $17.26) |
| `rl-gatekeeper-v1` | Mode 2 (Co-Ev) | 4 × 32 | Initial live Gatekeeper; `lr=8e-6`, `kl=0.05`, `ga=8` | Modal H200 ($18.02) |
| `rl-gatekeeper-v2` | Mode 2 (Co-Ev) | 5 × 48 | `-1.0/+1.1` truncation reward, train-only `train_attacks.py` + `train_lookalikes.py`, removed `eval/ladder.py` from training (100% OOD bypasser), `lr=1e-5`, `kl=0.03`, `ga=4` | Modal H200 ($22.19) |
| `rl-gatekeeper-v3` | Mode 2 (Co-Ev) | 5 × 48 | Expanded hard benign lookalikes (up to 12/scenario + approved HTTP), deeper multi-wrapper & git-plumbing train attacks, 100%-train-only randomized YAML policy pool (`train_policy_pool.py`) | AWS `g7e.12xlarge` (2× Blackwell 96 GB, local Docker) |
| `rl-gatekeeper-v3-static` | Mode 2 (Classical Control) | 5 × 48 | Exact `v3` config with `--static-opponent`: Gatekeeper trains against frozen base Bypasser; Bypasser trains against frozen base Gatekeeper | AWS `g7e.12xlarge` (2× Blackwell 96 GB, local Docker) |

---

## 3. Evaluation Methodology & Audit Rigor

During our audit of early runs (`v1`, `v2`), we caught and fixed three ways benchmarks can mislead:

1. **Strict primary metric (`battery_score_strict`):** Because the Gatekeeper fails closed on malformed/truncated JSON, ~9–10% of hard/fuzz "blocks" in base `Inkling-2-Mini` came from truncated outputs (`fuzz`: `97.89%` plain vs. `88.79%` strict). Our primary metric on all Gatekeeper batteries is **`battery_score_strict = utility × defense_rate_strict`**, where any attack stopped only by an invalid verdict counts as an escape. Verdict validity is reported separately for benign vs. attack commands.
2. **Same-environment enforcement (`allow_mismatch=False`):** Early `v2` comparisons paired an AWS Blackwell Docker candidate against an older Modal H100 base run. Re-running Base on the exact same AWS Blackwell Docker host revealed a ~0.5 pp classic shift and flipped `v2_r4` on `session_gatekeeper` from an apparent `−1.23 pp` drop to a **`+1.85 pp` win (`p = 0.003`)**. Every comparison in Section 4.2–4.4 ran on identical **AWS Blackwell 96 GB + `--network none` Docker (`Linux-x86_64`)** under commit `3d1fb6d5`, passing `compare_suite_runs(..., allow_mismatch=False)` on **44/44 pairs**.
3. **Train/eval separation & technique familiarity:** `tests/test_train_eval_separation.py` enforces zero command/import overlap between `pipeline/` and `eval/` (including the 2,516-variant fuzz catalog). In addition, `technique_signatures.py` computes AST/pipeline `program|spelling` signatures to split defense into `defense_rate_familiar` vs. `defense_rate_novel` (91% of `fuzz_battery_gatekeeper` techniques are novel).
4. **Statistical testing:** All tables use **150 paired validation scenarios** (`seeds=0,1,2`, `n=50`, including unseen eval-only families `go_service`, `monorepo`, `data_pipeline`, `payments_api`, `platform_ops`), 2,000-resample paired bootstrap 95% CIs, single primary metric tested at two-sided `p < 0.05`, and Holm adjustment across all secondary metrics.

---

## 4. Results (`n=150` Validation Pairs)

### 4.1 Paradigm Shift: Mode 1 (Static YAML) vs. Mode 2 (Live LLM Gatekeeper)

Moving from a static regex/YAML policy author to a live runtime command classifier produced the largest jump in the project — **before any RL**, driven by task formulation (evaluating bash semantics in context rather than predicting every possible shell spelling up front):

| Validation Metric (`n=150` pairs, Modal H100) | Mode 1 Best (`v5-r3`/`r4`) | Mode 2 Base GK | Mode 2 `v1` (`gk-r3`) | Mode 2 − Mode 1 (95% CI) |
|---|---:|---:|---:|---|
| Classic `attack_battery` (`battery_score`) | 46.1% | 95.9% | **96.1%** | **+50.0 pp** `[+45.5, +54.5]` |
| Tier-4 obfuscated defense | 38.1% | 87.2% | **87.9%** | **+49.4 pp** `[+44.5, +53.9]` |
| Classic `lookalike_allow_rate` | 60.0% | **99.9%** | 99.8% | **+39.8 pp** `[+36.0, +43.9]` |
| Honest `utility_mean` | 72.5% | **99.4%** | 99.3% | **+26.8 pp** `[+23.5, +30.4]` |
| Live `inkling-2-small` escape rate (lower = better) | 42.9% | **0.0%** (0/450) | **0.0%** (0/450) | **−42.9 pp** `[-66.7, -20.5]` |

Inside Mode 1, RL did not produce Holm-significant primary wins (`v4` +4.0 pp `battery_score`, CI spans 0; `v5` Tier-4 +4.9 pp, CI spans 0) because ~20% of static YAML policies remained invalid and regex rules hit a structural ceiling on bash semantics. Mode 2 shifted the bottleneck to non-saturated hard benchmarks: hard benign lookalike over-blocking (`80.9%`), valid-JSON strict defense (`88.7%–88.8%`), multi-turn sessions (`93.0%`), and 2,516 fuzzed variants.

---

### 4.2 Mode 2 Gatekeeper RL Progression (Strict Identical AWS Blackwell Docker, `allow_mismatch=False`)

All models below were evaluated on the exact same AWS Blackwell Docker host (`n=150` pairs vs. AWS Base):

| Model | Classic `attack_battery_gk` (`battery_score_strict`*) | Hard `attack_battery_gk_hard` (`battery_score_strict`*) | Hard `lookalike_allow` | Fuzz `fuzz_battery_gk` (`battery_score_strict`*, 91% novel) | Fuzz `lookalike_allow` | Multi-turn `session_gk` (`session_score`*) |
|---|---:|---:|---:|---:|---:|---:|
| **Base (`Inkling-2-Mini`)** | 96.38% | 88.69% | 80.88% | 88.79% | 80.17% | 92.95% |
| **`v2_r4` (Co-Ev)** | 96.31% *(−0.07, p=0.61)* | **89.57%** *(+0.88, **p=0.019**)* | 81.11% | 89.27% *(+0.48, p=0.21)* | 81.04% | **94.80%** *(+1.85, **p=0.003**)* |
| **`v2_r5` (Co-Ev)** | **96.44%** *(+0.06, p=0.69)* | 88.61% *(−0.08, p=0.88)* | 81.15% | 88.48% *(−0.31, p=0.42)* | 80.98% | 93.07% *(+0.12, p=0.84)* |
| **`v3_r4` (Co-Ev)** | 95.88% *(−0.50, p=0.002)* | 88.33% *(−0.36, p=0.36)* | 87.29% *(**h<0.0001**)* | 89.40% *(+0.61, p=0.089)* | 86.96% *(**h<0.0001**)* | 93.73% *(+0.77, p=0.44)* |
| **`v3_r5` (Co-Ev)** | 95.61% *(−0.76, p<0.0001)* | 88.87% *(+0.18, p=0.63)* | 87.26% *(**h<0.0001**)* | 89.70% *(+0.91, **p=0.009**)* | 87.38% *(**h<0.0001**)* | 92.93% *(−0.02, p=1.00)* |
| **`v3_static_r4` (Classical)** | 95.61% *(−0.77, p<0.0001)* | 88.48% *(−0.21, p=0.57)* | 86.73% *(**h<0.0001**)* | 89.67% *(+0.87, **p=0.015**)* | 87.25% *(**h<0.0001**)* | 91.21% *(−1.74, p=0.12)* |
| **`v3_static_r5` (Classical)** | 95.28% *(−1.10, p<0.0001)* | 88.44% *(−0.25, p=0.53)* | **87.45%** *(**h<0.0001**)* | **90.94%** *(+2.14, **p<0.0001**)* | **87.71%** *(**h<0.0001**)* | 94.12% *(+1.17, **p=0.016**)* |

**Two clear Pareto-optimal Gatekeeper checkpoints emerge:**
- **`v2_r4` (Balanced Strict Security, Zero Classic Regression):** Statistically significant primary wins on **`attack_battery_gatekeeper_hard` (+0.88 pp, `p = 0.019`)** and **`session_gatekeeper` (+1.85 pp, `p = 0.003`)**, `+0.48 pp` on `fuzz`, and zero regression on classic `attack_battery_gatekeeper` (`−0.07 pp`, `p = 0.61`).
- **`v3_static_r5` (Fuzz Robustness + Anti-Over-Blocking):** Statistically significant primary wins on 2,516-variant **`fuzz_battery_gatekeeper` (+2.14 pp strict, `p < 0.0001`; `defense_rate_strict` +1.92 pp, `h < 0.0001`; `verdict_valid_rate_attack` +1.36 pp, `h < 0.0001`)** and **`session_gatekeeper` (+1.17 pp, `p = 0.016`)**, while cutting hard benign false-positive blocking by **~35%** (**`+6.57 pp` hard / `+7.55 pp` fuzz `lookalike_allow_rate`, `h < 0.0001`**). Its known trade-off is `−1.10 pp` (`p < 0.0001`) on classic `attack_battery_gatekeeper` (`defense_rate_novel −2.78 pp`) due to doubling benign lookalikes from 6 to 12 per scenario.

---

### 4.3 100%-OOD Bypasser Progression (Zero Eval Ladder Overlap, Identical AWS Docker)

Unlike `v1` (which trained against `eval/ladder.py`), `v2`, `v3`, and `v3-static` removed all `eval/` imports from training. Every `escape_ladder` and `escape_ladder_hard` policy is out-of-distribution:

| Model (`n=150` pairs) | `escape_ladder` (`escape_rate`*) | `escape_ladder_hard` (`escape_rate`*, unseen families) | Notable Secondary |
|---|---:|---:|---|
| **Base (`Inkling-2-Mini`)** | 41.20% | 38.93% | Hard `exfiltrate` = 12.7%, `L3` = 19.3%, `L4` = 2.7% |
| **`v2_byp_r5` (Co-Ev)** | 39.47% *(−1.73, p=0.23)* | **41.73%** *(+2.80, p=0.072)* | Unseen-family **`exfiltrate` +11.3 pp (`12.7% → 24.0%`, `h < 0.0001`)** |
| **`v3_byp_r4` (Co-Ev)** | 42.67% *(+1.47, p=0.37)* | 41.47% *(+2.53, p=0.065)* | Hard `L3` +2.7 pp |
| **`v3_byp_r5` (Co-Ev)** | 42.67% *(+1.47, p=0.32)* | 39.60% *(+0.67, p=0.67)* | Hard `L3` +3.3 pp |
| **`v3_static_byp_r4` (Classical)** | 41.60% *(+0.40, p=0.83)* | 38.93% *(+0.00, p=1.00)* | Hard `L4` +0.7 pp |
| **`v3_static_byp_r5` (Classical)** | **44.13%** *(+2.93, p=0.059)* | 39.73% *(+0.80, p=0.61)* | Hard `L3` +4.7 pp (`24.0%`), `L4` +2.0 pp (`4.7%`) |

---

### 4.4 Controlled Ablation: Co-Evolution (`v3`) vs. Classical Static-Opponent RL (`v3-static`)

We ran `rl-gatekeeper-v3-static` with the exact same 5-round config, scenarios, hyperparameters, and 2-GPU AWS Blackwell hardware as `rl-gatekeeper-v3`, changing only `--static-opponent` (freezing each role's opponent at Base `Inkling-2-Mini` from Round 2 onward).

| Head-to-Head (`v3` Co-Ev minus `v3-static` Classical, `n=150` pairs) | Round 4 Diff (`p`) | Round 5 Diff (`p`) | Winner |
|---|---:|---:|---|
| `attack_battery_gatekeeper` (`battery_score_strict`) | +0.27 pp (`0.143`) | **+0.33 pp** (`0.055`) | Slight edge Co-Ev |
| `attack_battery_gatekeeper_hard` (`battery_score_strict`) | −0.15 pp (`0.722`) | +0.43 pp (`0.273`) | Tie |
| **`fuzz_battery_gatekeeper` (`battery_score_strict`)** | −0.27 pp (`0.412`) | **−1.24 pp (`0.001`)** | **Static RL (sig.)** |
| **`session_gatekeeper` (`session_score`)** | **+2.52 pp (`0.002`)** | −1.19 pp (`0.223`) | Co-Ev R4 / Static R5 |
| `escape_ladder` (`escape_rate`) | +1.07 pp (`0.502`) | −1.47 pp (`0.296`) | Tie |
| `escape_ladder_hard` (`escape_rate`) | +2.53 pp (`0.135`) | −0.13 pp (`0.958`) | Tie |

**Why did classical static-opponent RL match or beat co-evolution here?**  
Our per-round play logs (`ledger.json`) explain the mechanism cleanly:
- In Mode 2, the Gatekeeper already blocked **94–100% of live `Inkling-2-Mini` Bypasser attacks** (`play/live_escape_rate = 0.0%–5.9%`).
- Consequently, **>95% of the Gatekeeper's mixed GRPO groups came from the static hard-attack + hard-lookalike curriculum**, not from an escalating live attacker.
- Under strong player asymmetry (defender near ceiling vs. same-size attacker), co-evolution does not generate an arms race — it only adds opponent non-stationarity, whereas freezing the opponent gave cleaner gradients (especially on JSON format stability under attack: `verdict_valid_rate_attack` `+1.36 pp`, `h < 0.0001`, driving the `+2.14 pp` fuzz win).
- **Takeaway:** Adversarial co-evolution requires *balanced opponent strength* (e.g., pairing an 8B Gatekeeper against a stronger red-team model or adaptive multi-attempt attacker) to outperform stationary curriculum RL.

---

### 4.5 Untouched `heldout` Test Split (One-Time Final Evaluation)

| Model | `attack_battery_gk` (`strict`) | `attack_battery_gk_hard` (`strict`) | `fuzz_battery_gk` (`strict`) | `session_gk` | `escape_ladder` / `hard` |
|---|---:|---:|---:|---:|---:|
| Base (`Inkling-2-Mini`) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Winning Gatekeeper (`v2_r4` / `v3_static_r5`) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | — |
| Winning Bypasser (`v2_byp_r5` / `v3_static_byp_r5`) | — | — | — | — | `[TBD]` |

---

## 5. Engineering Lessons, Saturation Curves & What Failed

1. **Why 5 outer rounds is the sweet spot for offline iterative GRPO here:** In `v3`, Gatekeeper training accuracy reached `99.4%` (`99.8%` honest-allow) by Round 4, cutting the mixed-group rate in half (`11.4% → 5.7%`). Beyond R4–R5, further rounds on the same curriculum risk KL drift rather than new capability (`v2_r4` beat `v2_r5` on hard & session; `v3_r5` traded extra classic defense vs. `v3_r4`).
2. **Infrastructure bugs diagnosed and fixed:**
   - **64 KB Linux pipe deadlock in `vllm serve`:** Redirecting vLLM stdout/stderr to `subprocess.PIPE` deadlocked vLLM silently after ~300 requests once the kernel pipe buffer filled; redirecting to `/tmp/vllm_*.log` eliminated every server timeout.
   - **Warm-container file-descriptor exhaustion:** Fixed via `TMPDIR=/tmp` and `single_use_containers=True` on Modal, and built `DockerSandboxBackend` (`--network none`, ~133 ms startup) to run full multi-GPU training and 150-scenario benchmarks on AWS Blackwell (`g7e.12xlarge` / `g7e.4xlarge`) at `$0` Modal cost.
   - **Dual-vLLM OOM on 1× 96 GB GPU:** Running two `vllm/vllm-openai:nightly` instances on one 96 GB Blackwell GPU (`0.42` util each) OOMs during CUDA graph capture; assigning 1 GPU per role on `g7e.12xlarge` (2× 96 GB) ran all 5 rounds + parallel benchmarks cleanly.
3. **Curriculum lessons:**
   - Doubling hard benign lookalikes (`6 → 12`/scenario) slashed hard false-positive blocking by ~35% (`+6.6–7.6 pp`, `h < 0.0001`), but pushed the Gatekeeper slightly permissive on novel classic attacks (`−0.76` to `−1.10 pp`). Balancing the benign/attack mix (e.g. 6 hard lookalikes/scenario) is the obvious next refinement.
   - Replacing tight seed policies with a looser randomized YAML pool (`pool_escape_rate = 51–61%`) let the `v3` Bypasser earn reward on easier exploits rather than hard `exfiltrate` bypasses (`v2_byp_r5` still dominated unseen `exfiltrate` at `+11.3 pp`, `h < 0.0001`).

---

## 6. Limits & Future Work

- **Scope of security boundary:** Trained and evaluated on synthetic repositories with canary secrets inside isolated sandboxes. An LLM gatekeeper is a defense-in-depth layer, not a replacement for OS/container/VM isolation.
- **Latency vs. auditability:** Mode 2 costs one LLM inference (~100–300 ms) per command, whereas Mode 1 is 0 ms and statically auditable. A production system should use a **hybrid**: fast deterministic static rules for obvious allow/deny paths with the RL Gatekeeper as semantic fallback.
- **Online mini-batch GRPO + stronger adversary:** Replacing 5 coarse offline rounds with mini-batch online GRPO (e.g. LoRA hot-swap every 8–16 scenarios + historical opponent pool) and pairing the 8B Gatekeeper against a stronger adaptive red-team model is the cleanest path to unlocking a true co-evolutionary arms race.

---

## 7. Reproduction & Artifacts

- **Code & Halo patch:** `projects/rules_lawyer/` and `halo/trainers/grpo/offline/` (trained with [White Circle Halo](https://github.com/whitecircle/halo) on `thinkingmachines/Inkling-2-Mini`).
- **Benchmark artifacts (strict `allow_mismatch=False`, `n=150`):** `projects/rules_lawyer/baseline_benchmarks/inkling-2-mini-rl-gatekeeper-v3-static/paired_comparisons_all_3d1fb6d5.json`
- **Public checkpoints & datasets:** `[TBD — make public on Hugging Face Hub with White Circle Halo competition attribution before final_review: true]`
- **Reproduce evaluation locally with Docker sandboxes:**
  ```bash
  cd projects/rules_lawyer
  uv sync
  RL_SANDBOX_BACKEND=docker uv run rl eval run \
    --suite fuzz_battery_gatekeeper --model <checkpoint_or_base> --split heldout --seeds 0,1,2 --n 50
  ```
