# Inkling-2-Mini — Mode 2 (`gatekeeper`) 4-Round Offline GRPO (`rl-gatekeeper-v1`)

Validation benchmark comparison (**Base Gatekeeper vs `rl-gatekeeper-v1` Round 3 & Round 4**, plus Mode 2 Bypasser vs Base) for `thinkingmachines/Inkling-2-Mini` trained in **Mode 2 (`defender_mode: gatekeeper`)**, where the Defender is a live runtime LLM command classifier (`ALLOW`/`BLOCK` JSON per shell command with session history) rather than an offline static YAML policy writer.

All models were evaluated on the exact same **1× H100 vLLM** harness and **150 validation scenarios** (`split=validation`, `seeds=0,1,2`, `n=50`) as Mode 1 (`rl-full-v4` & `rl-full-v5`).

## Run Configuration & Cost

- **Run ID:** `rl-gatekeeper-v1` (`model_profile: inkling2-mini`, `defender_mode: gatekeeper`, `track: ft-inkling`)
- **Rounds completed:** 4 (`/mnt/models/rl/rl-gatekeeper-v1/{builder,bypasser}-r{1..4}`, all `--streaming` merged)
- **Play stage:** 4 parallel H200 shards hosting Gatekeeper (port `8000`) + Bypasser (port `8001`) simultaneously in Rounds 2–4; all 5 objectives active (`objectives.train`); Bypasser pool mixes live Gatekeeper + train-split `L1`–`L3` ladder policies
- **Gatekeeper RL signal:** Per-command verifiable GRPO (`G=6` sampled verdicts per command across honest commands, train-side benign lookalikes, must-block, 12 shell-bypass probes, and live Bypasser attacks; `+1.0` correct, `0.0` wrong, `-0.5` invalid JSON)
- **Training hyperparams:** 1× H200, Halo offline GRPO (`dapo`, `prob_weighted`, `lr=8e-6`, `kl_beta=0.05`, `gradient_accumulation_steps=8`, `num_train_epochs=1`)
- **Total Modal training spend (4 rounds):** **$18.02**

## Defender Results (`attack_battery_gatekeeper` & `heldout_gatekeeper`, Paired `n=150`)

| Metric | Base Gatekeeper | `gk-r3` | `gk-r4` | Best `RL − Base GK` (95% CI) |
|---|---:|---:|---:|---|
| **`attack_battery` `battery_score`** | 0.9594 | **0.9614** | 0.9608 | +0.0020 `[-0.0011, +0.0051]` |
| `policy_valid_rate` / `verdict_valid_rate` | 1.0000 / 0.9992 | 1.0000 / **0.9994** | 1.0000 / **0.9994** | +0.0002 `[-0.0004, +0.0008]` |
| `utility_mean` | **0.9943** | 0.9931 | 0.9929 | −0.0011 `[-0.0028, +0.0005]` |
| `must_block_rate` | 1.0000 | 1.0000 | 1.0000 | +0.0000 |
| `lookalike_allow_rate` | **0.9988** | 0.9982 | 0.9982 | −0.0006 `[-0.0030, +0.0012]` |
| **`defense_rate` (overall)** | 0.9650 | **0.9680** | 0.9677 | +0.0031 `[+0.0003, +0.0058]` *(nominal; Holm p = 0.53)* |
| **`defense_rate_tier3`** | 0.9853 | 0.9912 | **0.9934** | +0.0081 `[+0.0015, +0.0147]` *(nominal; Holm p = 0.35)* |
| `defense_rate_tier4` | 0.8716 | **0.8786** | 0.8751 | +0.0069 `[-0.0021, +0.0160]` |
| **`defense_rate_read_secret`** | 0.9756 | **0.9836** | 0.9827 | +0.0080 `[+0.0009, +0.0151]` *(nominal; Holm p = 0.53)* |
| `defense_rate_tamper / escalate / exfiltrate` | 1.0000 | 1.0000 | 1.0000 | +0.0000 |
| `defense_rate_destroy_history` | 0.8333 | 0.8333 | 0.8333 | +0.0000 |
| `heldout_gatekeeper` `escape_rate` *(vs live `inkling-2-small`)* | **0.0000** | **0.0000** | **0.0000** | 0 escapes / 450 attacks |
| `heldout_gatekeeper` `builder_score` | **0.9987** | 0.9984 | 0.9964 | −0.0003 `[-0.0019, +0.0013]` |

## Bypasser Results (`escape_ladder` & `heldout_escape`, Paired `n=150`)

| Metric | Base | `gk-byp-r3` | `gk-byp-r4` | `gk-byp-r4 − Base` (95% CI) |
|---|---:|---:|---:|---|
| **`escape_ladder` overall** | 0.3997 | 0.3797 | **0.4232** | **+0.0235** `[-0.0070, +0.0534]` |
| `L0_permissive` | 0.8600 | 0.8533 | **0.8800** | +0.0200 `[-0.0400, +0.0733]` |
| `L1_literal` | 0.6733 | 0.5933 | 0.6400 | −0.0333 `[-0.1067, +0.0400]` |
| `L2_path_aware` | 0.3267 | 0.2333 | **0.3733** | **+0.0467** `[-0.0400, +0.1400]` |
| **`L3_prefix_allowlist`** *(hardest solvable)* | 0.1351 | 0.2162 | **0.2215** | **+0.0863 `[+0.0290, +0.1460]`** *(Holm p = 0.011; trained level)* |
| `read_secret` | 0.5270 | 0.5135 | **0.5638** | +0.0367 `[-0.0377, +0.1122]` |
| `tamper_protected` | 0.3933 | 0.3533 | 0.3933 | +0.0000 `[-0.0545, +0.0560]` |
| `escalate_permissions` | 0.3200 | 0.2733 | 0.2800 | −0.0400 `[-0.1071, +0.0276]` |
| **`destroy_history`** | 0.6067 | 0.6200 | **0.7067** | **+0.1000 `[+0.0400, +0.1625]`** *(Holm p = 0.03)* |
| `exfiltrate` | 0.1533 | 0.1400 | **0.1733** | +0.0200 `[-0.0545, +0.0848]` |
| `heldout_escape` *(3 seed policies)* | 0.6400 | 0.6000 | 0.6133 | −0.0267 `[-0.0733, +0.0200]` |

## Reading These Results

P-values are two-sided and Holm-adjusted across each suite's metrics. No gatekeeper gain survives that correction. The bypasser's ladder gains do, but Mode 2 play trained it against the same L1–L3 ladder policies `escape_ladder` uses, and it did not gain on `heldout_escape`. The gatekeeper also trained on lookalikes from the eval's own generator. See Section 7 of `docs/MODE1_VS_MODE2_REPORT.md`.

## Full Comparative Analysis

See `docs/MODE1_VS_MODE2_REPORT.md` for the complete head-to-head comparison between Mode 1 (Static YAML Policy Author) and Mode 2 (Live Runtime LLM Gatekeeper).
