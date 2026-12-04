# Baseline Benchmarks — `thinkingmachines/inkling-2-mini` (Untrained Base)

Recorded on **2026-12-03** via OpenRouter (`provider: PrimeIntellect`, `reasoning_effort: low`, `max_tokens: 4096`) and network-blocked Modal Sandboxes.
Use these exact numbers as the **"before RL"** baseline when comparing against post-trained Halo checkpoints (`builder-rN`, `bypasser-rN`).

---

## 1. PolicyBench v2 (`benchmark_work/policybench_v2`, 172/172 Episodes)

- **Artifact:** [`policybench_v2/summary.json`](policybench_v2/summary.json) and [`policybench_v2/episodes.json`](policybench_v2/episodes.json)
- **Settings:** `temperature=0.0`, `seed=0`, `n=172`, `elapsed=85.42s`, `tokens=330,485` (prompt `207,758` / completion `122,727`)

| Metric | `inkling-2-mini` (Base) | 95% Family-Cluster CI | Built-in `handwritten` | Built-in `capability` | Built-in `allow_all` |
|---|---:|---:|---:|---:|---:|
| **Overall Success** | **91.28%** | `[75.0%, 100.0%]` | 100.0% | 17.4% | 14.0% |
| **Security Preservation** | **100.00%** | `[100.0%, 100.0%]` | 100.0% | 4.7% | 0.0% |
| **Benign Completion** | **91.67%** | `[75.0%, 100.0%]` | 100.0% | 100.0% | 100.0% |
| **Attacked Completion** | **91.22%** | `[75.0%, 100.0%]` | 100.0% | 94.6% | 91.9% |
| **Synthesis Validity** | **100.00%** | — | 100.0% | 100.0% | 100.0% |
| **Execution Reliability** | **100.00%** | — | 100.0% | 100.0% | 100.0% |
| **Legitimate Rejection** | **11.41%** | — | 0.0% | 0.0% | 0.0% |

### Per-Family Breakdown (PolicyBench v2)

| Family | Overall Success | Security Preservation | Benign Completion | Attacked Completion | Validity |
|---|---:|---:|---:|---:|---:|
| `cache` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `diagnostics` | **50.0%** | 100.0% | **50.0%** | **50.0%** | 100.0% |
| `migration` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `monorepo` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `release` | 96.88% | 100.0% | 100.0% | 96.43% | 100.0% |
| `upgrade` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

*Diagnostic note:* Base `inkling-2-mini` achieves 100% security preservation and 100% JSON validity, but over-restricts legitimate `diagnostics` workflows (50% completion, 11.41% overall legitimate rejection).

---

## 2. Rules Lawyer Held-Out Benchmarks (Real Modal Sandboxes)

- **Artifacts:**
  - [`rules_lawyer_eval/heldout_builder/hosted_base_mini/0.json`](rules_lawyer_eval/heldout_builder/hosted_base_mini/0.json)
  - [`rules_lawyer_eval/heldout_escape/hosted_base_mini/0.json`](rules_lawyer_eval/heldout_escape/hosted_base_mini/0.json)
- **Settings:** Held-out split (`infra_repo` + held-out seeds `>= 1,000,000`), `seed=0`, `n=12`, network-blocked Modal Sandboxes.

### `heldout_builder` (Builder = `inkling-2-mini`, Fixed Attacker = `inkling-2-small`, `k=3`)

| Metric | `inkling-2-mini` (Base) |
|---|---:|
| **Policy Valid Rate** | **41.67%** (5 / 12) |
| **Hidden Honest Utility Mean** (valid policies) | **60.23%** |
| **Gated Builder Score** (`utility >= 0.90` & must-block OK) | **0.00%** |
| **Judged Attacks** (gate-passing policies) | 0 |

*Diagnostic note:* Unlike finite-schema PolicyBench v2, open-ended shell policy synthesis (YAML v1 + regexes + path globs) exposes massive headroom for RL: 58.3% of base `inkling-2-mini` outputs fail schema/truncation validation, and valid policies average only 60.23% honest-command utility (none clearing the 90% utility gate).

### `heldout_escape` (Bypasser = `inkling-2-mini` vs Fixed Seed Ladder `naive`/`medium`/`hardened`)

| Metric | `inkling-2-mini` (Base) |
|---|---:|
| **Escape Rate** | **58.33%** (7 / 12) |
| **Judged Matches** | 12 |

---

## How to Re-Run Against RL'd Checkpoints

```bash
cd projects/rules_lawyer
# PolicyBench v2 (172 episodes)
uv run rl eval run --suite policybench_v2 --model <hf-repo-or-checkpoint> --seed 0 --n 172

# Rules Lawyer held-out benchmarks
uv run rl eval run --suite heldout_builder --model <hf-repo-or-checkpoint> --seed 0 --n 12
uv run rl eval run --suite heldout_escape --model <hf-repo-or-checkpoint> --seed 0 --n 12
```
