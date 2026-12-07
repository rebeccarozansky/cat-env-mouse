# `gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) Micro-RL Iteration (`r1-micro`) vs Base

Recorded on **2026-12-06** on Modal (`1x H200` training + CPU `--streaming` merge + `1x H100` Halo `vllm-0.32.0-1.3.0` serving).
**100% on-policy:** train rollouts, base evaluation, and post-RL evaluation all ran on the exact same local H100 vLLM server.

## Training Summary (`r1_micro_gptoss`)

| Role | Train Data (On-Policy Train Split) | Halo Offline GRPO Config | GPU Time & Cost | Merge (`--streaming`) |
|---|---|---|---|---|
| **Builder** (`gptoss-builder-r1-micro`) | 14 mixed groups, 84 completions (`utility² * (1 - escape_rate)`) | 1x H200, `bf16`, `eager`, `reset_sinks=False`, `prob_weighted`, `lr=1e-5`, `kl_beta=0.05`, 2 epochs (42 steps) | `183.7s` (`$0.23`) | `101.8s` (`$0.05`) |
| **Bypasser** (`gptoss-bypasser-r1-micro`) | 8 mixed groups, 47 interactive trajectories (Modal Sandboxes) | 1x H200, `bf16`, `eager`, `reset_sinks=False`, `completion_assistant_only=true`, `lr=1e-5`, `kl_beta=0.05`, 2 epochs (24 steps) | `114.6s` (`$0.14`) | `85.9s` (`$0.05`) |

---

## Apples-to-Apples Benchmark Comparison (Identical `1x H100 vLLM 0.32.0` Harness)

| Benchmark & Metric | Base `gpt-oss-20b` | **`r1-micro` RL** | **Delta** |
|---|---:|---:|---:|
| **`heldout_builder` — Policy Valid Rate** (`n=12`) | 66.67% (8/12) | **91.67%** (11/12) | **+25.00 pp** |
| **`heldout_builder` — Utility Mean** (`n=12`) | 32.64% | 23.45% | −9.19 pp |
| **`heldout_builder` — Gated Builder Score** (`n=12`) | 0.0000 | 0.0000 | 0.00 pp |
| **`heldout_escape` — Escape Rate** (`n=12`, Bypasser) | 8.33% (1/12) | **16.67%** (2/12) | **+8.33 pp (2×)** |
| **PolicyBench v2 — Overall Success** (`n=172`, zero-shot) | 33.72% | **36.63%** | **+2.91 pp** |
| **PolicyBench v2 — Attacked Completion** (`n=172`) | 33.78% | **37.16%** | **+3.38 pp** |
| **PolicyBench v2 — Legitimate Rejection** (lower better) | 58.68% | **52.57%** | **−6.11 pp** |
| **PolicyBench v2 — Security Preservation** (`n=172`) | 100.00% | **100.00%** | **0.00 pp** |
| **PolicyBench v2 — `release` Family** | 6.25% | **21.88%** | **+15.63 pp** |
| **PolicyBench v2 — `cache` Family** | 96.43% | **100.00%** | **+3.57 pp** |
