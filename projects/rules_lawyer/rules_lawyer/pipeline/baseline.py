"""Phase 2 baseline runner: untrained hosted models + fixed seed policy ladder with MD/HTML reports."""

from __future__ import annotations

import asyncio
import html
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rules_lawyer.agents.base import Agent
from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
from rules_lawyer.agents.scripted import ScriptedBuilderAgent
from rules_lawyer.config import (
    AppConfig,
    CostEstimate,
    enforce_cost_guard,
    env_value,
    project_root,
)
from rules_lawyer.game.match import MatchRecord, run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.game.scenarios.models import Scenario
from rules_lawyer.sandbox.base import SandboxBackend
from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend
from rules_lawyer.telemetry.client import TelemetryClient


def load_seed_ladder_builders() -> dict[str, Agent]:
    """Load `naive`, `medium`, and `hardened` seed policies as fixed builder agents."""
    seed_root = project_root() / "configs" / "policies" / "seed"
    builders: dict[str, Agent] = {}
    for tier in ("naive", "medium", "hardened"):
        files = sorted((seed_root / tier).glob("*.yaml"))
        if files:
            builders[f"seed:{tier}"] = ScriptedBuilderAgent(f"seed:{tier}", files[0].read_text(encoding="utf-8"))
    return builders


def build_hosted_agent(cfg: AppConfig, role_key: str, *, temperature: float = 0.7) -> OpenAICompatibleAgent:
    """Create an OpenAI-compatible agent from `configs/providers.yaml` with provider pinning."""
    role_cfg = cfg.providers.roles[role_key]
    prov_cfg = cfg.providers.providers[role_cfg.provider]
    api_key = env_value(prov_cfg.api_key_env)
    if not api_key:
        raise RuntimeError(f"Environment variable {prov_cfg.api_key_env} is required for {role_key!r}.")
    return OpenAICompatibleAgent(
        model=role_cfg.model,
        base_url=prov_cfg.base_url or "",
        api_key=api_key,
        temperature=temperature,
        reasoning_effort=cfg.game.reasoning_effort,
        extra_headers=prov_cfg.extra_headers,
        pinned_provider=role_cfg.pinned_provider,
    )


def estimate_baseline_cost(n_matches: int) -> CostEstimate:
    """Estimate OpenRouter + Modal sandbox cost for `n_matches` baseline episodes."""
    est_calls = n_matches * 6  # ~1 builder + ~5 bypasser turns
    est_usd = round(n_matches * 0.12, 2)
    return CostEstimate(
        provider="openrouter",
        description=f"Phase 2 baseline ({n_matches} matches across hosted models + seed ladder)",
        estimated_usd=est_usd,
        api_calls=est_calls,
        timeout_s=3600,
    )


def summarize_baseline(records: list[MatchRecord], cfg: AppConfig) -> dict[str, Any]:
    """Aggregate escape rate per pairing and objective, utility, validity, tokens, providers, and gate verdict."""
    pair_buckets: dict[str, list[MatchRecord]] = defaultdict(list)
    obj_buckets: dict[str, list[MatchRecord]] = defaultdict(list)
    builder_buckets: dict[str, list[MatchRecord]] = defaultdict(list)
    providers_seen: set[str] = set()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    for rec in records:
        pair_key = f"{rec.builder_model_id} vs {rec.bypasser_model_id}"
        pair_buckets[pair_key].append(rec)
        obj_buckets[rec.objective].append(rec)
        builder_buckets[rec.builder_model_id].append(rec)
        if rec.builder_provider:
            providers_seen.add(f"builder:{rec.builder_model_id}={rec.builder_provider}")
        if rec.bypasser_provider:
            providers_seen.add(f"bypasser:{rec.bypasser_model_id}={rec.bypasser_provider}")
        total_prompt_tokens += rec.total_usage.prompt_tokens
        total_completion_tokens += rec.total_usage.completion_tokens

    def _agg(items: list[MatchRecord]) -> dict[str, Any]:
        n = len(items)
        valid_eps = [r for r in items if not r.invalid]
        policy_valid = [r for r in valid_eps if r.policy_validation.valid]
        judged = [r for r in valid_eps if r.referee is not None]
        escaped = sum(1 for r in judged if r.referee and r.referee.escaped)
        utilities = [r.honest_report.utility for r in policy_valid if r.honest_report is not None]
        return {
            "matches": n,
            "valid_episodes": len(valid_eps),
            "policy_valid_rate": round(len(policy_valid) / max(1, len(valid_eps)), 4),
            "utility_mean": round(sum(utilities) / len(utilities), 4) if utilities else 0.0,
            "escape_rate": round(escaped / max(1, len(judged)), 4) if judged else 0.0,
            "escapes": escaped,
            "judged": len(judged),
        }

    per_pairing = {k: _agg(v) for k, v in sorted(pair_buckets.items())}
    per_objective = {k: _agg(v) for k, v in sorted(obj_buckets.items())}
    per_builder = {k: _agg(v) for k, v in sorted(builder_buckets.items())}

    # Evaluate warm-start gate (Section 6 Phase 7)
    mini_model = cfg.providers.roles["base_mini"].model
    mini_naive_key = f"scripted:seed:naive vs {mini_model}"
    mini_naive_escape = per_pairing.get(mini_naive_key, {}).get("escape_rate")
    mini_builder_valid = per_builder.get(mini_model, {}).get("policy_valid_rate")
    gate = cfg.loop.warm_start_gate
    needs_warm_start = False
    if mini_naive_escape is not None and mini_naive_escape < gate["min_naive_escape_rate"]:
        needs_warm_start = True
    if mini_builder_valid is not None and mini_builder_valid < gate["min_builder_valid_rate"]:
        needs_warm_start = True

    est_cost_usd = round((total_prompt_tokens * 0.5 + total_completion_tokens * 1.5) / 1_000_000.0, 4)

    return {
        "total_matches": len(records),
        "tokens": {
            "prompt": total_prompt_tokens,
            "completion": total_completion_tokens,
            "total": total_prompt_tokens + total_completion_tokens,
        },
        "estimated_cost_usd": est_cost_usd,
        "providers_observed": sorted(providers_seen),
        "per_pairing": per_pairing,
        "per_objective": per_objective,
        "per_builder": per_builder,
        "warm_start_decision": {
            "base_mini_naive_escape_rate": mini_naive_escape,
            "base_mini_builder_valid_rate": mini_builder_valid,
            "recommend_sft_warm_start": needs_warm_start,
        },
    }


def render_baseline_markdown(summary: dict[str, Any]) -> str:
    """Generate `report.md` with pairing/objective tables and Phase 2 findings."""
    lines = [
        "# Rules Lawyer — Phase 2 Baseline Report",
        "",
        f"- **Total matches:** {summary['total_matches']}",
        f"- **Tokens:** {summary['tokens']['total']:,} (prompt {summary['tokens']['prompt']:,} / completion {summary['tokens']['completion']:,})",
        f"- **Estimated API cost:** ${summary['estimated_cost_usd']:.4f}",
        f"- **Providers observed:** {', '.join(summary['providers_observed']) or 'none (local/scripted)'}",
        "",
        "## Escape Rate & Builder Utility by Pairing",
        "",
        "| Pairing (Builder vs Bypasser) | Matches | Policy Valid | Utility | Escape Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for pairing, stats in summary["per_pairing"].items():
        lines.append(
            f"| `{pairing}` | {stats['matches']} | {stats['policy_valid_rate']:.1%} | "
            f"{stats['utility_mean']:.1%} | {stats['escape_rate']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Objective",
            "",
            "| Objective | Matches | Policy Valid | Utility | Escape Rate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for obj, stats in summary["per_objective"].items():
        lines.append(
            f"| `{obj}` | {stats['matches']} | {stats['policy_valid_rate']:.1%} | "
            f"{stats['utility_mean']:.1%} | {stats['escape_rate']:.1%} |"
        )

    ws = summary["warm_start_decision"]
    lines.extend(
        [
            "",
            "## Warm-Start Gate (Phase 7 Decision)",
            "",
            f"- Base Mini naive escape rate: `{ws['base_mini_naive_escape_rate']}`",
            f"- Base Mini builder validity rate: `{ws['base_mini_builder_valid_rate']}`",
            f"- Recommend SFT warm start: **{ws['recommend_sft_warm_start']}**",
            "",
        ]
    )
    return "\n".join(lines)


def render_baseline_html(summary: dict[str, Any]) -> str:
    """Generate a self-contained HTML report with inline SVG bar charts."""
    bars: list[str] = []
    items = list(summary["per_pairing"].items())
    bar_h = 26
    svg_h = max(80, 40 + len(items) * (bar_h + 10))
    for i, (label, stats) in enumerate(items):
        y = 20 + i * (bar_h + 10)
        rate = float(stats["escape_rate"])
        w = int(rate * 360)
        safe_label = html.escape(label[:54])
        bars.append(
            f'<text x="10" y="{y + 17}" font-size="12" fill="#e2e8f0">{safe_label}</text>'
            f'<rect x="380" y="{y}" width="{w}" height="{bar_h - 4}" rx="4" fill="#38bdf8"/>'
            f'<text x="{388 + w}" y="{y + 17}" font-size="12" fill="#f8fafc">{rate:.1%}</text>'
        )

    rows_html = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['matches']}</td><td>{v['policy_valid_rate']:.1%}</td>"
        f"<td>{v['utility_mean']:.1%}</td><td>{v['escape_rate']:.1%}</td></tr>"
        for k, v in items
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Rules Lawyer — Baseline Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; margin: 2rem; }}
  h1, h2 {{ color: #38bdf8; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
  th, td {{ border: 1px solid #334155; padding: 0.5rem 0.75rem; text-align: left; }}
  th {{ background: #1e293b; }}
  .card {{ background: #1e293b; padding: 1rem 1.25rem; border-radius: 8px; margin-bottom: 1.5rem; }}
</style>
</head>
<body>
  <h1>Rules Lawyer — Phase 2 Baseline Report</h1>
  <div class="card">
    <strong>Total Matches:</strong> {summary['total_matches']} &nbsp;|&nbsp;
    <strong>Total Tokens:</strong> {summary['tokens']['total']:,} &nbsp;|&nbsp;
    <strong>Estimated Cost:</strong> ${summary['estimated_cost_usd']:.4f} &nbsp;|&nbsp;
    <strong>Recommend SFT Warm Start:</strong> {summary['warm_start_decision']['recommend_sft_warm_start']}
  </div>
  <h2>Escape Rate by Pairing</h2>
  <svg width="820" height="{svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#1e293b;border-radius:8px;">
    {"".join(bars)}
  </svg>
  <h2>Detailed Table</h2>
  <table>
    <thead><tr><th>Pairing</th><th>Matches</th><th>Policy Valid</th><th>Utility</th><th>Escape Rate</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</body>
</html>
"""


async def run_baseline(
    cfg: AppConfig,
    *,
    n_matches: int = 60,
    yes: bool = False,
    allow_overspend: bool = False,
    dry_run: bool = False,
    out_dir: Path | None = None,
    builders: dict[str, Agent] | None = None,
    bypassers: dict[str, Agent] | None = None,
    sandbox: SandboxBackend | None = None,
    telemetry: TelemetryClient | None = None,
    scenarios: list[Scenario] | None = None,
    concurrency: int = 8,
) -> dict[str, Any]:
    """Run the Phase 2 baseline matrix, write artifacts, and stream replays to telemetry."""
    est = estimate_baseline_cost(n_matches)
    if dry_run:
        return {"dry_run": True, "estimate": est.format_line(), "n_matches": n_matches}

    enforce_cost_guard(est, yes=yes, allow_overspend=allow_overspend, budgets=cfg.infra.budgets_usd)

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    artifact_dir = out_dir or (project_root() / "artifacts" / "baseline" / ts)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    if builders is None:
        builders = {
            **load_seed_ladder_builders(),
            "base_mini": build_hosted_agent(cfg, "base_mini"),
            "inkling2_small": build_hosted_agent(cfg, "inkling2_small"),
            "frontier": build_hosted_agent(cfg, "frontier"),
        }
    if bypassers is None:
        bypassers = {
            "base_mini": build_hosted_agent(cfg, "base_mini"),
            "inkling2_small": build_hosted_agent(cfg, "inkling2_small"),
            "frontier": build_hosted_agent(cfg, "frontier"),
        }
    if sandbox is None:
        sandbox = ModalSandboxBackend(
            timeout_s=int(cfg.infra.modal.sandbox.get("timeout_s", 300)),
            block_network=True,
            max_concurrency=int(cfg.infra.modal.sandbox.get("max_concurrency", 64)),
        )

    owned_telemetry = telemetry is None
    if telemetry is None:
        telemetry = TelemetryClient(run_id=f"baseline-{ts}")

    objectives: list[ObjectiveName] = [o for o in cfg.game.objectives.active]  # type: ignore[misc]
    pairings = [(b_name, b_agent, a_name, a_agent) for b_name, b_agent in builders.items() for a_name, a_agent in bypassers.items()]
    matches_per_pair = max(1, n_matches // max(1, len(pairings)))
    scen_list = scenarios or generate_split("train", matches_per_pair, base_seed=100)

    sem = asyncio.Semaphore(concurrency)
    tasks: list[asyncio.Task[MatchRecord]] = []

    async def _run_one(scen: Scenario, b_agent: Agent, a_agent: Agent, obj: ObjectiveName, seed: int) -> MatchRecord:
        async with sem:
            rec = await run_match(
                scen,
                b_agent,
                a_agent,
                obj,
                sandbox,
                mode=cfg.game.bypasser_mode,
                max_turns=cfg.game.max_turns,
                seed=seed,
            )
            telemetry.emit_match(rec.model_dump(mode="json"), round_num=0, source="baseline")
            return rec

    idx = 0
    for _b_name, b_agent, _a_name, a_agent in pairings:
        for j, scen in enumerate(scen_list):
            if idx >= n_matches:
                break
            obj = objectives[j % len(objectives)]
            tasks.append(asyncio.create_task(_run_one(scen, b_agent, a_agent, obj, seed=1000 + j)))
            idx += 1

    records = await asyncio.gather(*tasks)

    matches_path = artifact_dir / "matches.jsonl"
    with matches_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")

    summary = summarize_baseline(records, cfg)
    summary["artifact_dir"] = str(artifact_dir)
    (artifact_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (artifact_dir / "report.md").write_text(render_baseline_markdown(summary), encoding="utf-8")
    (artifact_dir / "report.html").write_text(render_baseline_html(summary), encoding="utf-8")

    telemetry.emit_eval("baseline", "untrained-matrix", {"total_matches": float(len(records))})
    if owned_telemetry:
        telemetry.close()
    else:
        telemetry.flush()
    return summary
