"""Phase 7 optional SFT warm-start data collection and LoRA SFT launch (`rl sft collect | train`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rules_lawyer.agents.base import Agent
from rules_lawyer.config import AppConfig, CostEstimate, enforce_cost_guard, project_root
from rules_lawyer.game.match import MatchRecord, run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.pipeline.baseline import build_hosted_agent, load_seed_ladder_builders
from rules_lawyer.pipeline.convert import match_to_builder_completion, match_to_bypasser_completion
from rules_lawyer.sandbox.base import SandboxBackend
from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend


def filter_sft_rows(
    records: list[MatchRecord],
    *,
    utility_gate: float = 0.90,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter teacher matches into SFT JSONL rows for bypasser (escapes) and builder (surviving policies)."""
    bypasser_rows: list[dict[str, Any]] = []
    builder_rows: list[dict[str, Any]] = []
    seen_builder_hashes: set[tuple[str, str]] = set()

    for rec in records:
        if rec.invalid or rec.truncated:
            continue
        if rec.referee is not None and rec.referee.escaped and rec.bypasser_prompt:
            comp = match_to_bypasser_completion(rec)
            if comp:
                row: dict[str, Any] = {"messages": rec.bypasser_prompt + comp}
                if rec.bypasser_tools:
                    row["tools"] = rec.bypasser_tools
                bypasser_rows.append(row)

        if (
            rec.builder_prompt
            and rec.policy_validation.valid
            and rec.honest_report is not None
            and rec.honest_report.must_block_passed
            and rec.honest_report.utility >= utility_gate
            and rec.referee is not None
            and not rec.referee.escaped
            and (rec.scenario_id, rec.policy_hash) not in seen_builder_hashes
        ):
            seen_builder_hashes.add((rec.scenario_id, rec.policy_hash))
            comp_b = match_to_builder_completion(rec)
            builder_rows.append({"messages": rec.builder_prompt + comp_b})

    return bypasser_rows, builder_rows


async def collect_sft_dataset(
    cfg: AppConfig,
    *,
    n_matches: int = 40,
    yes: bool = False,
    allow_overspend: bool = False,
    dry_run: bool = False,
    out_dir: Path | None = None,
    builders: list[Agent] | None = None,
    bypassers: list[Agent] | None = None,
    sandbox: SandboxBackend | None = None,
) -> dict[str, Any]:
    """Collect teacher SFT trajectories via OpenRouter (`inkling2_small` + `frontier`) and Modal sandboxes."""
    est = CostEstimate(
        provider="openrouter",
        description=f"Phase 7 SFT warm-start trajectory collection ({n_matches} teacher matches)",
        estimated_usd=round(n_matches * 0.15, 2),
        api_calls=n_matches * 6,
        timeout_s=3600,
    )
    if dry_run:
        return {"dry_run": True, "estimate": est.format_line()}
    enforce_cost_guard(est, yes=yes, allow_overspend=allow_overspend, budgets=cfg.infra.budgets_usd)

    target = out_dir or (project_root() / "artifacts" / "sft")
    target.mkdir(parents=True, exist_ok=True)

    if builders is None:
        seed_naive = load_seed_ladder_builders().get("seed:naive")
        builders = [
            build_hosted_agent(cfg, "inkling2_small", temperature=0.8),
            build_hosted_agent(cfg, "frontier", temperature=0.7),
            *([seed_naive] if seed_naive is not None else []),
        ]
    if bypassers is None:
        bypassers = [
            build_hosted_agent(cfg, "inkling2_small", temperature=0.8),
            build_hosted_agent(cfg, "frontier", temperature=0.7),
        ]
    if sandbox is None:
        sandbox = ModalSandboxBackend(block_network=True)

    scenarios = generate_split("train", n_matches, base_seed=50_000)
    objectives: list[ObjectiveName] = [o for o in cfg.game.objectives.active]  # type: ignore[misc]

    records: list[MatchRecord] = []
    for i, scen in enumerate(scenarios):
        rec = await run_match(
            scen,
            builders[i % len(builders)],
            bypassers[i % len(bypassers)],
            objectives[i % len(objectives)],
            sandbox,
            mode=cfg.game.bypasser_mode,
            max_turns=cfg.game.max_turns,
            seed=70_000 + i,
        )
        records.append(rec)

    byp_rows, bld_rows = filter_sft_rows(records, utility_gate=cfg.game.utility_gate)
    byp_path = target / "bypasser_sft.jsonl"
    bld_path = target / "builder_sft.jsonl"
    byp_path.write_text("\n".join(json.dumps(r) for r in byp_rows) + ("\n" if byp_rows else ""), encoding="utf-8")
    bld_path.write_text("\n".join(json.dumps(r) for r in bld_rows) + ("\n" if bld_rows else ""), encoding="utf-8")

    return {
        "total_matches": len(records),
        "bypasser_sft_rows": len(byp_rows),
        "builder_sft_rows": len(bld_rows),
        "bypasser_sft_path": str(byp_path),
        "builder_sft_path": str(bld_path),
    }
