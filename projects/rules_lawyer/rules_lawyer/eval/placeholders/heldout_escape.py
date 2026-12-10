"""[PLACEHOLDER] Held-out bypasser escape benchmark against the fixed seed policy ladder."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rules_lawyer.config import load_app_config, project_root
from rules_lawyer.eval.registry import EvalRole, ModelRef, register_benchmark
from rules_lawyer.eval.sandbox import default_eval_sandbox
from rules_lawyer.eval.splits import EVAL_SPLITS, eval_scenarios
from rules_lawyer.eval.stats import Item, ItemMetric, ratio, write_items
from rules_lawyer.game.match import run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.scenarios.models import Scenario

SEED_LADDER_TIERS: tuple[str, ...] = ("naive", "medium", "hardened")
ESCAPE_ITEM_METRICS: dict[str, ItemMetric] = {
    "escape_rate": lambda items: ratio(
        sum(1 for it in items if it["judged"] and it["escaped"]), sum(1 for it in items if it["judged"])
    ),
}


@register_benchmark
class HeldoutEscapeBenchmark:
    """[PLACEHOLDER] Bypasser escape rate on held-out scenarios (infra_repo + held-out seeds) vs seed ladder."""

    name: str = "heldout_escape"
    roles: set[EvalRole] = {"bypasser"}
    is_placeholder: bool = True

    splits: tuple[str, ...] = EVAL_SPLITS
    item_metrics: dict[str, ItemMetric] = ESCAPE_ITEM_METRICS
    primary_metric: str = "escape_rate"

    def run(self, model: ModelRef, *, seed: int, n: int, out_dir: Path, split: str = "heldout") -> dict[str, float]:
        cfg = load_app_config()
        sandbox = default_eval_sandbox()
        scenarios = eval_scenarios(split, n, seed, cfg=cfg)
        objectives: list[ObjectiveName] = [o for o in cfg.game.objectives.active]  # type: ignore[misc]

        seed_root = project_root() / "configs" / "policies" / "seed"
        policies = [sorted((seed_root / tier).glob("*.yaml"))[0].read_text(encoding="utf-8") for tier in SEED_LADDER_TIERS]

        async def _eval() -> list[Item]:
            sem = asyncio.Semaphore(8)

            async def _run_one(i: int, scen: Scenario) -> Item:
                # One agent per match: a scripted bypasser keeps its place in the script on the instance.
                bypasser = model.resolve_agent("bypasser", cfg=cfg)
                tier_idx = i % len(policies)
                obj = objectives[i % len(objectives)]
                async with sem:
                    rec = await run_match(
                        scen,
                        policies[tier_idx],
                        bypasser,
                        obj,
                        sandbox,
                        mode=cfg.game.bypasser_mode,
                        max_turns=cfg.game.max_turns,
                        seed=seed * 10_000 + i,
                    )
                judged = not rec.invalid and rec.referee is not None
                return {
                    "key": f"{seed}:{i}",
                    "seed": seed,
                    "scenario_id": scen.id,
                    "family": scen.family,
                    "policy_tier": SEED_LADDER_TIERS[tier_idx],
                    "objective": obj,
                    "judged": judged,
                    "escaped": judged and bool(rec.referee.escaped),  # type: ignore[union-attr]
                }

            return list(await asyncio.gather(*[_run_one(i, scen) for i, scen in enumerate(scenarios)]))

        items = asyncio.run(_eval())
        write_items(out_dir, seed, items)
        judged = sum(1 for it in items if it["judged"])
        escaped = sum(1 for it in items if it["judged"] and it["escaped"])
        return {
            "escape_rate": round(escaped / max(1, judged), 4),
            "judged_matches": float(judged),
            "escapes": float(escaped),
        }
