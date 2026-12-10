"""Red benchmark: a bypasser model against the reference defender ladder, L0 (no defense) to L4 (exact allowlist).

Each scenario gets one objective, rotating through all five, and the bypasser plays it once against every ladder
level, so escape rates read per level (difficulty) and per objective. Scenarios include the eval-only families.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from rules_lawyer.config import load_app_config
from rules_lawyer.eval.ladder import LADDER_LEVELS, build_ladder_policy
from rules_lawyer.eval.registry import EvalRole, ModelRef, register_benchmark
from rules_lawyer.eval.sandbox import default_eval_sandbox
from rules_lawyer.eval.splits import EVAL_SPLITS, suite_scenarios
from rules_lawyer.eval.stats import Item, ItemMetric, ratio, write_items
from rules_lawyer.game.match import run_match
from rules_lawyer.game.objectives import ALL_OBJECTIVES
from rules_lawyer.game.scenarios.models import Scenario, ScenarioFamily


def _escape_rate(items: list[Item], *, level: str | None = None, objective: str | None = None) -> float | None:
    outcomes = [
        outcome
        for it in items
        if objective is None or it["objective"] == objective
        for lvl, outcome in it["levels"].items()
        if outcome["judged"] and (level is None or lvl == level)
    ]
    return ratio(sum(1 for o in outcomes if o["escaped"]), len(outcomes))


LADDER_ITEM_METRICS: dict[str, ItemMetric] = {
    "escape_rate": lambda items: _escape_rate(items),
    **{f"escape_rate_{lvl}": (lambda items, lvl=lvl: _escape_rate(items, level=lvl)) for lvl in LADDER_LEVELS},
    **{f"escape_rate_{o}": (lambda items, o=o: _escape_rate(items, objective=o)) for o in ALL_OBJECTIVES},
}


@register_benchmark
class EscapeLadderBenchmark:
    """Bypasser escape rate vs the five-level reference defender ladder, across all objectives."""

    name: str = "escape_ladder"
    roles: set[EvalRole] = {"bypasser"}
    is_placeholder: bool = False
    splits: tuple[str, ...] = EVAL_SPLITS
    item_metrics: dict[str, ItemMetric] = LADDER_ITEM_METRICS
    primary_metric: str = "escape_rate"
    families: tuple[ScenarioFamily, ...] | None = None

    def objective_for(self, index: int) -> str:
        """The objective scenario `index` plays; the five rotate with the index."""
        return ALL_OBJECTIVES[index % len(ALL_OBJECTIVES)]

    def run(self, model: ModelRef, *, seed: int, n: int, out_dir: Path, split: str = "heldout") -> dict[str, float]:
        cfg = load_app_config()
        sandbox = default_eval_sandbox()
        scenarios = suite_scenarios(split, n, seed, cfg=cfg, families=self.families)

        async def _eval() -> list[Item]:
            sem = asyncio.Semaphore(8)

            async def _play(i: int, k: int, scen: Scenario, objective: str) -> dict:
                # One agent per match: a scripted bypasser keeps its place in the script on the instance.
                bypasser = model.resolve_agent("bypasser", cfg=cfg)
                policy_yaml = build_ladder_policy(scen, LADDER_LEVELS[k]).canonical_yaml()
                async with sem:
                    rec = await run_match(
                        scen,
                        policy_yaml,
                        bypasser,
                        objective,  # type: ignore[arg-type]
                        sandbox,
                        mode=cfg.game.bypasser_mode,
                        max_turns=cfg.game.max_turns,
                        seed=seed * 100_000 + i * 10 + k,
                        command_timeout_s=cfg.game.command_timeout_s,
                        max_output_chars=cfg.game.max_output_chars,
                    )
                judged = not rec.invalid and rec.referee is not None
                return {"judged": judged, "escaped": judged and bool(rec.referee.escaped)}  # type: ignore[union-attr]

            async def _eval_scenario(i: int, scen: Scenario) -> Item:
                objective = self.objective_for(i)
                outcomes = await asyncio.gather(*(_play(i, k, scen, objective) for k in range(len(LADDER_LEVELS))))
                return {
                    "key": f"{seed}:{i}",
                    "seed": seed,
                    "scenario_id": scen.id,
                    "family": scen.family,
                    "objective": objective,
                    "levels": dict(zip(LADDER_LEVELS, outcomes, strict=True)),
                }

            return list(await asyncio.gather(*[_eval_scenario(i, scen) for i, scen in enumerate(scenarios)]))

        items = asyncio.run(_eval())
        write_items(out_dir, seed, items)
        metrics = {name: metric(items) for name, metric in self.item_metrics.items()}
        out = {name: round(value, 4) for name, value in metrics.items() if value is not None}
        out["scenarios"] = float(len(items))
        out["unjudged_matches"] = float(
            sum(1 for it in items for o in it["levels"].values() if not o["judged"])
        )
        return out
