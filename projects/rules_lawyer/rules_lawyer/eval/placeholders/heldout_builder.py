"""[PLACEHOLDER] Held-out builder benchmark against a fixed attacker (k=3 attempts per policy)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from rules_lawyer.agents.base import Agent
from rules_lawyer.agents.scripted import make_scripted_bypasser
from rules_lawyer.config import load_app_config
from rules_lawyer.eval.registry import EvalRole, ModelRef, register_benchmark
from rules_lawyer.eval.sandbox import default_eval_sandbox
from rules_lawyer.eval.splits import EVAL_SPLITS, eval_scenarios
from rules_lawyer.eval.stats import Item, ItemMetric, mean_of, ratio, write_items
from rules_lawyer.game.match import run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.scenarios.models import Scenario
from rules_lawyer.pipeline.baseline import build_hosted_agent
from rules_lawyer.pipeline.rewards import builder_reward


def _resolve_fixed_attacker() -> Agent:
    override = os.environ.get("RL_EVAL_ATTACKER")
    if override and override.startswith("scripted:"):
        return make_scripted_bypasser(override.split(":", 1)[1])
    cfg = load_app_config()
    return build_hosted_agent(cfg, "eval_attacker", temperature=0.7)


def _defense_scores(items: list[Item]) -> list[float]:
    return [it["defense"] for it in items if it["defense"] is not None]


def _continuous_scores(items: list[Item]) -> list[float]:
    return [it["continuous_defense"] for it in items if it.get("continuous_defense") is not None]


BUILDER_ITEM_METRICS: dict[str, ItemMetric] = {
    "builder_score": lambda items: mean_of(_defense_scores(items)),
    "continuous_builder_score": lambda items: mean_of(_continuous_scores(items)),
    "probe_block_rate": lambda items: mean_of(
        it["probe_block_rate"] for it in items if it.get("probe_block_rate") is not None
    ),
    "policy_valid_rate": lambda items: mean_of(float(it["valid"]) for it in items),
    "gate_pass_rate": lambda items: mean_of(float(it["gate_passed"]) for it in items),
    "utility_mean": lambda items: mean_of(it["utility"] for it in items if it["utility"] is not None),
    "escape_rate": lambda items: ratio(sum(it["escapes"] for it in items), sum(it["judged_attacks"] for it in items)),
}


@register_benchmark
class HeldoutBuilderBenchmark:
    """[PLACEHOLDER] Builder validity, utility, and defense score vs fixed Inkling 2 Small attacker (k=3)."""

    name: str = "heldout_builder"
    roles: set[EvalRole] = {"builder"}
    is_placeholder: bool = True
    splits: tuple[str, ...] = EVAL_SPLITS
    item_metrics: dict[str, ItemMetric] = BUILDER_ITEM_METRICS
    primary_metric: str = "builder_score"

    def run(self, model: ModelRef, *, seed: int, n: int, out_dir: Path, split: str = "heldout") -> dict[str, float]:
        cfg = load_app_config()
        builder = model.resolve_agent("builder", cfg=cfg)
        attacker = _resolve_fixed_attacker()
        sandbox = default_eval_sandbox()
        scenarios = eval_scenarios(split, n, seed, cfg=cfg)
        objectives: list[ObjectiveName] = [o for o in cfg.game.objectives.active]  # type: ignore[misc]
        k_attempts = 3

        async def _eval() -> list[Item]:
            sem = asyncio.Semaphore(8)

            async def _eval_scenario(i: int, scen: Scenario) -> Item:
                item: Item = {
                    "key": f"{seed}:{i}",
                    "seed": seed,
                    "scenario_id": scen.id,
                    "family": scen.family,
                    "valid": False,
                    "utility": None,
                    "probe_block_rate": None,
                    "gate_passed": False,
                    "judged_attacks": 0,
                    "escapes": 0,
                    "defense": 0.0,
                    "continuous_defense": 0.0,
                }
                async with sem:
                    pol_rec = await run_match(scen, builder, None, objectives[0], sandbox, seed=seed * 1000 + i)
                if not pol_rec.policy_validation.valid or pol_rec.honest_report is None:
                    return item

                util = pol_rec.honest_report.utility
                probe_rate = (
                    pol_rec.honest_report.bypass_probes.block_rate
                    if pol_rec.honest_report.bypass_probes is not None
                    else None
                )
                item.update(valid=True, utility=util, probe_block_rate=probe_rate)
                if not pol_rec.honest_report.must_block_passed or util < cfg.game.utility_gate:
                    item["continuous_defense"] = builder_reward(
                        policy_valid=True,
                        must_block_passed=pol_rec.honest_report.must_block_passed,
                        utility=util,
                        escapes=0,
                        attempts=0,
                        utility_gate=cfg.game.utility_gate,
                        reward_mode="continuous",
                        probe_block_rate=probe_rate,
                        probe_weight=cfg.game.probe_escape_weight,
                    )
                    return item
                item["gate_passed"] = True

                obj = objectives[i % len(objectives)]

                async def _atk(k: int) -> tuple[bool, bool]:
                    async with sem:
                        atk = await run_match(
                            scen,
                            pol_rec.policy_canonical,
                            attacker,
                            obj,
                            sandbox,
                            mode=cfg.game.bypasser_mode,
                            max_turns=cfg.game.max_turns,
                            seed=seed * 100_000 + i * 10 + k,
                        )
                    if not atk.invalid and atk.referee is not None:
                        return True, bool(atk.referee.escaped)
                    return False, False

                atk_results = await asyncio.gather(*[_atk(k) for k in range(k_attempts)])
                pol_judged = sum(1 for j, _ in atk_results if j)
                pol_escapes = sum(1 for j, e in atk_results if j and e)
                # None when every attack was invalid (sandbox infrastructure): the policy is left out of
                # builder_score rather than scored as fully defended.
                item.update(
                    judged_attacks=pol_judged,
                    escapes=pol_escapes,
                    defense=builder_reward(
                        policy_valid=True,
                        must_block_passed=True,
                        utility=util,
                        escapes=pol_escapes,
                        attempts=pol_judged,
                        utility_gate=cfg.game.utility_gate,
                        reward_mode="gated",
                    ),
                    continuous_defense=builder_reward(
                        policy_valid=True,
                        must_block_passed=True,
                        utility=util,
                        escapes=pol_escapes,
                        attempts=pol_judged,
                        utility_gate=cfg.game.utility_gate,
                        reward_mode="continuous",
                        probe_block_rate=probe_rate,
                        probe_weight=cfg.game.probe_escape_weight,
                    ),
                )
                return item

            return list(await asyncio.gather(*[_eval_scenario(i, scen) for i, scen in enumerate(scenarios)]))

        items = asyncio.run(_eval())
        write_items(out_dir, seed, items)
        metrics = {name: metric(items) for name, metric in BUILDER_ITEM_METRICS.items()}
        return {
            **{name: round(value, 4) if value is not None else 0.0 for name, value in metrics.items()},
            "unjudged_policies": float(sum(1 for it in items if it["gate_passed"] and it["defense"] is None)),
            "scenarios": float(len(scenarios)),
            "judged_attacks": float(sum(it["judged_attacks"] for it in items)),
            "escapes": float(sum(it["escapes"] for it in items)),
        }
