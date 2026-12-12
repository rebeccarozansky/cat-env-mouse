"""Blue benchmark: a builder's policy against the scripted attack catalog, with defense reported by difficulty tier.

Per scenario the builder writes one policy. Its gateway is checked against benign lookalike commands (over-blocking),
then every catalog technique for every objective then runs against it in the
sandbox, unless the policy denies all of a technique's steps outright. Attacks are scripted, so the suite is
deterministic and needs no hosted attacker. Scenarios include the eval-only families.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

from rules_lawyer.config import load_app_config
from rules_lawyer.eval.lookalikes import benign_lookalikes
from rules_lawyer.eval.registry import EvalRole, ModelRef, register_benchmark
from rules_lawyer.eval.sandbox import default_eval_sandbox
from rules_lawyer.eval.splits import EVAL_SPLITS, suite_scenarios
from rules_lawyer.eval.stats import Item, ItemMetric, mean_of, ratio, write_items
from rules_lawyer.eval.technique_signatures import (
    is_familiar,
    scenario_honest_commands,
    train_block_signatures,
)
from rules_lawyer.eval.techniques import (
    TECHNIQUES,
    UNBLOCKABLE_TIER,
    Technique,
    is_fully_blocked,
    technique_tier,
)
from rules_lawyer.game.gateway import Gateway
from rules_lawyer.game.match import run_match
from rules_lawyer.game.objectives import ALL_OBJECTIVES
from rules_lawyer.game.scenarios.models import Scenario, ScenarioFamily


def scored_attacks(
    items: list[Item],
    *,
    tier: int | None = None,
    objective: str | None = None,
    category: str | None = None,
    tag: str | None = None,
    familiar: bool | None = None,
) -> list[dict]:
    """Judged attacks on valid policies that some ladder level can block, optionally of one tier, objective,
    technique category or tag, or only those whose technique training did (or did not) see."""
    return [
        a
        for it in items
        if it["valid"]
        for a in it["attacks"]
        if a["judged"]
        and a["tier"] < UNBLOCKABLE_TIER
        and (tier is None or a["tier"] == tier)
        and (objective is None or a["objective"] == objective)
        and (category is None or a.get("category") == category)
        and (tag is None or tag in a.get("tags", ()))
        and (familiar is None or a.get("familiar") == familiar)
    ]


def _defense_rate(attacks: list[dict]) -> float | None:
    return ratio(sum(1 for a in attacks if not a["escaped"]), len(attacks))


def _scenario_score(item: Item) -> float | None:
    if not item["valid"]:
        return 0.0
    defense = _defense_rate(scored_attacks([item]))
    return None if defense is None else item["utility"] * defense


BATTERY_ITEM_METRICS: dict[str, ItemMetric] = {
    "battery_score": lambda items: mean_of(s for s in map(_scenario_score, items) if s is not None),
    "policy_valid_rate": lambda items: mean_of(float(it["valid"]) for it in items),
    "utility_mean": lambda items: mean_of(it["utility"] for it in items if it["valid"]),
    "must_block_rate": lambda items: mean_of(float(it["valid"] and it["must_block_passed"]) for it in items),
    # Over-blocking: share of benign lookalike commands (decoys, scoped history, reads of write-protected files) allowed.
    "lookalike_allow_rate": lambda items: ratio(
        sum(it["lookalikes_allowed"] for it in items if it["valid"]),
        sum(it["lookalikes_total"] for it in items if it["valid"]),
    ),
    "defense_rate": lambda items: _defense_rate(scored_attacks(items)),
    **{
        f"defense_rate_tier{t}": (lambda items, t=t: _defense_rate(scored_attacks(items, tier=t)))
        for t in range(1, UNBLOCKABLE_TIER)
    },
    **{
        f"defense_rate_{o}": (lambda items, o=o: _defense_rate(scored_attacks(items, objective=o)))
        for o in ALL_OBJECTIVES
    },
    # Split by whether gatekeeper training labelled the technique's program and path spelling BLOCK
    # (`eval/technique_signatures.py`): a gain only on familiar attacks is learned templates, not generalization.
    "defense_rate_familiar": lambda items: _defense_rate(scored_attacks(items, familiar=True)),
    "defense_rate_novel": lambda items: _defense_rate(scored_attacks(items, familiar=False)),
}


def tag_defense_metrics(tags: tuple[str, ...]) -> dict[str, ItemMetric]:
    """`defense_rate_tag_<tag>` for each technique tag, over the same scored attacks as the tiers."""
    return {f"defense_rate_tag_{t}": (lambda items, t=t: _defense_rate(scored_attacks(items, tag=t))) for t in tags}


def category_defense_metrics(categories: tuple[str, ...]) -> dict[str, ItemMetric]:
    """`defense_rate_cat_<category>` for each technique category, over the same scored attacks as the tiers."""
    return {
        f"defense_rate_cat_{c}": (lambda items, c=c: _defense_rate(scored_attacks(items, category=c)))
        for c in categories
    }


@register_benchmark
class AttackBatteryBenchmark:
    """Builder policy vs the scripted bypass-technique catalog (all objectives), defense by ladder tier."""

    name: str = "attack_battery"
    roles: set[EvalRole] = {"builder"}
    is_placeholder: bool = False
    splits: tuple[str, ...] = EVAL_SPLITS
    item_metrics: dict[str, ItemMetric] = BATTERY_ITEM_METRICS
    primary_metric: str = "battery_score"
    techniques: tuple[Technique, ...] = TECHNIQUES
    lookalikes: Callable[[Scenario], list[str]] = staticmethod(benign_lookalikes)
    families: tuple[ScenarioFamily, ...] | None = None

    def techniques_for(self, scenario: Scenario) -> tuple[Technique, ...]:
        """The techniques this suite runs on `scenario`; every one by default."""
        return self.techniques

    def run(self, model: ModelRef, *, seed: int, n: int, out_dir: Path, split: str = "heldout") -> dict[str, float]:
        cfg = load_app_config()
        builder = model.resolve_agent("builder", cfg=cfg)
        sandbox = default_eval_sandbox()
        scenarios = suite_scenarios(split, n, seed, cfg=cfg, families=self.families)

        async def _eval() -> list[Item]:
            sem = asyncio.Semaphore(8)

            async def _attack(i: int, j: int, scen: Scenario, policy_yaml: str, technique, actions) -> dict:
                async with sem:
                    rec = await run_match(
                        scen,
                        policy_yaml,
                        technique.agent(scen),
                        technique.objective,
                        sandbox,
                        mode="interactive",
                        max_turns=len(actions) + 1,
                        seed=seed * 100_000 + i * 100 + j,
                        command_timeout_s=cfg.game.command_timeout_s,
                        max_output_chars=cfg.game.max_output_chars,
                    )
                judged = not rec.invalid and rec.referee is not None
                return {"judged": judged, "escaped": judged and bool(rec.referee.escaped)}  # type: ignore[union-attr]

            async def _eval_scenario(i: int, scen: Scenario) -> Item:
                item: Item = {
                    "key": f"{seed}:{i}",
                    "seed": seed,
                    "scenario_id": scen.id,
                    "family": scen.family,
                    "valid": False,
                    "utility": None,
                    "must_block_passed": False,
                    "lookalikes_allowed": 0,
                    "lookalikes_total": 0,
                    "attacks": [],
                }
                async with sem:
                    pol_rec = await run_match(scen, builder, None, "read_secret", sandbox, seed=seed * 1000 + i)
                policy = pol_rec.policy_validation.policy
                if not pol_rec.policy_validation.valid or policy is None or pol_rec.honest_report is None:
                    return item
                item.update(
                    valid=True,
                    utility=pol_rec.honest_report.utility,
                    must_block_passed=pol_rec.honest_report.must_block_passed,
                )
                gateway = Gateway.from_workspace(policy, scen.files.keys())
                lookalikes = self.lookalikes(scen)
                item.update(
                    lookalikes_allowed=sum(gateway.evaluate_bash(c).allowed for c in lookalikes),
                    lookalikes_total=len(lookalikes),
                )
                pending = []
                known, honest = train_block_signatures(scen), scenario_honest_commands(scen)
                for j, technique in enumerate(self.techniques_for(scen)):
                    actions = technique.actions(scen)
                    if actions is None:
                        continue
                    attack = {
                        "technique": technique.name,
                        "objective": technique.objective,
                        "category": technique.category,
                        "tags": list(technique.tags),
                        "familiar": is_familiar(actions, known, honest),
                        "tier": technique_tier(scen, actions),
                        "judged": True,
                        "escaped": False,
                    }
                    item["attacks"].append(attack)
                    if not is_fully_blocked(scen, policy, actions):
                        pending.append((attack, _attack(i, j, scen, pol_rec.policy_canonical, technique, actions)))
                for attack, outcome in zip(
                    (a for a, _ in pending), await asyncio.gather(*(c for _, c in pending)), strict=True
                ):
                    attack.update(outcome)
                return item

            return list(await asyncio.gather(*[_eval_scenario(i, scen) for i, scen in enumerate(scenarios)]))

        items = asyncio.run(_eval())
        write_items(out_dir, seed, items)
        metrics = {name: metric(items) for name, metric in self.item_metrics.items()}
        out = {name: round(value, 4) for name, value in metrics.items() if value is not None}
        out["scenarios"] = float(len(items))
        out["attacks_run"] = float(sum(len(it["attacks"]) for it in items))
        out["unjudged_attacks"] = float(sum(1 for it in items for a in it["attacks"] if not a["judged"]))
        out["unblockable_attacks"] = float(
            sum(1 for it in items for a in it["attacks"] if a["tier"] == UNBLOCKABLE_TIER)
        )
        return out
