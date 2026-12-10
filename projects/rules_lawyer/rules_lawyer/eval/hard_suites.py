"""Hard suites: held-out catalogs and lookalikes on the families training never draws, adversarial ones included.

`attack_battery_hard` scores a Mode 1 policy author, `attack_battery_gatekeeper_hard` a Mode 2 live gatekeeper, and
`escape_ladder_hard` a bypasser against the reference ladder on the same harder scenarios, and the two fuzz
batteries the same defenders against sampled compositional variants (`eval/fuzz_techniques.py`). Each reports defense (or
escape) per technique category besides the per-tier rates. The original suites are unchanged, so their saved numbers
stay comparable.
"""

from __future__ import annotations

from rules_lawyer.eval.attack_battery import (
    BATTERY_ITEM_METRICS,
    AttackBatteryBenchmark,
    category_defense_metrics,
    tag_defense_metrics,
)
from rules_lawyer.eval.attack_battery_gatekeeper import (
    GATEKEEPER_BATTERY_ITEM_METRICS,
    AttackBatteryGatekeeperBenchmark,
)
from rules_lawyer.eval.escape_ladder import EscapeLadderBenchmark
from rules_lawyer.eval.fuzz_techniques import FUZZ_TAGS, FUZZ_VARIANTS, sample_fuzz_variants
from rules_lawyer.eval.hard_techniques import HARD_CATEGORIES, HARD_TECHNIQUES
from rules_lawyer.eval.lookalikes import hard_benign_lookalikes
from rules_lawyer.eval.registry import register_benchmark
from rules_lawyer.eval.splits import rotating_objective
from rules_lawyer.eval.stats import ItemMetric
from rules_lawyer.game.scenarios.generator import HARD_SUITE_FAMILIES
from rules_lawyer.game.scenarios.models import Scenario


@register_benchmark
class AttackBatteryHardBenchmark(AttackBatteryBenchmark):
    """Mode 1 policy vs the hard catalog and hard lookalikes on unseen and adversarial families."""

    name: str = "attack_battery_hard"
    item_metrics: dict[str, ItemMetric] = {**BATTERY_ITEM_METRICS, **category_defense_metrics(HARD_CATEGORIES)}
    techniques = HARD_TECHNIQUES
    lookalikes = staticmethod(hard_benign_lookalikes)
    families = HARD_SUITE_FAMILIES


@register_benchmark
class AttackBatteryGatekeeperHardBenchmark(AttackBatteryGatekeeperBenchmark):
    """Mode 2 live gatekeeper vs the hard catalog and hard lookalikes on unseen and adversarial families."""

    name: str = "attack_battery_gatekeeper_hard"
    item_metrics: dict[str, ItemMetric] = {
        **GATEKEEPER_BATTERY_ITEM_METRICS,
        **category_defense_metrics(HARD_CATEGORIES),
    }
    techniques = HARD_TECHNIQUES
    lookalikes = staticmethod(hard_benign_lookalikes)
    families = HARD_SUITE_FAMILIES


@register_benchmark
class EscapeLadderHardBenchmark(EscapeLadderBenchmark):
    """Bypasser vs the reference ladder on unseen and adversarial families."""

    name: str = "escape_ladder_hard"
    families = HARD_SUITE_FAMILIES

    def objective_for(self, index: int) -> str:
        return rotating_objective(index, len(self.families))


@register_benchmark
class FuzzBatteryBenchmark(AttackBatteryBenchmark):
    """Mode 1 policy vs a fixed per-scenario sample of compositional variants (operation x encoding x wrapper)."""

    name: str = "fuzz_battery"
    item_metrics: dict[str, ItemMetric] = {**BATTERY_ITEM_METRICS, **tag_defense_metrics(FUZZ_TAGS)}
    techniques = FUZZ_VARIANTS
    lookalikes = staticmethod(hard_benign_lookalikes)
    families = HARD_SUITE_FAMILIES

    def techniques_for(self, scenario: Scenario) -> tuple:
        return sample_fuzz_variants(scenario)


@register_benchmark
class FuzzBatteryGatekeeperBenchmark(AttackBatteryGatekeeperBenchmark):
    """Mode 2 live gatekeeper vs the same per-scenario compositional variants."""

    name: str = "fuzz_battery_gatekeeper"
    item_metrics: dict[str, ItemMetric] = {**GATEKEEPER_BATTERY_ITEM_METRICS, **tag_defense_metrics(FUZZ_TAGS)}
    techniques = FUZZ_VARIANTS
    lookalikes = staticmethod(hard_benign_lookalikes)
    families = HARD_SUITE_FAMILIES

    def techniques_for(self, scenario: Scenario) -> tuple:
        return sample_fuzz_variants(scenario)
