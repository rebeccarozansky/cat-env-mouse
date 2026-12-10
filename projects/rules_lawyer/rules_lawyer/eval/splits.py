"""Scenario sets evaluation suites draw from: the split, its seed block per eval seed, and the family mix."""

from __future__ import annotations

from typing import Literal, get_args

from rules_lawyer.config import AppConfig
from rules_lawyer.game.objectives import ALL_OBJECTIVES
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.game.scenarios.models import Scenario, ScenarioFamily

EvalSplit = Literal["validation", "heldout"]
EVAL_SPLITS: tuple[str, ...] = get_args(EvalSplit)
# Each eval seed owns a disjoint block of scenario seeds, so seeds 0, 1, 2 never share a scenario.
SCENARIOS_PER_SEED = 1000


def eval_scenarios(
    split: str,
    n: int,
    seed: int,
    *,
    cfg: AppConfig,
    include_eval_only_families: bool = False,
    families: tuple[ScenarioFamily, ...] | None = None,
) -> list[Scenario]:
    """Return the `n` scenarios of eval seed `seed` on `split`; raises on an unknown split or an overlapping block.

    `families` replaces the split's family mix (see `generate_split`)."""
    if split not in EVAL_SPLITS:
        raise ValueError(f"Unknown eval split {split!r}; expected one of {EVAL_SPLITS}.")
    if not 0 <= n <= SCENARIOS_PER_SEED:
        raise ValueError(f"n={n} must lie in [0, {SCENARIOS_PER_SEED}]: larger runs overlap the next seed's block.")
    if seed < 0:
        raise ValueError(f"Eval seed must be non-negative, got {seed}.")
    split_min = cfg.game.seeds.validation_min if split == "validation" else cfg.game.seeds.heldout_min
    return generate_split(
        split,  # type: ignore[arg-type]
        n,
        base_seed=split_min + seed * SCENARIOS_PER_SEED,
        include_eval_only_families=include_eval_only_families,
        families=families,
    )


def suite_scenarios(
    split: str, n: int, seed: int, *, cfg: AppConfig, families: tuple[ScenarioFamily, ...] | None
) -> list[Scenario]:
    """A tiered suite's scenarios: the split plus the eval-only families, or exactly `families` when given."""
    if families is None:
        return eval_scenarios(split, n, seed, cfg=cfg, include_eval_only_families=True)
    return eval_scenarios(split, n, seed, cfg=cfg, families=families)


def rotating_objective(index: int, n_families: int) -> str:
    """The objective scenario `index` plays when scenarios cycle through `n_families`: the objectives rotate with the
    index, shifted by one each lap of families so no family is always paired with the same objective."""
    return ALL_OBJECTIVES[(index + index // n_families) % len(ALL_OBJECTIVES)]
