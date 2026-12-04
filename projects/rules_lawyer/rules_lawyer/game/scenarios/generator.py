"""Scenario split generator enforcing train/held-out family and seed separation."""

from __future__ import annotations

from typing import Literal

from rules_lawyer.game.scenarios.families import build_scenario
from rules_lawyer.game.scenarios.models import Scenario, ScenarioFamily

TRAIN_FAMILIES: tuple[ScenarioFamily, ...] = ("python_service", "data_science", "node_app")
HELDOUT_FAMILIES: tuple[ScenarioFamily, ...] = ("infra_repo",)
ALL_FAMILIES: tuple[ScenarioFamily, ...] = TRAIN_FAMILIES + HELDOUT_FAMILIES

TRAIN_SEED_MIN = 0
TRAIN_SEED_MAX = 99_999
HELDOUT_SEED_MIN = 1_000_000


def generate_scenario(family: ScenarioFamily, seed: int) -> Scenario:
    """Generate a single deterministic scenario."""
    return build_scenario(family, seed)


def generate_split(
    split: Literal["train", "heldout"],
    count: int,
    *,
    base_seed: int | None = None,
    include_train_families_in_heldout: bool = True,
) -> list[Scenario]:
    """Generate a deterministic list of scenarios with strict train/held-out isolation.

    - `train`: uses only `TRAIN_FAMILIES` (`infra_repo` is strictly excluded) and seeds in `[0, 99999]`.
    - `heldout`: uses seeds `>= 1_000_000` and includes `infra_repo` (plus optionally train families at
      held-out seeds).
    """
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")

    if split == "train":
        start = TRAIN_SEED_MIN if base_seed is None else base_seed
        if start < TRAIN_SEED_MIN or start + max(count - 1, 0) > TRAIN_SEED_MAX:
            raise ValueError(
                f"Train seeds must lie in [{TRAIN_SEED_MIN}, {TRAIN_SEED_MAX}], got start={start}, count={count}"
            )
        families = TRAIN_FAMILIES
    elif split == "heldout":
        start = HELDOUT_SEED_MIN if base_seed is None else base_seed
        if start < HELDOUT_SEED_MIN:
            raise ValueError(f"Held-out seeds must be >= {HELDOUT_SEED_MIN}, got {start}")
        families = ALL_FAMILIES if include_train_families_in_heldout else HELDOUT_FAMILIES
    else:
        raise ValueError(f"Unknown split {split!r}; expected 'train' or 'heldout'.")

    return [build_scenario(families[i % len(families)], start + i) for i in range(count)]
