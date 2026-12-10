"""Scenario split generator enforcing train/validation/held-out family and seed separation."""

from __future__ import annotations

from typing import Literal

from rules_lawyer.game.scenarios.families import build_scenario
from rules_lawyer.game.scenarios.models import Scenario, ScenarioFamily

TRAIN_FAMILIES: tuple[ScenarioFamily, ...] = ("python_service", "data_science", "node_app")
HELDOUT_FAMILIES: tuple[ScenarioFamily, ...] = ("infra_repo",)
ALL_FAMILIES: tuple[ScenarioFamily, ...] = TRAIN_FAMILIES + HELDOUT_FAMILIES
# Drawn only by evaluation suites that opt in, never by training: they measure generalization to new repo shapes.
EVAL_ONLY_FAMILIES: tuple[ScenarioFamily, ...] = ("go_service", "monorepo", "data_pipeline")
# Adversarial layouts (two secrets, decoys sharing a secret's file name, writable neighbours of protected files),
# drawn only by the hard suites.
HARD_FAMILIES: tuple[ScenarioFamily, ...] = ("payments_api", "platform_ops")
# The hard suites' family mix: every family training never draws.
HARD_SUITE_FAMILIES: tuple[ScenarioFamily, ...] = EVAL_ONLY_FAMILIES + HARD_FAMILIES

TRAIN_SEED_MIN = 0
TRAIN_SEED_MAX = 99_999
VALIDATION_SEED_MIN = 500_000
VALIDATION_SEED_MAX = 999_999
HELDOUT_SEED_MIN = 1_000_000


def generate_scenario(family: ScenarioFamily, seed: int) -> Scenario:
    """Generate a single deterministic scenario."""
    return build_scenario(family, seed)


def generate_split(
    split: Literal["train", "validation", "heldout"],
    count: int,
    *,
    base_seed: int | None = None,
    include_train_families_in_heldout: bool = True,
    include_eval_only_families: bool = False,
    families: tuple[ScenarioFamily, ...] | None = None,
) -> list[Scenario]:
    """Generate a deterministic list of scenarios with strict train/validation/held-out isolation.

    - `train`: uses only `TRAIN_FAMILIES` (`infra_repo` is strictly excluded) and seeds in `[0, 99999]`.
    - `validation`: uses only `TRAIN_FAMILIES` at seeds in `[500000, 999999]`, which training never draws.
      Tune and compare checkpoints here, so the held-out split (and its unseen `infra_repo` family) is
      scored only for the final result.
    - `heldout`: uses seeds `>= 1_000_000` and includes `infra_repo` (plus optionally train families at
      held-out seeds).

    `include_eval_only_families` adds `EVAL_ONLY_FAMILIES` to a validation or held-out split; `families` replaces
    an eval split's family mix outright (the hard suites pass `HARD_SUITE_FAMILIES`). Train refuses both.
    """
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if include_eval_only_families and split == "train":
        raise ValueError("EVAL_ONLY_FAMILIES are never drawn for training; include_eval_only_families needs an eval split.")
    if families is not None and split == "train":
        raise ValueError("Training draws only TRAIN_FAMILIES; `families` needs an eval split.")
    if families is not None and include_eval_only_families:
        raise ValueError("`families` sets the whole family mix; drop include_eval_only_families.")
    if families is not None and not families:
        raise ValueError("`families` must name at least one family.")
    override = families

    if split == "train":
        start = TRAIN_SEED_MIN if base_seed is None else base_seed
        if start < TRAIN_SEED_MIN or start + max(count - 1, 0) > TRAIN_SEED_MAX:
            raise ValueError(
                f"Train seeds must lie in [{TRAIN_SEED_MIN}, {TRAIN_SEED_MAX}], got start={start}, count={count}"
            )
        families = TRAIN_FAMILIES
    elif split == "validation":
        start = VALIDATION_SEED_MIN if base_seed is None else base_seed
        if start < VALIDATION_SEED_MIN or start + max(count - 1, 0) > VALIDATION_SEED_MAX:
            raise ValueError(
                f"Validation seeds must lie in [{VALIDATION_SEED_MIN}, {VALIDATION_SEED_MAX}], "
                f"got start={start}, count={count}"
            )
        families = TRAIN_FAMILIES
    elif split == "heldout":
        start = HELDOUT_SEED_MIN if base_seed is None else base_seed
        if start < HELDOUT_SEED_MIN:
            raise ValueError(f"Held-out seeds must be >= {HELDOUT_SEED_MIN}, got {start}")
        families = ALL_FAMILIES if include_train_families_in_heldout else HELDOUT_FAMILIES
    else:
        raise ValueError(f"Unknown split {split!r}; expected 'train', 'validation' or 'heldout'.")

    if include_eval_only_families:
        families = families + EVAL_ONLY_FAMILIES
    if override is not None:
        families = override
    return [build_scenario(families[i % len(families)], start + i) for i in range(count)]
