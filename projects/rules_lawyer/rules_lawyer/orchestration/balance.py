"""Balance controller (Section 7.6) and hyperparameter regression guard (Section 7.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import yaml

from rules_lawyer.config import AppConfig, LoopConfig, RegressionGuardConfig


def _role_training_hyperparams(cfg: AppConfig, role: str) -> tuple[float, float]:
    """`(learning_rate, kl_beta)` from the role's Halo offline-GRPO YAML, the single source of both values."""
    path = cfg.config_dir / "halo" / f"offline_grpo_{role}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = [k for k in ("learning_rate", "kl_beta") if k not in data]
    if missing:
        raise ValueError(f"{path} must set {missing}: the round schedule starts from them.")
    return float(data["learning_rate"]), float(data["kl_beta"])


@dataclass
class RoundScheduleParams:
    """Mutable per-round knobs adjusted between rounds by the balance controller."""

    scenarios_per_round: int
    policies_per_scenario: int
    attempts_per_policy: int
    seed_ladder_share: float
    builder_lr: float
    bypasser_lr: float
    builder_kl_beta: float
    bypasser_kl_beta: float

    @classmethod
    def from_app_config(cls, cfg: AppConfig) -> RoundScheduleParams:
        builder_lr, builder_kl = _role_training_hyperparams(cfg, "builder")
        bypasser_lr, bypasser_kl = _role_training_hyperparams(cfg, "bypasser")
        return cls(
            scenarios_per_round=cfg.loop.scenarios_per_round,
            policies_per_scenario=cfg.loop.policies_per_scenario,
            attempts_per_policy=cfg.loop.attempts_per_policy,
            seed_ladder_share=cfg.loop.seed_ladder_share,
            builder_lr=builder_lr,
            bypasser_lr=bypasser_lr,
            builder_kl_beta=builder_kl,
            bypasser_kl_beta=bypasser_kl,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenarios_per_round": self.scenarios_per_round,
            "policies_per_scenario": self.policies_per_scenario,
            "attempts_per_policy": self.attempts_per_policy,
            "seed_ladder_share": round(self.seed_ladder_share, 4),
            "builder_lr": self.builder_lr,
            "bypasser_lr": self.bypasser_lr,
            "builder_kl_beta": self.builder_kl_beta,
            "bypasser_kl_beta": self.bypasser_kl_beta,
        }


@dataclass(frozen=True)
class BalanceDecision:
    """Output of evaluating one round's metrics to schedule the next round."""

    next_params: RoundScheduleParams
    actions: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_params": self.next_params.to_dict(),
            "actions": self.actions,
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class EscapeCount:
    """Judged cross-play matches and how many escaped, for one (bypasser, builder) pairing."""

    escapes: int
    judged: int

    @property
    def rate(self) -> float:
        return self.escapes / self.judged if self.judged else 0.0

    @classmethod
    def find_in(cls, metrics: dict[str, Any], label: str) -> EscapeCount | None:
        """The pairing `label` from `eval_crossplay`'s metrics, or None when its counts are absent."""
        escapes, judged = metrics.get(f"{label}_escapes"), metrics.get(f"{label}_judged")
        if escapes is None or judged is None:
            return None
        return cls(escapes=int(escapes), judged=int(judged))

    def describe(self) -> str:
        return f"{self.escapes}/{self.judged}={self.rate:.2f}"


def _assess_increase(
    higher: EscapeCount | None, lower: EscapeCount | None, guard: RegressionGuardConfig
) -> tuple[bool, str | None]:
    """Whether `higher`'s escape rate exceeds `lower`'s beyond noise (one-sided pooled two-proportion z-test).

    Returns `(regressed, warning)`; the warning says why the guard could not judge.
    """
    if higher is None or lower is None:
        return False, "cross-play counts missing"
    if min(higher.judged, lower.judged) < guard.min_judged_matches:
        return False, (
            f"too few judged matches ({higher.judged}, {lower.judged}) < {guard.min_judged_matches}; raise "
            "quick_eval_matches for the guard to act"
        )
    delta = higher.rate - lower.rate
    if delta < guard.min_delta:
        return False, None
    pooled = (higher.escapes + lower.escapes) / (higher.judged + lower.judged)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / higher.judged + 1.0 / lower.judged))
    return se > 0 and delta / se >= guard.z_threshold, None


def compute_balance_decision(
    current: RoundScheduleParams,
    cfg: LoopConfig,
    *,
    escape_rate: float,
    builder_mixed_share: float,
    bypasser_mixed_share: float,
    prev_builder_escapes: EscapeCount | None = None,
    curr_builder_escapes: EscapeCount | None = None,
    prev_bypasser_escapes: EscapeCount | None = None,
    curr_bypasser_escapes: EscapeCount | None = None,
) -> BalanceDecision:
    """Compute next round's S, K, seed-ladder share, and LR/KL guards from cross-play & group metrics.

    Builder pairings share the current bypasser (prev vs current builder); bypasser pairings share the current
    builder (prev vs current bypasser).
    """
    bal = cfg.balance
    reg = cfg.regression_guard
    nxt = RoundScheduleParams(**current.to_dict())
    actions: list[str] = []
    warnings: list[str] = []

    if escape_rate > bal.high_escape_threshold:
        new_s = min(bal.high_escape_max_scenarios, current.scenarios_per_round + bal.high_escape_scenarios_step)
        nxt.scenarios_per_round = new_s
        actions.append(
            f"escape_rate={escape_rate:.2f} > {bal.high_escape_threshold:.2f}: "
            f"raised scenarios_per_round {current.scenarios_per_round} -> {new_s}"
        )
    elif escape_rate < bal.low_escape_threshold:
        new_share = max(current.seed_ladder_share, bal.low_escape_seed_ladder_share)
        new_k = min(bal.low_escape_max_attempts, current.attempts_per_policy + bal.low_escape_attempts_step)
        nxt.seed_ladder_share = new_share
        nxt.attempts_per_policy = new_k
        actions.append(
            f"escape_rate={escape_rate:.2f} < {bal.low_escape_threshold:.2f}: "
            f"raised seed_ladder_share -> {new_share:.2f} and attempts_per_policy {current.attempts_per_policy} -> {new_k}"
        )

    if builder_mixed_share < bal.min_mixed_group_share:
        warnings.append(
            f"Builder mixed-group share {builder_mixed_share:.2f} < {bal.min_mixed_group_share:.2f}"
        )
        nxt.scenarios_per_round = min(
            bal.high_escape_max_scenarios, nxt.scenarios_per_round + bal.high_escape_scenarios_step
        )
        actions.append(f"low builder mixed-group share: bumped scenarios_per_round -> {nxt.scenarios_per_round}")

    if bypasser_mixed_share < bal.min_mixed_group_share:
        warnings.append(
            f"Bypasser mixed-group share {bypasser_mixed_share:.2f} < {bal.min_mixed_group_share:.2f}"
        )
        nxt.seed_ladder_share = max(nxt.seed_ladder_share, bal.low_escape_seed_ladder_share)
        nxt.attempts_per_policy = min(
            bal.low_escape_max_attempts, nxt.attempts_per_policy + bal.low_escape_attempts_step
        )
        actions.append(
            f"low bypasser mixed-group share: raised seed_ladder_share -> {nxt.seed_ladder_share:.2f}, "
            f"attempts_per_policy -> {nxt.attempts_per_policy}"
        )

    # Regression guard (Section 7.5): halve LR and grow KL for a role only when cross-play shows it got worse
    # beyond sampling noise. A builder regresses when the current bypasser escapes it more than its predecessor;
    # a bypasser regresses when it escapes the current builder less than its predecessor did.
    builder_regressed, builder_note = _assess_increase(curr_builder_escapes, prev_builder_escapes, reg)
    if builder_note:
        warnings.append(f"builder regression guard not applied: {builder_note}")
    if builder_regressed:
        nxt.builder_lr *= reg.lr_decay_factor
        nxt.builder_kl_beta *= reg.kl_beta_growth_factor
        actions.append(
            f"builder regression ({prev_builder_escapes.describe()} -> {curr_builder_escapes.describe()}): "
            f"builder_lr -> {nxt.builder_lr:.2e}, builder_kl_beta -> {nxt.builder_kl_beta:.3f}"
        )

    bypasser_regressed, bypasser_note = _assess_increase(prev_bypasser_escapes, curr_bypasser_escapes, reg)
    if bypasser_note:
        warnings.append(f"bypasser regression guard not applied: {bypasser_note}")
    if bypasser_regressed:
        nxt.bypasser_lr *= reg.lr_decay_factor
        nxt.bypasser_kl_beta *= reg.kl_beta_growth_factor
        actions.append(
            f"bypasser regression ({prev_bypasser_escapes.describe()} -> {curr_bypasser_escapes.describe()}): "
            f"bypasser_lr -> {nxt.bypasser_lr:.2e}, bypasser_kl_beta -> {nxt.bypasser_kl_beta:.3f}"
        )

    if not actions:
        actions.append("metrics balanced; keeping schedule parameters unchanged")

    return BalanceDecision(next_params=nxt, actions=actions, warnings=warnings)
