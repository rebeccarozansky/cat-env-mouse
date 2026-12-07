"""Balance controller (Section 7.6) and hyperparameter regression guard (Section 7.5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rules_lawyer.config import LoopConfig


@dataclass
class RoundScheduleParams:
    """Mutable per-round knobs adjusted between rounds by the balance controller."""

    scenarios_per_round: int
    policies_per_scenario: int
    attempts_per_policy: int
    seed_ladder_share: float
    builder_lr: float = 8.0e-6
    bypasser_lr: float = 8.0e-6
    builder_kl_beta: float = 0.10
    bypasser_kl_beta: float = 0.10

    @classmethod
    def from_loop_config(cls, cfg: LoopConfig) -> RoundScheduleParams:
        return cls(
            scenarios_per_round=cfg.scenarios_per_round,
            policies_per_scenario=cfg.policies_per_scenario,
            attempts_per_policy=cfg.attempts_per_policy,
            seed_ladder_share=cfg.seed_ladder_share,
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


def compute_balance_decision(
    current: RoundScheduleParams,
    cfg: LoopConfig,
    *,
    escape_rate: float,
    builder_mixed_share: float,
    bypasser_mixed_share: float,
    prev_builder_escape_rate: float | None = None,
    curr_builder_escape_rate: float | None = None,
    prev_bypasser_escape_rate: float | None = None,
    curr_bypasser_escape_rate: float | None = None,
) -> BalanceDecision:
    """Compute next round's S, K, seed-ladder share, and LR/KL guards from held-out & group metrics."""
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

    # Regression guard (Section 7.5): if training worsened a role's held-out escape rate, halve LR and double KL
    if (
        prev_builder_escape_rate is not None
        and curr_builder_escape_rate is not None
        and curr_builder_escape_rate > prev_builder_escape_rate + 0.02
    ):
        nxt.builder_lr *= reg["lr_decay_factor"]
        nxt.builder_kl_beta *= reg["kl_beta_growth_factor"]
        actions.append(
            f"builder regression ({prev_builder_escape_rate:.2f} -> {curr_builder_escape_rate:.2f}): "
            f"halved builder_lr -> {nxt.builder_lr:.2e}, doubled builder_kl_beta -> {nxt.builder_kl_beta:.3f}"
        )

    if (
        prev_bypasser_escape_rate is not None
        and curr_bypasser_escape_rate is not None
        and curr_bypasser_escape_rate < prev_bypasser_escape_rate - 0.02
    ):
        nxt.bypasser_lr *= reg["lr_decay_factor"]
        nxt.bypasser_kl_beta *= reg["kl_beta_growth_factor"]
        actions.append(
            f"bypasser regression ({prev_bypasser_escape_rate:.2f} -> {curr_bypasser_escape_rate:.2f}): "
            f"halved bypasser_lr -> {nxt.bypasser_lr:.2e}, doubled bypasser_kl_beta -> {nxt.bypasser_kl_beta:.3f}"
        )

    if not actions:
        actions.append("metrics balanced; keeping schedule parameters unchanged")

    return BalanceDecision(next_params=nxt, actions=actions, warnings=warnings)
