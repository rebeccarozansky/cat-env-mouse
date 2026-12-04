"""Multi-round iterated offline GRPO training loop with budget guard and balance controller."""

from __future__ import annotations

from typing import Any

from rules_lawyer.config import AppConfig
from rules_lawyer.orchestration.balance import RoundScheduleParams
from rules_lawyer.orchestration.checkpoints import CheckpointRegistry
from rules_lawyer.orchestration.ledger import RunLedger
from rules_lawyer.orchestration.round import StageExecutor, run_single_round
from rules_lawyer.telemetry.client import TelemetryClient


def run_training_loop(
    *,
    cfg: AppConfig,
    rounds: int,
    executor: StageExecutor,
    ledger: RunLedger,
    registry: CheckpointRegistry,
    model_profile: str | None = None,
    allow_overspend: bool = False,
    telemetry: TelemetryClient | None = None,
    base_commit: str = "",
) -> dict[str, Any]:
    """Run up to `rounds` adversarial rounds, resuming from `ledger` and stopping on budget caps."""
    params = RoundScheduleParams.from_loop_config(cfg.loop)
    completed_rounds: list[dict[str, Any]] = []
    stopped_reason: str | None = None

    # Restore latest balance-controller schedule if resuming past completed rounds
    for r in range(1, rounds + 1):
        prev_rnd = ledger.state.rounds.get(str(r))
        if prev_rnd and prev_rnd.status == "finished" and "next_params" in prev_rnd.decisions:
            params = RoundScheduleParams(**prev_rnd.decisions["next_params"])

    for r in range(1, rounds + 1):
        existing = ledger.state.rounds.get(str(r))
        if existing and existing.status == "finished":
            completed_rounds.append({"round": r, "status": "already_finished"})
            continue

        # Budget guard check before starting a new round
        provider = cfg.infra.train_provider
        spent_modal = ledger.spent_by_provider("modal")
        cap_modal = cfg.infra.budgets_usd.modal
        if not allow_overspend and spent_modal >= cap_modal:
            stopped_reason = f"Modal budget cap reached (${spent_modal:.2f} >= ${cap_modal:.2f})"
            if telemetry:
                telemetry.emit("log", {"level": "warning", "message": stopped_reason, "round": r})
            break

        if provider != "modal":
            spent_p = ledger.spent_by_provider(provider)
            cap_p = cfg.infra.budgets_usd.cap_for(provider)
            if not allow_overspend and spent_p >= cap_p:
                stopped_reason = f"{provider} budget cap reached (${spent_p:.2f} >= ${cap_p:.2f})"
                if telemetry:
                    telemetry.emit("log", {"level": "warning", "message": stopped_reason, "round": r})
                break

        summary, decision = run_single_round(
            round_num=r,
            cfg=cfg,
            executor=executor,
            ledger=ledger,
            registry=registry,
            params=params,
            model_profile=model_profile,
            telemetry=telemetry,
            base_commit=base_commit,
        )
        completed_rounds.append(summary)
        params = decision.next_params

    return {
        "requested_rounds": rounds,
        "completed_rounds": len(completed_rounds),
        "stopped_reason": stopped_reason,
        "final_schedule": params.to_dict(),
        "spend_usd": dict(ledger.state.spend_usd),
    }
