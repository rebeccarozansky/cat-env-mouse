"""Resumable JSON run ledger tracking round stages, measured durations, and provider spend."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from rules_lawyer.config import project_root


class StageRecord(BaseModel):
    """Status and resource metrics for one stage within a round."""

    stage: str
    status: str = "pending"  # pending | running | done | failed
    started_at: str | None = None
    finished_at: str | None = None
    duration_s: float = 0.0
    provider: str = "modal"
    estimated_usd: float = 0.0
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class RoundRecord(BaseModel):
    """Status, stages, and balance-controller decisions for one round."""

    round_num: int
    status: str = "pending"
    stages: dict[str, StageRecord] = Field(default_factory=dict)
    decisions: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)


class LedgerState(BaseModel):
    """Top-level persistent state written to `artifacts/ledger.json`."""

    run_id: str = "default"
    model_profile: str = "inkling2-mini"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    rounds: dict[str, RoundRecord] = Field(default_factory=dict)
    spend_usd: dict[str, float] = Field(default_factory=dict)


class RunLedger:
    """File-backed idempotent ledger enabling safe stage retries and budget tracking."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        run_id: str = "default",
        model_profile: str = "inkling2-mini",
        on_save: Callable[[], None] | None = None,
    ) -> None:
        self.path = path or (project_root() / "artifacts" / "ledger.json")
        self._on_save = on_save
        if self.path.exists():
            self.state = LedgerState.model_validate_json(self.path.read_text(encoding="utf-8"))
        else:
            self.state = LedgerState(run_id=run_id, model_profile=model_profile)

    def save(self) -> None:
        self.state.updated_at = datetime.now(UTC).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.path)
        if self._on_save is not None:
            self._on_save()

    def get_round(self, round_num: int) -> RoundRecord:
        key = str(round_num)
        if key not in self.state.rounds:
            self.state.rounds[key] = RoundRecord(round_num=round_num)
        return self.state.rounds[key]

    def is_stage_done(self, round_num: int, stage: str) -> bool:
        rnd = self.state.rounds.get(str(round_num))
        if rnd is None:
            return False
        rec = rnd.stages.get(stage)
        return rec is not None and rec.status == "done"

    def stage_outputs(self, round_num: int, stage: str) -> dict[str, Any]:
        rnd = self.state.rounds.get(str(round_num))
        if rnd is None or stage not in rnd.stages:
            return {}
        return dict(rnd.stages[stage].outputs)

    def start_stage(self, round_num: int, stage: str, *, provider: str = "modal") -> StageRecord:
        rnd = self.get_round(round_num)
        rnd.status = "running"
        rec = StageRecord(
            stage=stage,
            status="running",
            started_at=datetime.now(UTC).isoformat(),
            provider=provider,
        )
        rnd.stages[stage] = rec
        self.save()
        return rec

    def finish_stage(
        self,
        round_num: int,
        stage: str,
        *,
        duration_s: float,
        estimated_usd: float = 0.0,
        outputs: dict[str, Any] | None = None,
    ) -> StageRecord:
        rnd = self.get_round(round_num)
        rec = rnd.stages.get(stage) or StageRecord(stage=stage)
        rec.status = "done"
        rec.finished_at = datetime.now(UTC).isoformat()
        rec.duration_s = round(duration_s, 3)
        rec.estimated_usd = round(estimated_usd, 4)
        if outputs:
            rec.outputs = outputs
        rnd.stages[stage] = rec
        self.record_spend(rec.provider, estimated_usd)
        self.save()
        return rec

    def fail_stage(self, round_num: int, stage: str, error: str) -> StageRecord:
        rnd = self.get_round(round_num)
        rnd.status = "failed"
        rec = rnd.stages.get(stage) or StageRecord(stage=stage)
        rec.status = "failed"
        rec.finished_at = datetime.now(UTC).isoformat()
        rec.error = error
        rnd.stages[stage] = rec
        self.save()
        return rec

    def finish_round(
        self,
        round_num: int,
        *,
        decisions: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> None:
        rnd = self.get_round(round_num)
        rnd.status = "finished"
        if decisions:
            rnd.decisions = decisions
        if metrics:
            rnd.metrics = metrics
        self.save()

    def record_spend(self, provider: str, usd: float) -> None:
        if usd <= 0:
            return
        self.state.spend_usd[provider] = round(self.state.spend_usd.get(provider, 0.0) + usd, 4)

    def spent_by_provider(self, provider: str) -> float:
        return float(self.state.spend_usd.get(provider, 0.0))

    def measured_stage_hours(self, stage: str) -> float | None:
        """Return mean measured hours for `stage` across completed rounds, or None if unmeasured."""
        durations = [
            rec.duration_s
            for rnd in self.state.rounds.values()
            for name, rec in rnd.stages.items()
            if name == stage and rec.status == "done" and rec.duration_s > 0
        ]
        if not durations:
            return None
        return (sum(durations) / len(durations)) / 3600.0

    def summary_dict(self) -> dict[str, Any]:
        return json.loads(self.state.model_dump_json())
