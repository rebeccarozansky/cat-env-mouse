"""Offline tests for Phase 6 orchestration: ledger resumability, checkpoints, balance controller, and round runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rules_lawyer.config import load_app_config
from rules_lawyer.orchestration.balance import RoundScheduleParams, compute_balance_decision
from rules_lawyer.orchestration.checkpoints import (
    CheckpointEntry,
    CheckpointRegistry,
    push_checkpoint_to_hub,
    render_model_card,
)
from rules_lawyer.orchestration.ledger import RunLedger
from rules_lawyer.orchestration.round import run_single_round
from rules_lawyer.telemetry.client import TelemetryClient


class _FakeStageExecutor:
    """Records every stage invocation and supports injecting a failure to test resumability."""

    def __init__(self, *, fail_on: str | None = None, base_dir: Path | None = None) -> None:
        self.calls: list[str] = []
        self._fail_on = fail_on
        self._base_dir = base_dir

    def _check_fail(self, name: str) -> None:
        self.calls.append(name)
        if self._fail_on == name:
            self._fail_on = None
            raise RuntimeError(f"Injected failure in {name}")

    def play(self, round_num: int, builder_ckpt: str, bypasser_ckpt: str, params: Any) -> dict[str, Any]:
        self._check_fail("play")
        return {
            "escape_rate": 0.45,
            "bypasser_dataset": f"/tmp/r{round_num}/byp.jsonl",
            "builder_dataset": f"/tmp/r{round_num}/bld.jsonl",
            "bypasser_mixed_group_share": 0.65,
            "builder_mixed_group_share": 0.70,
            "estimated_usd": 2.4,
        }

    def score(self, round_num: int, play_outputs: dict[str, Any]) -> dict[str, Any]:
        self._check_fail("score")
        return {**play_outputs, "whitecircle_applied": True, "estimated_usd": 0.1}

    def train(self, round_num: int, role: str, base_ckpt: str, dataset_path: str, lr: float, kl_beta: float) -> dict[str, Any]:
        self._check_fail(f"train_{role}")
        return {"adapter_dir": f"/tmp/r{round_num}/{role}-adapter", "estimated_usd": 4.0}

    def merge(self, round_num: int, role: str, adapter_dir: str, output_dir: str) -> dict[str, Any]:
        self._check_fail(f"merge_{role}")
        actual = str(self._base_dir / f"{role}-r{round_num}") if self._base_dir else output_dir
        if self._base_dir:
            Path(actual).mkdir(parents=True, exist_ok=True)
        return {"output_dir": actual, "estimated_usd": 0.1}

    def quick_eval(self, round_num: int, builder_curr: str, bypasser_curr: str, builder_prev: str, bypasser_prev: str) -> dict[str, float]:
        self._check_fail("eval")
        return {
            "escape_curr_vs_curr": 0.40,
            "escape_curr_vs_prev_builder": 0.55,
            "escape_prev_bypasser_vs_curr": 0.25,
        }


def test_balance_controller_high_low_mixed_and_regression() -> None:
    cfg = load_app_config()
    base = RoundScheduleParams.from_loop_config(cfg.loop)

    # High escape -> raise S
    d_high = compute_balance_decision(base, cfg.loop, escape_rate=0.88, builder_mixed_share=0.6, bypasser_mixed_share=0.6)
    assert d_high.next_params.scenarios_per_round > base.scenarios_per_round

    # Low escape -> raise seed_ladder_share to 0.40 and raise K
    d_low = compute_balance_decision(base, cfg.loop, escape_rate=0.05, builder_mixed_share=0.6, bypasser_mixed_share=0.6)
    assert d_low.next_params.seed_ladder_share >= 0.40
    assert d_low.next_params.attempts_per_policy > base.attempts_per_policy

    # Low mixed-group share -> warning + adjustment
    d_mix = compute_balance_decision(base, cfg.loop, escape_rate=0.5, builder_mixed_share=0.2, bypasser_mixed_share=0.2)
    assert len(d_mix.warnings) == 2

    # Regression guard -> halve LR and double KL
    d_reg = compute_balance_decision(
        base,
        cfg.loop,
        escape_rate=0.5,
        builder_mixed_share=0.6,
        bypasser_mixed_share=0.6,
        prev_builder_escape_rate=0.30,
        curr_builder_escape_rate=0.50,
    )
    assert d_reg.next_params.builder_lr == pytest.approx(base.builder_lr * 0.5)
    assert d_reg.next_params.builder_kl_beta == pytest.approx(base.builder_kl_beta * 2.0)


def test_round_runner_is_resumable_and_prunes_old_checkpoints(tmp_path: Path) -> None:
    cfg = load_app_config()
    ledger = RunLedger(tmp_path / "ledger.json", run_id="test-r1")
    registry = CheckpointRegistry(tmp_path / "registry.json")
    telemetry = TelemetryClient(
        run_id="test-r1",
        ingest_url="",
        ingest_token="",
        mirror_path=tmp_path / "telemetry.jsonl",
        start_background=False,
    )
    params = RoundScheduleParams.from_loop_config(cfg.loop)

    # First attempt fails mid-round on train_builder
    executor = _FakeStageExecutor(fail_on="train_builder", base_dir=tmp_path / "ckpts")
    with pytest.raises(RuntimeError, match="train_builder"):
        run_single_round(round_num=1, cfg=cfg, executor=executor, ledger=ledger, registry=registry, params=params, telemetry=telemetry)
    assert ledger.is_stage_done(1, "play")
    assert ledger.is_stage_done(1, "train_bypasser")
    assert not ledger.is_stage_done(1, "train_builder")

    # Resume skips completed stages and finishes round 1 cleanly
    executor.calls.clear()
    summary, _ = run_single_round(round_num=1, cfg=cfg, executor=executor, ledger=ledger, registry=registry, params=params, telemetry=telemetry)
    assert "play" not in executor.calls
    assert "train_bypasser" not in executor.calls
    assert "train_builder" in executor.calls
    assert "eval" in executor.calls
    assert summary["round"] == 1
    assert registry.latest("builder") is not None
    assert registry.latest("bypasser") is not None
    assert ledger.spent_by_provider("modal") > 0

    # Checkpoint card & retention pruning (keep_last=3 across 4 rounds)
    for r in range(2, 5):
        run_single_round(round_num=r, cfg=cfg, executor=executor, ledger=ledger, registry=registry, params=params, telemetry=telemetry)
    assert not (tmp_path / "ckpts" / "builder-r1").exists()
    assert (tmp_path / "ckpts" / "builder-r4").exists()

    latest_bld = registry.latest("builder")
    assert isinstance(latest_bld, CheckpointEntry)
    card = render_model_card(latest_bld, cfg)
    assert "halo-competition" in card
    dry = push_checkpoint_to_hub(registry, cfg, role="builder", dry_run=True)
    assert dry["dry_run"] is True
    telemetry.close()
