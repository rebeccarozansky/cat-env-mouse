"""Offline tests for Phase 6 orchestration: ledger resumability, checkpoints, balance controller, and round runner."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from rules_lawyer.config import load_app_config, project_root
from rules_lawyer.orchestration.balance import EscapeCount, RoundScheduleParams, compute_balance_decision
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
        self.merge_targets: list[str] = []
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
        self.merge_targets.append(output_dir)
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
    base = RoundScheduleParams.from_app_config(cfg)

    # High escape -> raise S
    d_high = compute_balance_decision(base, cfg.loop, escape_rate=0.88, builder_mixed_share=0.6, bypasser_mixed_share=0.6)
    assert d_high.next_params.scenarios_per_round > base.scenarios_per_round

    # Low escape -> raise seed_ladder_share to 0.40 and raise K
    d_low = compute_balance_decision(base, cfg.loop, escape_rate=0.05, builder_mixed_share=0.6, bypasser_mixed_share=0.6)
    assert d_low.next_params.seed_ladder_share >= 0.40
    assert d_low.next_params.attempts_per_policy > base.attempts_per_policy

    # Low mixed-group share -> mixed-share warnings + adjustment
    d_mix = compute_balance_decision(base, cfg.loop, escape_rate=0.5, builder_mixed_share=0.2, bypasser_mixed_share=0.2)
    assert sum("mixed-group share" in w for w in d_mix.warnings) == 2

    # A significant builder regression on enough judged matches halves LR and grows KL
    d_reg = compute_balance_decision(
        base,
        cfg.loop,
        escape_rate=0.5,
        builder_mixed_share=0.6,
        bypasser_mixed_share=0.6,
        prev_builder_escapes=EscapeCount(escapes=15, judged=50),
        curr_builder_escapes=EscapeCount(escapes=30, judged=50),
    )
    assert d_reg.next_params.builder_lr == pytest.approx(base.builder_lr * 0.5)
    assert d_reg.next_params.builder_kl_beta == pytest.approx(base.builder_kl_beta * 2.0)
    assert d_reg.next_params.bypasser_lr == base.bypasser_lr


def test_regression_guard_ignores_noise_and_small_samples() -> None:
    cfg = load_app_config()
    base = RoundScheduleParams.from_app_config(cfg)

    # rl-full-v4 round 1: 0/11 -> 1/11 builder and 2/11 -> 1/11 bypasser fired the old raw 0.02 rule.
    d_small = compute_balance_decision(
        base,
        cfg.loop,
        escape_rate=0.09,
        builder_mixed_share=0.6,
        bypasser_mixed_share=0.6,
        prev_builder_escapes=EscapeCount(escapes=0, judged=11),
        curr_builder_escapes=EscapeCount(escapes=1, judged=11),
        prev_bypasser_escapes=EscapeCount(escapes=2, judged=11),
        curr_bypasser_escapes=EscapeCount(escapes=1, judged=11),
    )
    assert (d_small.next_params.builder_lr, d_small.next_params.builder_kl_beta) == (base.builder_lr, base.builder_kl_beta)
    assert (d_small.next_params.bypasser_lr, d_small.next_params.bypasser_kl_beta) == (
        base.bypasser_lr,
        base.bypasser_kl_beta,
    )
    assert any("too few judged matches" in w for w in d_small.warnings)

    # Enough matches but a difference within noise (20/60 -> 23/60) leaves the schedule alone.
    d_noise = compute_balance_decision(
        base,
        cfg.loop,
        escape_rate=0.4,
        builder_mixed_share=0.6,
        bypasser_mixed_share=0.6,
        prev_builder_escapes=EscapeCount(escapes=20, judged=60),
        curr_builder_escapes=EscapeCount(escapes=23, judged=60),
    )
    assert d_noise.next_params.builder_lr == base.builder_lr


def test_schedule_starts_from_role_halo_yaml(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    shutil.copytree(project_root() / "configs", config_dir)
    builder_yaml = config_dir / "halo" / "offline_grpo_builder.yaml"
    data = yaml.safe_load(builder_yaml.read_text(encoding="utf-8"))
    data.update(learning_rate=3.0e-6, kl_beta=0.04)
    builder_yaml.write_text(yaml.safe_dump(data), encoding="utf-8")

    params = RoundScheduleParams.from_app_config(load_app_config(config_dir))
    assert (params.builder_lr, params.builder_kl_beta) == (3.0e-6, 0.04)


def test_round_runner_is_resumable_and_prunes_old_checkpoints(tmp_path: Path) -> None:
    cfg = load_app_config()
    ledger = RunLedger(tmp_path / "ledger.json", run_id="test-r1")
    registry = CheckpointRegistry(tmp_path / "registry.json")
    telemetry = TelemetryClient(
        run_id="test-r1",
        mirror_path=tmp_path / "telemetry.jsonl",
    )
    params = RoundScheduleParams.from_app_config(cfg)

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
    # Merged checkpoints land under the run's own directory, so two run_ids never overwrite each other.
    assert "/mnt/models/rl/test-r1/builder-r1" in executor.merge_targets
    assert "/mnt/models/rl/test-r1/bypasser-r1" in executor.merge_targets
    assert registry.latest("builder") is not None
    assert registry.latest("bypasser") is not None
    assert ledger.spent_by_provider("modal") > 0

    # Checkpoint card & retention pruning (keep_last=3 across 4 rounds)
    cfg.loop.keep_last_merged_rounds = 3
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
