"""Phase 0 offline tests: config loading, cost guard, doctor/setup dry-run, and CLI skeleton."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from rules_lawyer.cli import app
from rules_lawyer.config import (
    CostEstimate,
    CostGuardError,
    enforce_cost_guard,
    load_app_config,
)
from rules_lawyer.doctor import plan_modal_setup, run_doctor
from rules_lawyer.spike import SpikeCheck, append_spike_results, estimate_for_spike

runner = CliRunner()


def test_load_app_config_validates_all_yaml_files() -> None:
    cfg = load_app_config()
    assert cfg.game.bypasser_mode == "interactive"
    assert cfg.models.default_profile == "inkling2-mini"
    assert cfg.models.get_profile("inkling2-mini").track == "ft-inkling"
    assert cfg.models.get_profile("gpt-oss-20b").track == "ft-gpt-oss"
    assert cfg.infra.budgets_usd.modal == 400.0
    assert cfg.loop.rounds == 4
    assert cfg.release.publish_public is True


def test_cost_guard_blocks_without_yes_and_on_overspend() -> None:
    cfg = load_app_config()
    est = CostEstimate(provider="modal", description="test job", estimated_usd=10.0)
    with pytest.raises(CostGuardError, match="--yes"):
        enforce_cost_guard(est, yes=False, budgets=cfg.infra.budgets_usd)

    warns = enforce_cost_guard(est, yes=True, spent_so_far_usd=310.0, budgets=cfg.infra.budgets_usd)
    assert len(warns) == 1 and "WARNING" in warns[0]

    with pytest.raises(CostGuardError, match="exceeds cap"):
        enforce_cost_guard(est, yes=True, spent_so_far_usd=395.0, budgets=cfg.infra.budgets_usd)

    warns_override = enforce_cost_guard(
        est, yes=True, allow_overspend=True, spent_so_far_usd=395.0, budgets=cfg.infra.budgets_usd
    )
    assert len(warns_override) == 1


def test_doctor_offline_and_setup_plan() -> None:
    cfg = load_app_config()
    results = run_doctor(cfg, offline=True)
    assert any(r.name == "tool:uv" for r in results)
    assert any(r.name == "env:rl-hf" for r in results)

    commands = plan_modal_setup(cfg)
    vol_cmds = [c for c in commands if c[:3] == ["modal", "volume", "create"]]
    assert len(vol_cmds) == 3
    assert all("--version" in c and "2" in c for c in vol_cmds)


def test_spike_dry_run_and_append_results(tmp_path: Path) -> None:
    cfg = load_app_config()
    for name in ("sandbox", "hosted", "download", "serve-base", "train-merge-serve"):
        est = estimate_for_spike(cfg, name)
        assert est.estimated_usd > 0

    out = append_spike_results(
        "sandbox",
        [SpikeCheck("network_blocked", True, "rc=1", "blocked")],
        results_path=tmp_path / "SPIKE_RESULTS.md",
    )
    text = out.read_text(encoding="utf-8")
    assert "## Spike: `sandbox`" in text
    assert "| network_blocked | PASS | rc=1 | blocked |" in text


def test_cli_help_and_spike_cost_guard() -> None:
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "Rules Lawyer" in res.output

    res_no_yes = runner.invoke(app, ["spike", "download"])
    assert res_no_yes.exit_code == 2
    assert "--yes" in res_no_yes.output

    res_dry = runner.invoke(app, ["spike", "download", "--dry-run", "--json"])
    assert res_dry.exit_code == 0
    assert '"ok": true' in res_dry.output

    res_cost = runner.invoke(app, ["cost", "estimate", "--rounds", "4", "--json"])
    assert res_cost.exit_code == 0
    assert '"rounds": 4' in res_cost.output
