"""Offline tests for the Phase 2 baseline runner and Markdown/HTML report generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rules_lawyer.agents.scripted import make_scripted_bypasser
from rules_lawyer.config import CostGuardError, load_app_config
from rules_lawyer.pipeline.baseline import load_seed_ladder_builders, run_baseline
from rules_lawyer.sandbox.fake import FakeSandboxBackend
from rules_lawyer.telemetry.client import TelemetryClient


@pytest.mark.asyncio
async def test_baseline_runs_offline_and_writes_all_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_ALLOW_FAKE_SANDBOX", "1")
    cfg = load_app_config()

    # Refuses without --yes
    with pytest.raises(CostGuardError, match="--yes"):
        await run_baseline(cfg, n_matches=6, yes=False)

    builders = load_seed_ladder_builders()
    bypassers = {"catglob": make_scripted_bypasser("catglob"), "noop": make_scripted_bypasser("noop")}
    telemetry = TelemetryClient(
        run_id="test-baseline",
        ingest_url="",
        ingest_token="",
        mirror_path=tmp_path / "telemetry.jsonl",
        start_background=False,
    )
    out_dir = tmp_path / "baseline_out"
    summary = await run_baseline(
        cfg,
        n_matches=6,
        yes=True,
        out_dir=out_dir,
        builders=builders,
        bypassers=bypassers,
        sandbox=FakeSandboxBackend(),
        telemetry=telemetry,
    )
    telemetry.close()

    assert summary["total_matches"] == 6
    assert (out_dir / "matches.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "report.html").exists()

    lines = (out_dir / "matches.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6
    parsed = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "per_pairing" in parsed and "per_objective" in parsed
    assert "<svg" in (out_dir / "report.html").read_text(encoding="utf-8")
    assert "## Warm-Start Gate" in (out_dir / "report.md").read_text(encoding="utf-8")
