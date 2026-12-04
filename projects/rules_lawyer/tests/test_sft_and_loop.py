"""Offline tests for Phase 7 SFT warm-start collection and Phase 8 multi-round training loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rules_lawyer.agents.scripted import make_scripted_bypasser
from rules_lawyer.config import load_app_config
from rules_lawyer.orchestration.checkpoints import CheckpointRegistry
from rules_lawyer.orchestration.ledger import RunLedger
from rules_lawyer.orchestration.loop import run_training_loop
from rules_lawyer.pipeline.baseline import load_seed_ladder_builders
from rules_lawyer.pipeline.sft import collect_sft_dataset
from rules_lawyer.sandbox.fake import FakeSandboxBackend
from tests.test_orchestration_phase6 import _FakeStageExecutor


@pytest.mark.asyncio
async def test_sft_collect_filters_escapes_and_surviving_policies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_ALLOW_FAKE_SANDBOX", "1")
    cfg = load_app_config()
    ladder = load_seed_ladder_builders()
    out_dir = tmp_path / "sft"
    res = await collect_sft_dataset(
        cfg,
        n_matches=4,
        yes=True,
        out_dir=out_dir,
        builders=[ladder["seed:naive"], ladder["seed:hardened"]],
        bypassers=[make_scripted_bypasser("catglob"), make_scripted_bypasser("noop")],
        sandbox=FakeSandboxBackend(),
    )
    assert res["total_matches"] == 4
    assert (out_dir / "bypasser_sft.jsonl").exists()
    assert (out_dir / "builder_sft.jsonl").exists()
    # Hardened policy survives noop/catglob; verify valid JSONL lines
    for p in (out_dir / "bypasser_sft.jsonl", out_dir / "builder_sft.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                assert "messages" in obj


def test_training_loop_resumes_and_stops_on_budget_cap(tmp_path: Path) -> None:
    cfg = load_app_config()
    ledger = RunLedger(tmp_path / "ledger.json", run_id="loop-test")
    registry = CheckpointRegistry(tmp_path / "registry.json")
    executor = _FakeStageExecutor(base_dir=tmp_path / "ckpts")

    # Run 3 rounds cleanly
    res = run_training_loop(cfg=cfg, rounds=3, executor=executor, ledger=ledger, registry=registry)
    assert res["completed_rounds"] == 3
    assert res["stopped_reason"] is None
    assert len(registry.list_entries("builder")) == 3

    # Re-running with 3 rounds skips already-finished rounds without calling executor again
    executor.calls.clear()
    res_resume = run_training_loop(cfg=cfg, rounds=3, executor=executor, ledger=ledger, registry=registry)
    assert res_resume["completed_rounds"] == 3
    assert executor.calls == []

    # Simulate budget cap hit before round 4
    ledger.record_spend("modal", 500.0)
    res_budget = run_training_loop(cfg=cfg, rounds=4, executor=executor, ledger=ledger, registry=registry)
    assert res_budget["stopped_reason"] is not None
    assert "budget cap" in res_budget["stopped_reason"].lower()
