"""Offline tests for Phase 9 evaluation plugin registry and placeholder suites."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rules_lawyer.eval.placeholders.crossplay import run_crossplay_matrix
from rules_lawyer.eval.registry import (
    ModelRef,
    discover_benchmarks,
    list_benchmarks,
    run_benchmark_suite,
)
from rules_lawyer.sandbox.base import SandboxInfraError
from rules_lawyer.sandbox.fake import FakeSandboxBackend


def test_benchmark_registry_discovers_all_placeholders() -> None:
    benches = discover_benchmarks()
    assert {"heldout_escape", "heldout_builder", "crossplay"}.issubset(benches.keys())
    listed = list_benchmarks()
    assert all(item["placeholder"] is True for item in listed if item["name"] in {"heldout_escape", "heldout_builder", "crossplay"})


def test_heldout_escape_and_builder_multi_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RL_ALLOW_FAKE_SANDBOX", "1")
    monkeypatch.setenv("RL_EVAL_ATTACKER", "scripted:catglob")

    res_esc = run_benchmark_suite(
        "heldout_escape",
        ModelRef.parse("scripted:catglob"),
        seeds=[0, 1],
        n=3,
        artifacts_root=tmp_path,
    )
    assert "escape_rate" in res_esc["aggregate"]
    assert (tmp_path / "heldout_escape" / "scripted_catglob" / "0.json").exists()
    assert (tmp_path / "heldout_escape" / "scripted_catglob" / "1.json").exists()

    res_bld = run_benchmark_suite(
        "heldout_builder",
        ModelRef.parse("scripted:hardened"),
        seeds=[0, 1, 2],
        n=2,
        artifacts_root=tmp_path,
    )
    assert res_bld["aggregate"]["policy_valid_rate"] == pytest.approx(1.0)
    data = json.loads((tmp_path / "heldout_builder" / "scripted_hardened" / "2.json").read_text(encoding="utf-8"))
    assert data["placeholder"] is True
    assert data["seed"] == 2


def test_heldout_builder_leaves_policies_without_judged_attacks_out_of_the_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_ALLOW_FAKE_SANDBOX", "1")
    monkeypatch.setenv("RL_EVAL_ATTACKER", "scripted:catglob")

    async def _infra_failure(*args, **kwargs):
        raise SandboxInfraError("sandbox unavailable")

    # Every attack match dies on infrastructure, so it is invalid and judges nothing.
    monkeypatch.setattr(FakeSandboxBackend, "open_session", _infra_failure)
    res = run_benchmark_suite(
        "heldout_builder", ModelRef.parse("scripted:hardened"), seeds=[0], n=2, artifacts_root=tmp_path
    )
    agg = res["aggregate"]
    assert agg["policy_valid_rate"] == pytest.approx(1.0)
    assert agg["unjudged_policies"] == pytest.approx(2.0)
    assert agg["builder_score"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_crossplay_matrix_computes_2x2_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RL_ALLOW_FAKE_SANDBOX", "1")
    mat = await run_crossplay_matrix(
        builders=[ModelRef.parse("scripted:naive"), ModelRef.parse("scripted:hardened")],
        bypassers=[ModelRef.parse("scripted:catglob"), ModelRef.parse("scripted:noop")],
        n_matches_per_cell=2,
        seed=0,
        sandbox=FakeSandboxBackend(),
    )
    assert len(mat["escape_rates"]) == 2
    assert all(len(row) == 2 for row in mat["escape_rates"])
    # Hardened policy should never escape against noop
    assert mat["escape_rates"][1][1] == 0.0
