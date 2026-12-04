"""Offline unit tests for the local RL results dashboard data loader and FastAPI endpoints."""

from __future__ import annotations

from rules_lawyer.dashboard.data import load_dashboard_payload, load_policybench_episodes


def test_dashboard_payload_loads_recorded_runs_and_deltas() -> None:
    payload = load_dashboard_payload()
    assert payload["base_model"] == "thinkingmachines/Inkling-2-Mini"
    run_ids = {r["id"] for r in payload["runs"]}
    assert {"base_openrouter", "base_vllm", "rl_r1-micro"}.issubset(run_ids)
    assert payload["deltas_vllm"]["heldout_escape_rate"] == 0.1667
    assert "handwritten" in payload["policybench_builtins"]
    assert len(payload["iterations"]) >= 2


def test_dashboard_loads_policybench_episodes_with_filters() -> None:
    all_eps = load_policybench_episodes()
    assert len(all_eps) == 172
    diag_fail = load_policybench_episodes(family="diagnostics", only_failed=True)
    assert len(diag_fail) > 0
    assert all(e["family"] == "diagnostics" and e["overall"] is False for e in diag_fail)
