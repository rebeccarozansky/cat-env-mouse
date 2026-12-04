"""Offline unit tests for local JSONL TelemetryClient and Halo rank-0 callback."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rules_lawyer.telemetry.client import TelemetryClient
from rules_lawyer.telemetry.halo_callback import RulesLawyerTelemetryCallback


def test_telemetry_client_writes_structured_jsonl(tmp_path: Path) -> None:
    mirror = tmp_path / "events.jsonl"
    client = TelemetryClient(run_id="test-run", mirror_path=mirror)
    client.emit_round(1, "started", {"scenarios_per_round": 40})
    client.emit_stage(1, "play", "finished", progress=1.0, detail="done")
    client.emit_metric("play/escape_rate", 0.5, round_num=1, role="bypasser")
    client.emit_checkpoint("builder", 1, "/mnt/models/rl/builder-r1")
    client.emit_eval("heldout_builder", "builder-r1", {"builder_score": 0.88})
    client.emit_match({"match_id": "m1"}, round_num=1, source="training")
    client.emit_match_event("m1", 1, "turn_exec", {"allowed": True})
    client.close()

    assert client.event_count == 7
    events = [json.loads(line) for line in mirror.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 7
    assert {e["type"] for e in events} == {"round", "stage", "metric", "checkpoint", "eval", "match", "match_event"}


def test_halo_callback_rank_zero_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mirror = tmp_path / "cb.jsonl"
    client = TelemetryClient(run_id="cb-run", mirror_path=mirror)
    cb = RulesLawyerTelemetryCallback(client, round_num=2, role="bypasser", stage="train_bypasser")

    monkeypatch.setenv("RANK", "1")
    cb.on_log(None, SimpleNamespace(global_step=5), None, logs={"loss": 0.42})
    assert not mirror.exists() or mirror.read_text(encoding="utf-8") == ""

    monkeypatch.setenv("RANK", "0")
    cb.on_log(None, SimpleNamespace(global_step=5), None, logs={"loss": 0.42, "non_num": "ignore", "flag": True})
    client.close()
    lines = [json.loads(x) for x in mirror.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["payload"]["key"] == "loss"
    assert lines[0]["payload"]["step"] == 5
