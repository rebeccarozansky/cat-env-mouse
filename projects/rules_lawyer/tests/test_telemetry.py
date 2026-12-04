"""Offline unit tests for TelemetryClient, Halo callback, queue bounds, backfill, and synthetic round."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rules_lawyer.telemetry.client import TelemetryClient, backfill_jsonl, send_synthetic_round
from rules_lawyer.telemetry.halo_callback import RulesLawyerTelemetryCallback


def test_telemetry_client_batches_mirrors_and_retries(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    attempts = 0

    def fake_post(url: str, token: str, payload: dict[str, Any], timeout_s: float) -> tuple[bool, str]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return False, "HTTP 503"
        calls.append(payload)
        return True, "HTTP 200"

    mirror = tmp_path / "events.jsonl"
    client = TelemetryClient(
        run_id="test-run",
        ingest_url="https://ingest.test/v1",
        ingest_token="secret-tok",
        mirror_path=mirror,
        max_retries=2,
        backoff_base_s=0.01,
        start_background=False,
        post_fn=fake_post,
    )
    client.emit_metric("play/escape_rate", 0.5, round_num=1)
    client.emit_round(1, "started")
    flushed = client.flush()
    client.close()

    assert flushed == 2
    assert client.sent_count == 2
    assert len(calls) == 1 and len(calls[0]["events"]) == 2
    lines = mirror.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_telemetry_client_drops_oldest_over_cap_and_never_crashes(tmp_path: Path) -> None:
    def failing_post(url: str, token: str, payload: dict[str, Any], timeout_s: float) -> tuple[bool, str]:
        return False, "connection refused"

    client = TelemetryClient(
        run_id="overflow-run",
        ingest_url="https://ingest.test/v1",
        ingest_token="secret",
        mirror_path=tmp_path / "overflow.jsonl",
        max_queue=5,
        max_retries=0,
        start_background=False,
        post_fn=failing_post,
    )
    for i in range(8):
        client.emit("log", {"i": i})
    assert client.dropped_count == 3
    # Flush fails gracefully without raising
    assert client.flush() == 0
    client.close()


def test_synthetic_round_and_backfill(tmp_path: Path) -> None:
    mirror = tmp_path / "synthetic.jsonl"
    client = TelemetryClient(
        run_id="synth-1",
        ingest_url="",
        ingest_token="",
        mirror_path=mirror,
        start_background=False,
    )
    summary = send_synthetic_round(client)
    client.close()
    assert summary["flushed"] > 10
    events = [json.loads(line) for line in mirror.read_text(encoding="utf-8").splitlines()]
    types = {e["type"] for e in events}
    assert {"round", "stage", "metric", "checkpoint", "eval", "match"}.issubset(types)

    delivered: list[dict[str, Any]] = []

    def ok_post(url: str, token: str, payload: dict[str, Any], timeout_s: float) -> tuple[bool, str]:
        delivered.extend(payload["events"])
        return True, "HTTP 200"

    sent, failed = backfill_jsonl(mirror, ingest_url="https://x", ingest_token="t", post_fn=ok_post)
    assert failed == 0
    assert sent == len(events)
    assert len(delivered) == len(events)


def test_halo_callback_rank_zero_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mirror = tmp_path / "cb.jsonl"
    client = TelemetryClient(
        run_id="cb-run",
        ingest_url="",
        ingest_token="",
        mirror_path=mirror,
        start_background=False,
    )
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
