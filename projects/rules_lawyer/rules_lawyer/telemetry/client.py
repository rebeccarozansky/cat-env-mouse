"""Thread-safe local JSONL telemetry emitter for Rules Lawyer runs, matches, and metrics."""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from rules_lawyer.config import project_root

logger = logging.getLogger("rules_lawyer.telemetry")

EventType = Literal["round", "stage", "metric", "match", "match_event", "checkpoint", "eval", "log"]


def make_event(event_type: EventType, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Construct a structured telemetry event envelope."""
    return {
        "type": event_type,
        "run_id": run_id,
        "ts": datetime.now(UTC).isoformat(),
        "payload": payload,
    }


class TelemetryClient:
    """Thread-safe, fail-open local JSONL telemetry writer under `artifacts/telemetry/`."""

    def __init__(
        self,
        *,
        run_id: str,
        mirror_path: Path | None = None,
    ) -> None:
        self.run_id = run_id
        self.mirror_path = mirror_path or (project_root() / "artifacts" / "telemetry" / f"{run_id}.jsonl")
        self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._event_count = 0

    @property
    def event_count(self) -> int:
        with self._lock:
            return self._event_count

    def emit(self, event_type: EventType, payload: dict[str, Any]) -> dict[str, Any]:
        """Write an event to the local JSONL log; never raises."""
        event = make_event(event_type, self.run_id, payload)
        with self._lock:
            try:
                with self.mirror_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event, default=str) + "\n")
                self._event_count += 1
            except Exception as exc:
                logger.warning("Failed to write telemetry event locally: %s", exc)
        return event

    def emit_round(self, round_num: int, status: str, decisions: dict[str, Any] | None = None) -> None:
        self.emit("round", {"round": round_num, "status": status, "decisions": decisions or {}})

    def emit_stage(
        self,
        round_num: int,
        stage: str,
        status: str,
        *,
        progress: float = 0.0,
        detail: str = "",
    ) -> None:
        self.emit(
            "stage",
            {
                "round": round_num,
                "stage": stage,
                "status": status,
                "progress": max(0.0, min(1.0, float(progress))),
                "detail": detail,
            },
        )

    def emit_metric(
        self,
        key: str,
        value: float,
        *,
        round_num: int = 0,
        role: str = "system",
        stage: str = "play",
        step: int = 0,
    ) -> None:
        self.emit(
            "metric",
            {
                "round": round_num,
                "role": role,
                "stage": stage,
                "step": step,
                "key": key,
                "value": float(value),
            },
        )

    def emit_match(self, record_dict: dict[str, Any], *, round_num: int = 0, source: str = "training") -> None:
        self.emit("match", {**record_dict, "round": round_num, "source": source})

    def emit_match_event(self, match_id: str, seq: int, kind: str, data: dict[str, Any]) -> None:
        self.emit("match_event", {"match_id": match_id, "seq": seq, "kind": kind, "data": data})

    def emit_checkpoint(self, role: str, round_num: int, path: str, hf_repo: str | None = None) -> None:
        self.emit("checkpoint", {"role": role, "round": round_num, "path": path, "hf_repo": hf_repo})

    def emit_eval(
        self,
        benchmark: str,
        model: str,
        metrics: dict[str, float],
        *,
        matrix: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"benchmark": benchmark, "model": model, "metrics": metrics}
        if matrix is not None:
            payload["matrix"] = matrix
        self.emit("eval", payload)

    def flush(self) -> int:
        """No-op for compatibility since events are flushed on write."""
        return self.event_count

    def close(self) -> None:
        """Close hook retained for caller lifecycle symmetry."""
        return None
