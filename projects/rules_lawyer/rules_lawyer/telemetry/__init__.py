"""Non-blocking batched telemetry client and Halo training callback."""

from rules_lawyer.telemetry.client import TelemetryClient, backfill_jsonl, send_synthetic_round

__all__ = ["TelemetryClient", "backfill_jsonl", "send_synthetic_round"]
