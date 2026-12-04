"""Optional Halo/HF TrainerCallback forwarding training metrics on global rank 0 to TelemetryClient."""

from __future__ import annotations

import os
from typing import Any

from rules_lawyer.telemetry.client import TelemetryClient


def _is_global_rank_zero() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


class RulesLawyerTelemetryCallback:
    """Forwards Halo `on_log` numeric entries to local JSONL telemetry on global rank 0 only.

    Compatible with `transformers.TrainerCallback` duck-typing without requiring `transformers`
    to be installed in lightweight local environments.
    """

    def __init__(self, client: TelemetryClient, *, round_num: int, role: str, stage: str) -> None:
        self._client = client
        self._round_num = round_num
        self._role = role
        self._stage = stage

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not _is_global_rank_zero() or not logs:
            return
        step = int(getattr(state, "global_step", 0))
        for key, val in logs.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                self._client.emit_metric(
                    key,
                    float(val),
                    round_num=self._round_num,
                    role=self._role,
                    stage=self._stage,
                    step=step,
                )

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if _is_global_rank_zero():
            self._client.flush()
