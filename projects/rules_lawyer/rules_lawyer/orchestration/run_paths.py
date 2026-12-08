"""Per-run Modal Volume layout, so each `run_id` owns its ledger, registry, round data and merged checkpoints."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

RUNS_ROOT = Path("/mnt/runs")
MERGED_MODELS_ROOT = Path("/mnt/models/rl")

_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class RunPaths:
    """Paths of one training run on the Modal Volumes."""

    run_id: str

    def __post_init__(self) -> None:
        if not _RUN_ID_PATTERN.fullmatch(self.run_id):
            raise ValueError(
                f"run_id {self.run_id!r} must be 1-64 characters of letters, digits, '.', '_' or '-', starting "
                "with a letter or digit: it names the run's directories on the Modal Volumes."
            )

    @property
    def root(self) -> Path:
        return RUNS_ROOT / self.run_id

    @property
    def ledger(self) -> Path:
        return self.root / "ledger.json"

    @property
    def registry(self) -> Path:
        return self.root / "registry.json"

    @property
    def telemetry(self) -> Path:
        return self.root / "telemetry.jsonl"

    def round_dir(self, round_num: int) -> Path:
        return self.root / f"r{round_num}"

    def round_subdir(self, round_num: int) -> str:
        """`round_dir` relative to `RUNS_ROOT`, the form the Modal `train` stage takes as `output_subdir`."""
        return str(self.round_dir(round_num).relative_to(RUNS_ROOT))

    def merged_checkpoint(self, role: str, round_num: int) -> Path:
        return MERGED_MODELS_ROOT / self.run_id / f"{role}-r{round_num}"


def checkpoint_slug(ckpt_path: str) -> str:
    """A directory-safe name for a checkpoint: `<run_id>_<name>` for a run's merged checkpoint, else its name."""
    path = Path(ckpt_path)
    if path.parent.parent == MERGED_MODELS_ROOT:
        return f"{path.parent.name}_{path.name}"
    return path.name
