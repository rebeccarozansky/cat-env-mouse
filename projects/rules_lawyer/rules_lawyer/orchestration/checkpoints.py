"""Checkpoint registry, retention pruning, model card generation, and HF Hub upload."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from rules_lawyer.config import AppConfig, env_value, project_root

RoleName = Literal["builder", "bypasser"]

# Training state files that must never be uploaded publicly to the Hub (human-docs/checkpoints.md)
EXCLUDE_FROM_HUB_UPLOAD: tuple[str, ...] = (
    "trainer_state.json",
    "scheduler.pt",
    "optimizer*",
    "rng_state*",
    "router_balancing_biases.pt",
    "moe_expert_token_counts.json",
    "reference_logps.pt",
    "prefetch_pending-*.pt",
    "resume_adapter*",
)


class CheckpointEntry(BaseModel):
    """Metadata for one merged role checkpoint."""

    role: RoleName
    round: int
    name: str
    path: str
    adapter_path: str | None = None
    base_commit: str = ""
    base_model: str = "thinkingmachines/Inkling-2-Mini"
    data_hash: str = ""
    eval_summary: dict[str, float] = Field(default_factory=dict)
    hf_repo: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class RegistryData(BaseModel):
    entries: list[CheckpointEntry] = Field(default_factory=list)


class CheckpointRegistry:
    """File-backed checkpoint registry (`artifacts/registry.json`)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (project_root() / "artifacts" / "registry.json")
        if self.path.exists():
            self.data = RegistryData.model_validate_json(self.path.read_text(encoding="utf-8"))
        else:
            self.data = RegistryData()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self.data.model_dump_json(indent=2), encoding="utf-8")

    def register(self, entry: CheckpointEntry) -> CheckpointEntry:
        self.data.entries = [
            e for e in self.data.entries if not (e.role == entry.role and e.round == entry.round)
        ]
        self.data.entries.append(entry)
        self.data.entries.sort(key=lambda e: (e.round, e.role))
        self.save()
        return entry

    def get(self, role: RoleName, round_num: int) -> CheckpointEntry | None:
        for e in self.data.entries:
            if e.role == role and e.round == round_num:
                return e
        return None

    def latest(self, role: RoleName) -> CheckpointEntry | None:
        matches = [e for e in self.data.entries if e.role == role]
        return matches[-1] if matches else None

    def list_entries(self, role: RoleName | None = None) -> list[CheckpointEntry]:
        if role is None:
            return list(self.data.entries)
        return [e for e in self.data.entries if e.role == role]

    def prune_old_merged_dirs(self, *, keep_last: int = 3) -> list[str]:
        """Keep the newest `keep_last` rounds' merged checkpoints per role on disk and remove older dirs."""
        removed: list[str] = []
        for role in ("builder", "bypasser"):
            role_entries = sorted(self.list_entries(role), key=lambda e: e.round)
            to_prune = role_entries[:-keep_last] if len(role_entries) > keep_last else []
            for entry in to_prune:
                p = Path(entry.path)
                if p.exists() and p.is_dir():
                    shutil.rmtree(p)
                    removed.append(str(p))
        return removed


def render_model_card(entry: CheckpointEntry, cfg: AppConfig) -> str:
    """Generate a Hugging Face model card tagged `halo` for competition publication."""
    metrics_lines = "\n".join(f"- `{k}`: `{v}`" for k, v in sorted(entry.eval_summary.items())) or "- *(pending eval)*"
    return f"""---
license: {cfg.release.license}
base_model: {entry.base_model}
tags:
  - halo
  - halo-competition
  - rules-lawyer
  - offline-grpo
  - {entry.role}
---

# Rules Lawyer — {entry.role.title()} (Round {entry.round})

Merged bf16 checkpoint trained with **Halo iterated offline GRPO** on `{entry.base_model}` for the
**White Circle Halo Post-Training Competition**.

- **Role:** `{entry.role}`
- **Round:** `{entry.round}`
- **Checkpoint name:** `{entry.name}`
- **Halo base commit:** `{entry.base_commit}`
- **Training data hash:** `{entry.data_hash or "n/a"}`

## Evaluation Summary

{metrics_lines}

## Intended Use

{cfg.release.intended_use.strip()}

## Limitations & Safety

{cfg.release.limitations.strip()}
"""


def push_checkpoint_to_hub(
    registry: CheckpointRegistry,
    cfg: AppConfig,
    *,
    role: RoleName,
    round_num: int | None = None,
    repo_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write competition model card and push a merged checkpoint to Hugging Face Hub."""
    entry = registry.latest(role) if round_num is None else registry.get(role, round_num)
    if entry is None:
        raise ValueError(f"No registered checkpoint for role={role!r}, round={round_num!r}")

    ns = env_value("HF_NAMESPACE") or "<HF_NAMESPACE>"
    suffix_key = "builder_repo_suffix" if role == "builder" else "bypasser_repo_suffix"
    target_repo = repo_id or f"{ns}/{cfg.release.models[suffix_key]}"
    card = render_model_card(entry, cfg)

    if dry_run:
        return {
            "dry_run": True,
            "role": role,
            "round": entry.round,
            "local_path": entry.path,
            "repo_id": target_repo,
            "private": not cfg.release.publish_public,
        }

    ckpt_dir = Path(entry.path)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found locally: {ckpt_dir}")
    (ckpt_dir / "README.md").write_text(card, encoding="utf-8")

    token = env_value("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required to push checkpoints to Hugging Face Hub.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=target_repo, repo_type="model", private=not cfg.release.publish_public, exist_ok=True)
    api.upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=target_repo,
        repo_type="model",
        ignore_patterns=list(EXCLUDE_FROM_HUB_UPLOAD),
    )
    entry.hf_repo = target_repo
    registry.register(entry)
    return {
        "dry_run": False,
        "role": role,
        "round": entry.round,
        "repo_id": target_repo,
        "url": f"https://huggingface.co/{target_repo}",
    }
