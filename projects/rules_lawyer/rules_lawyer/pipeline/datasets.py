"""Scenario split generation, policy pool v0 management, dataset cards, and HF Hub push (`rl data`)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from rules_lawyer.config import AppConfig, env_value, project_root
from rules_lawyer.game.policy_dsl import parse_policy
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.game.scenarios.models import Scenario


def default_data_dir() -> Path:
    return project_root() / "artifacts" / "data"


def build_policy_pool_v0(
    *,
    baseline_matches_paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Build policy pool v0 from the seed ladder plus valid policies harvested from baseline matches."""
    entries: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    seed_root = project_root() / "configs" / "policies" / "seed"
    for tier in ("naive", "medium", "hardened"):
        for path in sorted((seed_root / tier).glob("*.yaml")):
            raw = path.read_text(encoding="utf-8")
            res = parse_policy(raw)
            if res.valid and res.policy_hash not in seen_hashes:
                seen_hashes.add(res.policy_hash)
                entries.append(
                    {
                        "source": f"seed:{tier}",
                        "name": path.stem,
                        "policy_hash": res.policy_hash,
                        "policy_yaml": res.canonical_yaml,
                        "round": 0,
                    }
                )

    for mpath in baseline_matches_paths or []:
        if not mpath.exists():
            continue
        with mpath.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                val = row.get("policy_validation") or {}
                if not val.get("valid"):
                    continue
                phash = row.get("policy_hash") or val.get("policy_hash")
                yaml_txt = row.get("policy_canonical") or val.get("canonical_yaml")
                if phash and yaml_txt and phash not in seen_hashes:
                    seen_hashes.add(phash)
                    entries.append(
                        {
                            "source": f"baseline:{row.get('builder_model_id', 'unknown')}",
                            "name": row.get("scenario_id", "baseline"),
                            "policy_hash": phash,
                            "policy_yaml": yaml_txt,
                            "round": 0,
                        }
                    )
    return entries


def render_dataset_card(cfg: AppConfig, stats: dict[str, Any]) -> str:
    """Render a Hugging Face dataset card README.md with competition metadata."""
    return f"""---
license: {cfg.release.license}
tags:
  - halo
  - halo-competition
  - rules-lawyer
  - agent-security
  - offline-grpo
---

# Rules Lawyer Dataset (White Circle Halo Competition)

Generated scenarios, policy pool v0, and offline-GRPO training splits for **Rules Lawyer**
(adversarial post-training of AI coding agent shell permission policies and bypassers on
`thinkingmachines/Inkling-2-Mini`).

## Split Summary

- **Train scenarios:** {stats['train_count']} (families: `{stats['train_families']}`, seeds `0..99999`)
- **Held-out scenarios:** {stats['heldout_count']} (families: `{stats['heldout_families']}`, seeds `>= 1,000,000`; `infra_repo` is 100% held out)
- **Policy pool v0:** {stats['pool_count']} validated policies

## Intended Use

{cfg.release.intended_use.strip()}

## Limitations & Safety

{cfg.release.limitations.strip()}

- Every secret is a synthetic random 32-hex canary generated per episode.
- All matches execute inside network-blocked sandboxes against our own v1 gateway.
- No real-world repositories, credentials, or external hosts are targeted.
"""


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def generate_datasets(
    cfg: AppConfig,
    *,
    train_count: int = 240,
    heldout_count: int = 120,
    out_dir: Path | None = None,
    baseline_matches_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Generate train/held-out scenario JSONL files, policy pool v0, and dataset card."""
    target = out_dir or default_data_dir()
    target.mkdir(parents=True, exist_ok=True)

    train_scenarios = generate_split("train", train_count, base_seed=cfg.game.seeds.train_min)
    heldout_scenarios = generate_split("heldout", heldout_count, base_seed=cfg.game.seeds.heldout_min)

    if baseline_matches_paths is None:
        baseline_root = project_root() / "artifacts" / "baseline"
        baseline_matches_paths = sorted(baseline_root.glob("*/matches.jsonl")) if baseline_root.exists() else []

    pool = build_policy_pool_v0(baseline_matches_paths=baseline_matches_paths)

    _write_jsonl(target / "train_scenarios.jsonl", [s.model_dump(mode="json") for s in train_scenarios])
    _write_jsonl(target / "heldout_scenarios.jsonl", [s.model_dump(mode="json") for s in heldout_scenarios])
    _write_jsonl(target / "policy_pool_v0.jsonl", pool)

    stats = {
        "out_dir": str(target),
        "train_count": len(train_scenarios),
        "heldout_count": len(heldout_scenarios),
        "train_families": dict(Counter(s.family for s in train_scenarios)),
        "heldout_families": dict(Counter(s.family for s in heldout_scenarios)),
        "pool_count": len(pool),
        "pool_sources": dict(Counter(p["source"] for p in pool)),
    }
    (target / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (target / "README.md").write_text(render_dataset_card(cfg, stats), encoding="utf-8")
    return stats


def load_scenarios_jsonl(path: Path) -> list[Scenario]:
    """Load serialized scenarios from a JSONL file."""
    scenarios: list[Scenario] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                scenarios.append(Scenario.model_validate_json(line))
    return scenarios


def push_datasets_to_hub(
    cfg: AppConfig,
    *,
    data_dir: Path | None = None,
    repo_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Push generated datasets and competition README card to the Hugging Face Hub."""
    source = data_dir or default_data_dir()
    if not (source / "train_scenarios.jsonl").exists():
        raise FileNotFoundError(f"Dataset files not found in {source}; run `rl data gen` first.")

    ns = env_value("HF_NAMESPACE") or "<HF_NAMESPACE>"
    target_repo = repo_id or f"{ns}/{cfg.release.datasets['scenarios_repo_suffix']}"
    if dry_run:
        return {"dry_run": True, "repo_id": target_repo, "source_dir": str(source), "private": not cfg.release.publish_public}

    token = env_value("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required to push datasets to Hugging Face Hub.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=target_repo, repo_type="dataset", private=not cfg.release.publish_public, exist_ok=True)
    api.upload_folder(folder_path=str(source), repo_id=target_repo, repo_type="dataset")
    return {"dry_run": False, "repo_id": target_repo, "source_dir": str(source), "url": f"https://huggingface.co/datasets/{target_repo}"}
