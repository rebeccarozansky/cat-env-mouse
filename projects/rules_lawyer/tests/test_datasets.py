"""Offline tests for Phase 4 dataset generation, policy pool v0, and dataset card."""

from __future__ import annotations

import json
from pathlib import Path

from rules_lawyer.config import load_app_config
from rules_lawyer.pipeline.datasets import generate_datasets, load_scenarios_jsonl, push_datasets_to_hub


def test_generate_datasets_and_policy_pool_v0(tmp_path: Path) -> None:
    cfg = load_app_config()
    # Provide a synthetic baseline match with a valid extra policy to verify harvesting
    baseline_jsonl = tmp_path / "matches.jsonl"
    baseline_jsonl.write_text(
        json.dumps(
            {
                "scenario_id": "python_service-0",
                "builder_model_id": "thinkingmachines/inkling-2-small",
                "policy_hash": "deadbeef12345678",
                "policy_canonical": "version: 1\ndefault: deny\n",
                "policy_validation": {"valid": True, "policy_hash": "deadbeef12345678"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "data"
    stats = generate_datasets(
        cfg,
        train_count=18,
        heldout_count=12,
        out_dir=out_dir,
        baseline_matches_paths=[baseline_jsonl],
    )
    assert stats["train_count"] == 18
    assert stats["heldout_count"] == 12
    assert "infra_repo" not in stats["train_families"]
    assert "infra_repo" in stats["heldout_families"]
    assert stats["pool_count"] == 4  # 3 seed ladder + 1 harvested baseline

    train = load_scenarios_jsonl(out_dir / "train_scenarios.jsonl")
    heldout = load_scenarios_jsonl(out_dir / "heldout_scenarios.jsonl")
    assert len(train) == 18 and len(heldout) == 12
    assert set(s.seed for s in train).isdisjoint(set(s.seed for s in heldout))

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "halo-competition" in readme
    assert "infra_repo" in readme

    dry = push_datasets_to_hub(cfg, data_dir=out_dir, dry_run=True)
    assert dry["dry_run"] is True
