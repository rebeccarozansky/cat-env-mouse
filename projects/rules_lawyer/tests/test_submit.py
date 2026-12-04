"""Offline tests for Phase 11 submission preparation and validation (`rl submit prepare | check`)."""

from __future__ import annotations

import yaml

from rules_lawyer.config import load_app_config, repo_root
from rules_lawyer.submit import ALLOWED_PARTNER_TRACKS, check_submission, prepare_submission


def test_prepare_and_check_submission_offline() -> None:
    cfg = load_app_config()
    res = prepare_submission(cfg)
    assert res["track"] == "ft-inkling"
    assert set(res["partner_tracks"]).issubset(ALLOWED_PARTNER_TRACKS)
    assert "huggingface" not in res["partner_tracks"]
    assert "lovable" not in res["partner_tracks"]

    sub_yaml = yaml.safe_load((repo_root() / "competition" / "submission.yaml").read_text(encoding="utf-8"))
    assert sub_yaml["schema"] == 1
    assert sub_yaml["extra"]["model"] == "thinkingmachines/Inkling-2-Mini"
    assert "heldout_builder" in sub_yaml["finetune"]["eval_command"]

    checks = check_submission(offline=True)
    failed = [c for c in checks if not c.ok]
    assert not failed, f"Failed offline submission checks: {failed}"
