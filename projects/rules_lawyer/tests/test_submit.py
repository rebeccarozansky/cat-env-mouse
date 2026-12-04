"""Offline tests for Phase 11 submission preparation and validation (`rl submit prepare | check`)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml

from rules_lawyer.config import load_app_config, repo_root
from rules_lawyer.submit import ALLOWED_PARTNER_TRACKS, check_submission, prepare_submission


def test_prepare_and_check_submission_offline(tmp_path: Path) -> None:
    # Prepare into a copy: the committed competition/ files are the submission, and a test run must not rewrite them.
    (tmp_path / "competition").mkdir()
    shutil.copy(repo_root() / "competition" / "submission.yaml", tmp_path / "competition" / "submission.yaml")
    committed = (repo_root() / "competition" / "submission.yaml").read_bytes()

    cfg = load_app_config()
    res = prepare_submission(cfg, root=tmp_path)
    assert res["track"] == "ft-inkling"
    assert set(res["partner_tracks"]).issubset(ALLOWED_PARTNER_TRACKS)
    assert "huggingface" not in res["partner_tracks"]
    assert "lovable" not in res["partner_tracks"]
    assert (repo_root() / "competition" / "submission.yaml").read_bytes() == committed

    text = (tmp_path / "competition" / "submission.yaml").read_text(encoding="utf-8")
    # The quoted form setup.sh writes and the competition's setup check greps for.
    assert re.search(r'^base_commit: "[0-9a-f]{40}"$', text, flags=re.MULTILINE)
    sub_yaml = yaml.safe_load(text)
    assert sub_yaml["schema"] == 1
    assert sub_yaml["extra"]["model"] == "thinkingmachines/Inkling-2-Mini"
    assert "heldout_builder" in sub_yaml["finetune"]["eval_command"]
    assert sub_yaml["finetune"]["eval_command"].endswith(f"--seeds {sub_yaml['result']['repeats']}")

    checks = check_submission(offline=True)
    failed = [c for c in checks if not c.ok]
    assert not failed, f"Failed offline submission checks: {failed}"
