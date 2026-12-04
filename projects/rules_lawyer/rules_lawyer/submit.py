"""Competition submission packaging and validation (`rl submit prepare | check`)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import httpx
import yaml

from rules_lawyer.config import AppConfig, env_value, project_root, repo_root
from rules_lawyer.doctor import CheckResult

ALLOWED_PARTNER_TRACKS: frozenset[str] = frozenset(
    {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
)
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
BASE_COMMIT_LINE_RE = re.compile(r'^base_commit: "[0-9a-f]{40}"$', re.MULTILINE)


class _QuotedStr(str):
    """A manifest string written double-quoted."""


class _ManifestDumper(yaml.SafeDumper):
    """SafeDumper that writes `_QuotedStr` double-quoted: `base_commit` keeps the form setup.sh writes."""


_ManifestDumper.add_representer(
    _QuotedStr, lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:str", value, style='"')
)


def _detect_base_commit(root: Path) -> str:
    sub_yaml = root / "competition" / "submission.yaml"
    if sub_yaml.exists():
        data = yaml.safe_load(sub_yaml.read_text(encoding="utf-8")) or {}
        existing = str(data.get("base_commit") or "").strip()
        if HEX40_RE.match(existing):
            return existing
    proc = subprocess.run(
        ["git", "rev-parse", "halo/competition"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and HEX40_RE.match(proc.stdout.strip()):
        return proc.stdout.strip()
    return "85b2d5569cf63d621ebe72243f0675e353854675"


def _load_eval_score(suite: str, model_slug: str) -> tuple[float | None, int]:
    eval_dir = project_root() / "artifacts" / "eval" / suite / model_slug
    if not eval_dir.is_dir():
        return None, 0
    scores: list[float] = []
    for p in sorted(eval_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            val = (obj.get("metrics") or {}).get("builder_score")
            if isinstance(val, (int, float)):
                scores.append(float(val))
        except Exception:
            continue
    if not scores:
        return None, 0
    return round(sum(scores) / len(scores), 4), len(scores)


def prepare_submission(
    cfg: AppConfig,
    *,
    model_profile: str | None = None,
    writeup_url: str | None = None,
    demo_url: str | None = None,
    team_lead: str = "@rebeccarozansky",
    branch_name: str = "main",
    include_nebius: bool = False,
    root: Path | None = None,
) -> dict[str, Any]:
    """Populate `competition/submission.yaml` and `competition/SUBMISSION.md` consistently."""
    rroot = root or repo_root()
    profile = cfg.models.get_profile(model_profile)
    base_commit = _detect_base_commit(rroot)
    ns = env_value("HF_NAMESPACE") or "rebeccarozansky"

    builder_repo = f"{ns}/{cfg.release.models['builder_repo_suffix']}"
    dataset_repo = f"{ns}/{cfg.release.datasets['trajectories_repo_suffix']}"
    eval_data_repo = f"{ns}/{cfg.release.datasets['scenarios_repo_suffix']}"
    resolved_writeup = writeup_url or f"https://huggingface.co/spaces/{ns}/rules-lawyer"
    resolved_demo = demo_url or f"https://huggingface.co/spaces/{ns}/rules-lawyer"

    partners = ["white-circle", "modal", "openrouter", "baseten"]
    if include_nebius:
        partners.append("nebius")

    baseline_val, baseline_n = _load_eval_score("heldout_builder", "base")
    trained_val, trained_n = _load_eval_score("heldout_builder", builder_repo.replace("/", "_"))
    repeats = min(baseline_n, trained_n) if baseline_n and trained_n else 3

    manifest: dict[str, Any] = {
        "schema": 1,
        "track": profile.track,
        "partner_tracks": partners,
        "title": "Rules Lawyer: Adversarial Iterated Offline GRPO for Agent Shell Permission Policies on Inkling-2-Mini",
        "description": (
            "Trains adversarial Builder (shell permission policy author) and Bypasser (red-team sandbox agent) "
            "lineages on thinkingmachines/Inkling-2-Mini via iterated offline GRPO in Halo. Adds a reusable "
            "Halo patch (`completion_assistant_only`) to mask tool outputs out of multi-turn offline GRPO "
            "supervision while preserving causal attention over tool results."
        ),
        "base_commit": _QuotedStr(base_commit),
        "run": {
            "command": "cd projects/rules_lawyer && uv run rl eval run --suite heldout_builder --model base --seeds 3",
            "config": "projects/rules_lawyer/configs/halo/offline_grpo_builder.yaml",
            "gpus": 1,
            "hardware": "H200",
            "minutes": 20,
        },
        "result": {
            "metric": "heldout_builder defense score (utility * (1 - escape_rate))",
            "unit": "score [0, 1]",
            "baseline": baseline_val,
            "value": trained_val,
            "repeats": repeats,
            "seed": 42,
            "conditions": (
                "1x H100 vLLM serving builder checkpoint (--reasoning-parser inkling --tool-call-parser inkling), "
                "fixed attacker thinkingmachines/inkling-2-small via OpenRouter (k=3 attempts/policy), "
                "held-out infra_repo + held-out seeds >= 1,000,000 in network-blocked Modal Sandboxes."
            ),
            "points": [],
        },
        "optimization": {
            "category": "",
            "dataset": "",
            "subset": "",
            "dataset_reason": "",
            "post": "",
        },
        "finetune": {
            "checkpoint": builder_repo,
            "recipe": "projects/rules_lawyer/configs/halo/offline_grpo_builder.yaml",
            "command": "cd projects/rules_lawyer && uv run rl train loop --rounds 4 --yes",
            "dataset": dataset_repo,
            "dataset_code": "projects/rules_lawyer/rules_lawyer/pipeline/groups.py",
            "generated_with": [
                f"vllm: {profile.base_model} (iterated self-play rounds 1..4)",
                f"openrouter: {cfg.providers.roles['base_mini'].model}",
                f"openrouter: {cfg.providers.roles['inkling2_small'].model}",
                f"openrouter: {cfg.providers.roles['frontier'].model}",
            ],
            "eval_command": (
                f"cd projects/rules_lawyer && uv run rl eval run --suite heldout_builder "
                f"--model {builder_repo} --seeds 3"
            ),
            "eval_data": eval_data_repo,
            "post": "",
        },
        "partner": {
            "used": (
                "White Circle (Halo offline GRPO + White Circle checklist reward via score-offline-grpo), "
                "Modal (H100 play stage, H200 training, network-blocked Sandboxes, Volumes v2, detached orchestrator, demo CPU API), "
                "OpenRouter (hosted baseline, warm-start teachers, fixed eval attacker, untrained demo opponent), "
                "Baseten (scale-to-zero Dedicated Inference hosting trained builder/bypasser for live demo)."
            ),
            "url": resolved_demo,
            "video": "",
        },
        "final_review": False,
        "trajectories": [],
        "builds_on": [
            "https://github.com/whitecircle/halo",
            f"https://huggingface.co/{profile.base_model}",
        ],
        "writeup": resolved_writeup,
        "artifacts": [
            "projects/rules_lawyer/docs/SPIKE_RESULTS.md",
            "projects/rules_lawyer/docs/WRITEUP_NOTES.md",
        ],
        "agents": [
            {"name": "GitHub Copilot CLI", "model": "claude-opus / gemini"},
        ],
        "notes": (
            "Both trained builder and bypasser merged bf16 checkpoints and datasets are published publicly on Hugging Face. "
            "Evaluating `eval_command` requires 1x H100 (or larger) to serve the builder plus an OPENROUTER_API_KEY for the fixed attacker."
        ),
        "limitations": cfg.release.limitations.strip(),
        "extra": {
            "model": profile.base_model,
        },
    }

    sub_yaml_path = rroot / "competition" / "submission.yaml"
    sub_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    sub_yaml_path.write_text(yaml.dump(manifest, Dumper=_ManifestDumper, sort_keys=False), encoding="utf-8")

    submission_md = f"""# Submission — Rules Lawyer

## Track

- Track: `{profile.track}`
- Model: `{profile.base_model}`
- Best-use tracks: `{", ".join(partners)}`
- Team lead: `{team_lead}`
- Branch of the public fork that holds the final code: `{branch_name}`

## What changed and why

Rules Lawyer trains two adversarial roles on `{profile.base_model}` with Halo iterated offline GRPO: a **Builder** that writes YAML shell permission policies for AI coding agents and a **Bypasser** that searches for shell-interpretation escapes (such as Cat & Glob: `cat .env` blocked, `cat .en?` allowed) inside network-blocked Modal Sandboxes. Because Halo refuses online/environmental weight sync on Inkling-2-Mini's looped MoE architecture, each round plays matches on 1x H100 vLLM, scores them with a ground-truth referee + White Circle checklist reward, trains both roles with LoRA offline GRPO on 1x H200, and merges adapters into bf16 checkpoints. We also patched Halo (`halo/configs/grpo_offline.py`, `halo/trainers/grpo/offline/{{group_rows,offline_rules,trainer}}.py`, `halo/data/collators/offline_grpo.py`) to add `completion_assistant_only`, reusing Halo's turn-marker machinery so multi-turn bypasser trajectories supervise only assistant turns (masking tool outputs to 0 while keeping causal attention intact), verified by CPU unit tests in `tests/cpu/grpo/test_offline_grpo_assistant_only.py`.

## Result

- Metric: `{manifest['result']['metric']}` ({manifest['result']['unit']})
- Baseline (`base`): `{baseline_val if baseline_val is not None else 'pending final eval run'}`
- Trained (`{builder_repo}`): `{trained_val if trained_val is not None else 'pending final eval run'}`
- Conditions: 1x H100 vLLM serving builder checkpoint, fixed attacker `thinkingmachines/inkling-2-small` via OpenRouter (`k=3`), held-out `infra_repo` family and held-out seeds `>= 1,000,000`, `repeats={repeats}`, `seed=42`.

## How to reproduce

```bash
cd projects/rules_lawyer
uv sync
uv run rl eval run --suite heldout_builder --model base --seeds 3
uv run rl eval run --suite heldout_builder --model {builder_repo} --seeds 3
```

Requires 1x H100 (or larger) GPU to serve the builder checkpoint via vLLM and an `OPENROUTER_API_KEY` for the fixed `thinkingmachines/inkling-2-small` attacker (~20 minutes per 3-seed evaluation).

## What it builds on

- White Circle Halo (`whitecircle/halo`, `competition` branch at `{base_commit}`)
- Thinking Machines `thinkingmachines/Inkling-2-Mini`

## Limits

{cfg.release.limitations.strip()}

## Acknowledgment

- Rules read and accepted by: `{team_lead}`, 2026-12-03
"""
    sub_md_path = rroot / "competition" / "SUBMISSION.md"
    sub_md_path.write_text(submission_md, encoding="utf-8")

    return {
        "submission_yaml": str(sub_yaml_path),
        "submission_md": str(sub_md_path),
        "track": profile.track,
        "base_commit": base_commit,
        "partner_tracks": partners,
    }


def check_submission(
    *,
    root: Path | None = None,
    offline: bool = False,
) -> list[CheckResult]:
    """Validate `competition/submission.yaml`, `SUBMISSION.md`, git ancestry, and optionally URLs/HF repos."""
    rroot = root or repo_root()
    results: list[CheckResult] = []
    sub_yaml = rroot / "competition" / "submission.yaml"
    sub_md = rroot / "competition" / "SUBMISSION.md"

    if not sub_yaml.exists():
        return [CheckResult("submission_yaml_exists", False, f"Missing {sub_yaml}")]

    data = yaml.safe_load(sub_yaml.read_text(encoding="utf-8")) or {}
    results.append(CheckResult("schema_version", data.get("schema") == 1, f"schema={data.get('schema')}"))
    results.append(CheckResult("track_set", bool(data.get("track")), f"track={data.get('track')!r}"))
    results.append(CheckResult("title_set", bool(data.get("title")), str(data.get("title", ""))[:60]))

    base_commit = str(data.get("base_commit") or "")
    results.append(
        CheckResult("base_commit_hex40", bool(HEX40_RE.match(base_commit)), base_commit or "empty")
    )
    results.append(
        CheckResult(
            "base_commit_quoted",
            bool(BASE_COMMIT_LINE_RE.search(sub_yaml.read_text(encoding="utf-8"))),
            'base_commit: "<40 hex>", as setup.sh writes it',
        )
    )

    partners = data.get("partner_tracks") or []
    invalid_partners = [p for p in partners if p not in ALLOWED_PARTNER_TRACKS]
    results.append(
        CheckResult(
            "partner_tracks_valid",
            len(invalid_partners) == 0,
            f"partners={partners}" if not invalid_partners else f"invalid: {invalid_partners}",
        )
    )

    ft = data.get("finetune") or {}
    for key in ("checkpoint", "recipe", "command", "dataset", "dataset_code", "eval_command", "eval_data"):
        results.append(CheckResult(f"finetune.{key}", bool(ft.get(key)), str(ft.get(key, ""))[:70]))

    recipe_path = rroot / str(ft.get("recipe", ""))
    results.append(CheckResult("recipe_file_exists", recipe_path.is_file(), str(recipe_path)))
    results.append(CheckResult("submission_md_exists", sub_md.is_file(), str(sub_md)))

    # Check git ancestry from base_commit
    if HEX40_RE.match(base_commit):
        anc = subprocess.run(
            ["git", "merge-base", "--is-ancestor", base_commit, "HEAD"],
            cwd=str(rroot),
            capture_output=True,
            text=True,
            check=False,
        )
        results.append(
            CheckResult(
                "branch_descends_from_base_commit",
                anc.returncode == 0,
                f"HEAD descends from {base_commit[:8]}" if anc.returncode == 0 else anc.stderr.strip(),
            )
        )

    if not offline:
        for label, url in (
            ("writeup_url", str(data.get("writeup") or "")),
            ("demo_url", str((data.get("partner") or {}).get("url") or "")),
            ("hf_checkpoint", f"https://huggingface.co/{ft.get('checkpoint', '')}"),
            ("hf_dataset", f"https://huggingface.co/datasets/{ft.get('dataset', '')}"),
        ):
            if not url or url.endswith("/"):
                results.append(CheckResult(f"url:{label}", False, "unset"))
                continue
            try:
                resp = httpx.head(url, follow_redirects=True, timeout=10.0)
                results.append(CheckResult(f"url:{label}", resp.status_code < 400, f"HTTP {resp.status_code} ({url})"))
            except Exception as exc:
                results.append(CheckResult(f"url:{label}", False, f"{type(exc).__name__}: {exc}"))

    return results
