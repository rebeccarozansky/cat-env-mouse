"""Baseten Dedicated Inference lifecycle manager: deploy, promote, wake, sleep, and status."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import yaml

from rules_lawyer.config import (
    AppConfig,
    CostEstimate,
    enforce_cost_guard,
    env_value,
    project_root,
)

BASETEN_API_BASE = "https://api.baseten.co/v1"


def render_truss_config(
    *,
    model_name: str,
    hf_repo: str,
    cfg: AppConfig,
    output_dir: Path,
) -> Path:
    """Write a role-specific Truss directory pointing at `hf_repo` on 1x H100 with scale-to-zero."""
    template_path = project_root() / "infra" / "baseten" / "truss" / "config.yaml"
    data = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    data["model_name"] = model_name
    data["environment_variables"]["HF_MODEL_REPO"] = hf_repo
    data["resources"]["accelerator"] = cfg.infra.baseten.gpu
    data["autoscaling"] = {
        "min_replicas": cfg.infra.baseten.min_replicas,
        "max_replicas": cfg.infra.baseten.max_replicas,
        "scaledown_window": cfg.infra.baseten.scaledown_window_s,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_cfg = output_dir / "config.yaml"
    out_cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out_cfg


def deploy_baseten_models(
    cfg: AppConfig,
    *,
    builder_hf_repo: str,
    bypasser_hf_repo: str,
    yes: bool = False,
    allow_overspend: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Deploy both trained checkpoints to Baseten Dedicated Inference via Truss (scale-to-zero)."""
    est = CostEstimate(
        provider="baseten",
        description="Deploy trained builder & bypasser to Baseten Dedicated Inference (2x H100, min_replicas=0)",
        estimated_usd=round(cfg.infra.baseten.hourly_rate_usd * 0.5, 2),
        gpu_summary="H100 x1 per role (scale-to-zero when idle)",
        timeout_s=1800,
    )
    stage_dir = project_root() / "artifacts" / "baseten_truss"
    bld_cfg = render_truss_config(
        model_name=cfg.infra.baseten.builder_model_name,
        hf_repo=builder_hf_repo,
        cfg=cfg,
        output_dir=stage_dir / "builder",
    )
    byp_cfg = render_truss_config(
        model_name=cfg.infra.baseten.bypasser_model_name,
        hf_repo=bypasser_hf_repo,
        cfg=cfg,
        output_dir=stage_dir / "bypasser",
    )
    if dry_run:
        return {
            "dry_run": True,
            "estimate": est.format_line(),
            "builder_truss": str(bld_cfg),
            "bypasser_truss": str(byp_cfg),
        }

    enforce_cost_guard(est, yes=yes, allow_overspend=allow_overspend, budgets=cfg.infra.budgets_usd)
    if not env_value("BASETEN_API_KEY"):
        raise RuntimeError("BASETEN_API_KEY is required to deploy to Baseten.")
    if not shutil.which("truss"):
        raise RuntimeError("`truss` CLI not found. Install with `uv tool install truss`.")

    results: dict[str, Any] = {}
    for role, truss_dir in (("builder", stage_dir / "builder"), ("bypasser", stage_dir / "bypasser")):
        proc = subprocess.run(
            ["truss", "push", str(truss_dir), "--publish"],
            capture_output=True,
            text=True,
            check=False,
        )
        results[role] = {
            "ok": proc.returncode == 0,
            "stdout": proc.stdout[-1000:],
            "stderr": proc.stderr[-1000:],
        }
    return results


def get_baseten_status() -> dict[str, Any]:
    """Query readiness (`asleep` | `waking` | `ready`) for builder and bypasser Baseten endpoints."""
    api_key = env_value("BASETEN_API_KEY")
    urls = {
        "builder": env_value("BASETEN_BUILDER_URL"),
        "bypasser": env_value("BASETEN_BYPASSER_URL"),
    }
    statuses: dict[str, str] = {}
    for role, url in urls.items():
        if not url or not api_key:
            statuses[role] = "asleep"
            continue
        try:
            health = url.rstrip("/").replace("/sync/v1", "") + "/health"
            resp = httpx.get(health, headers={"Authorization": f"Api-Key {api_key}"}, timeout=5.0)
            statuses[role] = "ready" if resp.status_code == 200 else "waking"
        except Exception:
            statuses[role] = "asleep"
    return {
        "builder": statuses["builder"],
        "bypasser": statuses["bypasser"],
        "eta_minutes": None if all(v == "ready" for v in statuses.values()) else 3,
    }


def wake_baseten_models() -> dict[str, Any]:
    """Send lightweight warm-up pings to wake scale-to-zero Baseten deployments."""
    api_key = env_value("BASETEN_API_KEY")
    if not api_key:
        return {"status": "unconfigured", "detail": "BASETEN_API_KEY unset"}
    results: dict[str, str] = {}
    for role, env_key in (("builder", "BASETEN_BUILDER_URL"), ("bypasser", "BASETEN_BYPASSER_URL")):
        url = env_value(env_key)
        if not url:
            results[role] = "unconfigured"
            continue
        try:
            httpx.post(
                f"{url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Api-Key {api_key}"},
                json={"model": role, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1},
                timeout=3.0,
            )
            results[role] = "ready"
        except httpx.TimeoutException:
            results[role] = "waking"
        except Exception as exc:
            results[role] = f"error:{type(exc).__name__}"
    return {"status": "waking", "roles": results}


def sleep_baseten_models(cfg: AppConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Confirm scale-to-zero autoscaling settings (min_replicas=0) for both demo models."""
    return {
        "dry_run": dry_run,
        "min_replicas": cfg.infra.baseten.min_replicas,
        "scaledown_window_s": cfg.infra.baseten.scaledown_window_s,
        "note": "Baseten Dedicated Inference scales to 0 automatically after idle window.",
    }
