"""Environment setup (`rl setup`) and credential/endpoint diagnostics (`rl doctor`)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from rules_lawyer.config import AppConfig, env_value

REQUIRED_ENV_GROUPS: dict[str, list[str]] = {
    "rl-hf": ["HF_TOKEN", "HF_NAMESPACE"],
    "rl-openrouter": ["OPENROUTER_API_KEY"],
    "rl-baseten": ["BASETEN_API_KEY"],
    "rl-whitecircle": ["WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID"],
    "rl-ingest": ["RL_INGEST_URL", "RL_INGEST_TOKEN"],
}

OPTIONAL_ENV_GROUPS: dict[str, list[str]] = {
    "rl-nebius": ["NEBIUS_API_KEY"],
    "rl-wandb": ["WANDB_API_KEY"],
}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one doctor/setup check."""

    name: str
    ok: bool
    detail: str
    optional: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "detail": self.detail,
            "optional": self.optional,
        }


def check_cli_tools(which_fn: Callable[[str], str | None] = shutil.which) -> list[CheckResult]:
    """Check whether required external CLI tools are available on PATH."""
    tools = [
        ("uv", False),
        ("git", False),
        ("modal", False),
        ("gh", True),
        ("hf", True),
    ]
    results: list[CheckResult] = []
    for tool, optional in tools:
        path = which_fn(tool)
        results.append(
            CheckResult(
                name=f"tool:{tool}",
                ok=path is not None,
                detail=path or "not found on PATH",
                optional=optional,
            )
        )
    return results


def check_env_vars() -> list[CheckResult]:
    """Verify presence of required and optional `.env` variables."""
    results: list[CheckResult] = []
    for secret_name, keys in REQUIRED_ENV_GROUPS.items():
        missing = [k for k in keys if not env_value(k)]
        results.append(
            CheckResult(
                name=f"env:{secret_name}",
                ok=not missing,
                detail="configured" if not missing else f"missing: {', '.join(missing)}",
                optional=False,
            )
        )
    modal_missing = [k for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET") if not env_value(k)]
    results.append(
        CheckResult(
            name="env:modal",
            ok=not modal_missing,
            detail="configured" if not modal_missing else f"missing: {', '.join(modal_missing)}",
            optional=False,
        )
    )
    for secret_name, keys in OPTIONAL_ENV_GROUPS.items():
        missing = [k for k in keys if not env_value(k)]
        results.append(
            CheckResult(
                name=f"env:{secret_name}",
                ok=not missing,
                detail="configured" if not missing else f"unset (optional): {', '.join(missing)}",
                optional=True,
            )
        )
    return results


def _probe_http(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any] | None = None,
    timeout_s: float = 10.0,
) -> tuple[bool, str]:
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.request(method, url, headers=headers, json=json_body)
        if 200 <= resp.status_code < 300:
            return True, f"HTTP {resp.status_code}"
        return False, f"HTTP {resp.status_code}: {resp.text[:160]}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def run_doctor(
    cfg: AppConfig,
    *,
    offline: bool = False,
    http_probe: Callable[..., tuple[bool, str]] = _probe_http,
) -> list[CheckResult]:
    """Run local tool, environment, and (unless offline) live endpoint checks."""
    results = check_cli_tools() + check_env_vars()
    if offline:
        return results

    # OpenRouter
    or_key = env_value("OPENROUTER_API_KEY")
    if or_key:
        ok, detail = http_probe(
            "GET",
            f"{cfg.providers.providers['openrouter'].base_url}/models",
            headers={"Authorization": f"Bearer {or_key}"},
        )
        results.append(CheckResult("endpoint:openrouter", ok, detail))
    else:
        results.append(CheckResult("endpoint:openrouter", False, "OPENROUTER_API_KEY unset"))

    # Hugging Face
    hf_token = env_value("HF_TOKEN")
    if hf_token:
        ok, detail = http_probe(
            "GET",
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {hf_token}"},
        )
        results.append(CheckResult("endpoint:hf", ok, detail))
    else:
        results.append(CheckResult("endpoint:hf", False, "HF_TOKEN unset"))

    # White Circle
    wc_key = env_value("WHITECIRCLE_API_KEY")
    if wc_key:
        ok, detail = http_probe(
            "GET",
            "https://us.whitecircle.com/api/policies",
            headers={"Authorization": f"Bearer {wc_key}", "whitecircle-version": "2026-06-01"},
        )
        results.append(CheckResult("endpoint:whitecircle", ok, detail))
    else:
        results.append(CheckResult("endpoint:whitecircle", False, "WHITECIRCLE_API_KEY unset"))

    # Lovable ingest ping
    ingest_url = env_value("RL_INGEST_URL")
    ingest_token = env_value("RL_INGEST_TOKEN")
    if ingest_url and ingest_token:
        ping_payload = {
            "events": [
                {
                    "type": "log",
                    "run_id": "doctor-ping",
                    "ts": datetime.now(UTC).isoformat(),
                    "payload": {"level": "info", "message": "rl doctor ping"},
                }
            ]
        }
        ok, detail = http_probe(
            "POST",
            ingest_url,
            headers={"x-ingest-token": ingest_token, "content-type": "application/json"},
            json_body=ping_payload,
        )
        results.append(CheckResult("endpoint:lovable-ingest", ok, detail))
    else:
        results.append(
            CheckResult("endpoint:lovable-ingest", False, "RL_INGEST_URL or RL_INGEST_TOKEN unset")
        )

    # Modal CLI auth check
    if shutil.which("modal"):
        proc = subprocess.run(["modal", "profile", "current"], capture_output=True, text=True, check=False)
        results.append(
            CheckResult(
                "endpoint:modal",
                proc.returncode == 0,
                (proc.stdout or proc.stderr).strip() or f"exit {proc.returncode}",
            )
        )
    else:
        results.append(CheckResult("endpoint:modal", False, "modal CLI not installed"))

    return results


def plan_modal_setup(cfg: AppConfig) -> list[list[str]]:
    """Build the exact `modal` CLI commands needed to provision secrets and v2 volumes."""
    commands: list[list[str]] = []
    for vol in cfg.infra.modal.volumes.values():
        commands.append(["modal", "volume", "create", vol.name, "--version", str(vol.version)])

    all_groups = {**REQUIRED_ENV_GROUPS, **OPTIONAL_ENV_GROUPS}
    for secret_name, keys in all_groups.items():
        present = {k: env_value(k) for k in keys if env_value(k)}
        if not present:
            continue
        cmd = ["modal", "secret", "create", "--force", secret_name]
        for k, v in present.items():
            cmd.append(f"{k}={v}")
        commands.append(cmd)
    return commands


def run_setup(cfg: AppConfig, *, dry_run: bool = False) -> list[CheckResult]:
    """Check tools and create Modal Secrets & Volumes from `.env`."""
    results = check_cli_tools() + check_env_vars()
    commands = plan_modal_setup(cfg)
    for cmd in commands:
        redacted = [
            f"{part.split('=', 1)[0]}=***" if "=" in part and not part.startswith("-") else part
            for part in cmd
        ]
        label = " ".join(redacted)
        if dry_run:
            results.append(CheckResult(f"setup:{cmd[1]}:{cmd[3] if len(cmd) > 3 else ''}", True, f"[dry-run] {label}"))
            continue
        if not shutil.which("modal"):
            results.append(CheckResult("setup:modal", False, f"modal CLI missing; skipped: {label}"))
            continue
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        ok = proc.returncode == 0 or "already exists" in (proc.stderr or "").lower()
        results.append(
            CheckResult(
                f"setup:{cmd[1]}",
                ok,
                (proc.stdout or proc.stderr).strip() or label,
            )
        )
    return results
