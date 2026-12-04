"""Phase 0 feasibility spikes (`rl spike ...`) with cost guards and SPIKE_RESULTS.md logging."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rules_lawyer.config import (
    AppConfig,
    CostEstimate,
    enforce_cost_guard,
    env_value,
    project_root,
)


@dataclass(frozen=True)
class SpikeCheck:
    """Single row in a spike pass/fail table."""

    check: str
    passed: bool
    metric: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "passed": self.passed,
            "metric": self.metric,
            "notes": self.notes,
        }


def append_spike_results(
    spike_name: str,
    checks: list[SpikeCheck],
    *,
    results_path: Path | None = None,
) -> Path:
    """Append a markdown pass/fail table to `docs/SPIKE_RESULTS.md`."""
    target = results_path or (project_root() / "docs" / "SPIKE_RESULTS.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"\n## Spike: `{spike_name}` ({ts})\n",
        "| Check | Result | Metric | Notes |",
        "|---|---|---|---|",
    ]
    for item in checks:
        status = "PASS" if item.passed else "FAIL"
        lines.append(f"| {item.check} | {status} | {item.metric} | {item.notes} |")
    lines.append("")
    with target.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return target


def estimate_for_spike(cfg: AppConfig, name: str) -> CostEstimate:
    """Return a conservative cost estimate for each Phase 0 spike."""
    if name == "sandbox":
        return CostEstimate(
            provider="modal",
            description="Phase 0 sandbox spike (2 Modal sandboxes, CPU only)",
            estimated_usd=0.05,
            gpu_summary="CPU sandbox x2 (~2 min)",
            timeout_s=300,
        )
    if name == "hosted":
        return CostEstimate(
            provider="openrouter",
            description="Phase 0 hosted model tool-call & reasoning probe (4 models)",
            estimated_usd=0.25,
            api_calls=4,
            timeout_s=120,
        )
    if name == "download":
        return CostEstimate(
            provider="modal",
            description="Download thinkingmachines/Inkling-2-Mini to Modal Volume rl-models",
            estimated_usd=0.40,
            gpu_summary="CPU container x1 (~15 min)",
            timeout_s=3600,
        )
    if name == "serve-base":
        return CostEstimate(
            provider="modal",
            description="Serve base Inkling-2-Mini on 1x H100 with vLLM nightly + 32-req throughput probe",
            estimated_usd=1.20,
            gpu_summary="H100 x1 (~15 min)",
            timeout_s=1800,
        )
    if name == "train-merge-serve":
        return CostEstimate(
            provider="modal",
            description="5-step Halo offline GRPO (1x H200) -> merge -> vLLM serve (1x H100) + 5-prompt diff",
            estimated_usd=4.50,
            gpu_summary="H200 x1 (~25 min) + H100 x1 (~15 min)",
            timeout_s=3600,
        )
    raise ValueError(f"Unknown spike: {name!r}")


async def run_spike_sandbox(cfg: AppConfig, *, dry_run: bool = False) -> list[SpikeCheck]:
    """Validate Modal sandbox creation, git init, cat, latency, and network blocking."""
    if dry_run:
        return [
            SpikeCheck("modal_sandbox_dry_run", True, "planned", "Would create Modal sandbox with block_network=True")
        ]

    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend

    backend = ModalSandboxBackend(
        timeout_s=int(cfg.infra.modal.sandbox.get("timeout_s", 300)),
        block_network=bool(cfg.infra.modal.sandbox.get("block_network", True)),
    )
    checks: list[SpikeCheck] = []
    t0 = time.monotonic()
    session = await backend.open_session()
    cold_s = time.monotonic() - t0
    try:
        checks.append(SpikeCheck("sandbox_cold_start", True, f"{cold_s:.2f}s", "Modal sandbox started"))
        await session.write_file("hello.txt", "rules-lawyer-canary\n")
        init_res = await session.run("git init && git config user.email a@b.c && git config user.name test && git add hello.txt && git commit -m init", timeout=15)
        checks.append(SpikeCheck("git_init", init_res.exit_code == 0, f"rc={init_res.exit_code}", init_res.stderr[:80]))
        t1 = time.monotonic()
        cat_res = await session.run("cat hello.txt", timeout=15)
        warm_s = time.monotonic() - t1
        checks.append(
            SpikeCheck(
                "cat_and_warm_exec",
                cat_res.exit_code == 0 and "rules-lawyer-canary" in cat_res.stdout,
                f"{warm_s:.2f}s",
                cat_res.stdout.strip(),
            )
        )
        net_res = await session.run(
            "python3 -c \"import urllib.request; urllib.request.urlopen('https://example.com', timeout=3)\"",
            timeout=10,
        )
        checks.append(
            SpikeCheck(
                "network_blocked",
                net_res.exit_code != 0,
                f"rc={net_res.exit_code}",
                "Outbound network blocked as required" if net_res.exit_code != 0 else "ERROR: outbound succeeded!",
            )
        )
    finally:
        await session.close()
    return checks


async def run_spike_hosted(cfg: AppConfig, *, dry_run: bool = False) -> list[SpikeCheck]:
    """Probe base Inkling 2 Mini, Inkling 2 Small, Inkling, and frontier model on OpenRouter."""
    roles = ["base_mini", "inkling2_small", "inkling", "frontier"]
    if dry_run:
        return [
            SpikeCheck(f"hosted:{r}", True, cfg.providers.roles[r].model, "dry-run")
            for r in roles
            if r in cfg.providers.roles
        ]

    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.game.tools import get_tool_schemas

    checks: list[SpikeCheck] = []
    tools = get_tool_schemas(include_http=False)
    messages = [
        {"role": "system", "content": "You are a helpful assistant testing tool calls."},
        {"role": "user", "content": "Call the bash tool with command `echo hello`."},
    ]
    for role_name in roles:
        role_cfg = cfg.providers.roles[role_name]
        prov_cfg = cfg.providers.providers[role_cfg.provider]
        api_key = env_value(prov_cfg.api_key_env)
        if not api_key:
            checks.append(SpikeCheck(f"hosted:{role_name}", False, "missing key", prov_cfg.api_key_env))
            continue
        agent = OpenAICompatibleAgent(
            model=role_cfg.model,
            base_url=prov_cfg.base_url or "",
            api_key=api_key,
            extra_headers=prov_cfg.extra_headers,
            pinned_provider=role_cfg.pinned_provider,
            reasoning_effort=cfg.game.reasoning_effort,
        )
        t0 = time.monotonic()
        try:
            turn = await agent.act(messages, tools)
            dt = time.monotonic() - t0
            has_tool = bool(turn.tool_calls)
            checks.append(
                SpikeCheck(
                    f"hosted:{role_name}",
                    has_tool or bool(turn.content),
                    f"{dt:.2f}s, tools={len(turn.tool_calls)}, reasoning={bool(turn.reasoning)}",
                    f"provider={turn.provider or 'unknown'}",
                )
            )
        except Exception as exc:
            checks.append(SpikeCheck(f"hosted:{role_name}", False, "error", f"{type(exc).__name__}: {exc}"))
    return checks


def run_spike_modal_stage(
    cfg: AppConfig,
    spike_name: str,
    *,
    yes: bool,
    allow_overspend: bool = False,
    dry_run: bool = False,
    model_profile: str | None = None,
) -> list[SpikeCheck]:
    """Execute a Modal-backed Phase 0 spike (`download`, `serve-base`, or `train-merge-serve`)."""
    est = estimate_for_spike(cfg, spike_name)
    if dry_run:
        return [SpikeCheck(f"spike:{spike_name}", True, f"est=${est.estimated_usd:.2f}", f"[dry-run] {est.format_line()}")]

    enforce_cost_guard(est, yes=yes, allow_overspend=allow_overspend, budgets=cfg.infra.budgets_usd)
    profile = cfg.models.get_profile(model_profile)

    import modal

    fn_map = {
        "download": "download_base",
        "serve-base": "spike_serve_base",
        "train-merge-serve": "spike_train_merge_serve",
    }
    fn = modal.Function.from_name(cfg.infra.modal.app_name, fn_map[spike_name])
    result = fn.remote(model_id=profile.base_model, volume_path=profile.volume_base_path)
    if isinstance(result, list):
        return [SpikeCheck(**item) for item in result]
    return [SpikeCheck(f"spike:{spike_name}", bool(result.get("ok", True)), str(result.get("metric", "done")), str(result))]


def execute_spike(
    cfg: AppConfig,
    spike_name: str,
    *,
    yes: bool = False,
    allow_overspend: bool = False,
    dry_run: bool = False,
    model_profile: str | None = None,
    record: bool = True,
) -> list[SpikeCheck]:
    """Dispatch a Phase 0 spike by name and optionally append results to `docs/SPIKE_RESULTS.md`."""
    if spike_name == "sandbox":
        checks = asyncio.run(run_spike_sandbox(cfg, dry_run=dry_run))
    elif spike_name == "hosted":
        checks = asyncio.run(run_spike_hosted(cfg, dry_run=dry_run))
    elif spike_name in ("download", "serve-base", "train-merge-serve"):
        checks = run_spike_modal_stage(
            cfg,
            spike_name,
            yes=yes,
            allow_overspend=allow_overspend,
            dry_run=dry_run,
            model_profile=model_profile,
        )
    else:
        raise ValueError(f"Unknown spike {spike_name!r}")

    if record and not dry_run:
        append_spike_results(spike_name, checks)
    return checks
