"""Typer CLI entrypoint (`rl`) for Rules Lawyer."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rules_lawyer.agents.base import Agent
from rules_lawyer.agents.human import HumanBypasserAgent
from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
from rules_lawyer.agents.scripted import make_scripted_bypasser
from rules_lawyer.config import (
    CostEstimate,
    CostGuardError,
    enforce_cost_guard,
    env_value,
    load_app_config,
    project_root,
)
from rules_lawyer.doctor import run_doctor, run_setup
from rules_lawyer.eval.placeholders.crossplay import run_crossplay_matrix
from rules_lawyer.eval.registry import ModelRef, compare_suite_runs, list_benchmarks, run_benchmark_suite
from rules_lawyer.game.match import MatchRecord, run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.scenarios.generator import generate_scenario
from rules_lawyer.game.scenarios.models import ScenarioFamily
from rules_lawyer.orchestration.balance import RoundScheduleParams
from rules_lawyer.orchestration.checkpoints import CheckpointRegistry, RoleName, push_checkpoint_to_hub
from rules_lawyer.orchestration.ledger import RunLedger
from rules_lawyer.orchestration.round import run_single_round
from rules_lawyer.pipeline.baseline import estimate_baseline_cost, run_baseline
from rules_lawyer.pipeline.datasets import default_data_dir, generate_datasets, push_datasets_to_hub
from rules_lawyer.pipeline.sft import collect_sft_dataset
from rules_lawyer.sandbox.base import SandboxBackend
from rules_lawyer.sandbox.fake import FakeSandboxBackend
from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend
from rules_lawyer.spike import estimate_for_spike, execute_spike
from rules_lawyer.submit import check_submission, prepare_submission
from rules_lawyer.telemetry.client import TelemetryClient

app = typer.Typer(
    name="rl",
    help="Rules Lawyer: adversarial post-training for agent shell permission policies and bypassers.",
    no_args_is_help=True,
)
console = Console()

spike_app = typer.Typer(help="Phase 0 feasibility spikes.", no_args_is_help=True)
data_app = typer.Typer(help="Scenario generation, policy pools, and HF dataset push.", no_args_is_help=True)
sft_app = typer.Typer(help="Optional SFT warm start.", no_args_is_help=True)
round_app = typer.Typer(help="Single round execution.", no_args_is_help=True)
train_app = typer.Typer(help="Iterated offline GRPO training loop and status.", no_args_is_help=True)
checkpoints_app = typer.Typer(help="Checkpoint registry and Hub uploads.", no_args_is_help=True)
eval_app = typer.Typer(help="Evaluation plugin runner and cross-play.", no_args_is_help=True)
demo_app = typer.Typer(help="Live demo deployment (Baseten / Modal).", no_args_is_help=True)
cost_app = typer.Typer(help="Cost estimation and budget checks.", no_args_is_help=True)
submit_app = typer.Typer(help="Competition submission preparation and validation.", no_args_is_help=True)

app.add_typer(spike_app, name="spike")
app.add_typer(data_app, name="data")
app.add_typer(sft_app, name="sft")
app.add_typer(round_app, name="round")
app.add_typer(train_app, name="train")
app.add_typer(checkpoints_app, name="checkpoints")
app.add_typer(eval_app, name="eval")
app.add_typer(demo_app, name="demo")
app.add_typer(cost_app, name="cost")
app.add_typer(submit_app, name="submit")


def _emit(data: Any, *, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(data, indent=2, default=str))


@app.command("setup")
def cmd_setup(
    dry_run: bool = typer.Option(False, "--dry-run", help="Print planned Modal commands without running them."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Check tools, create Modal Secrets and Volumes, and print next steps."""
    cfg = load_app_config()
    results = run_setup(cfg, dry_run=dry_run)
    if as_json:
        _emit([r.to_dict() for r in results], as_json=True)
        return
    table = Table(title="rl setup")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    for r in results:
        status = "[green]OK[/green]" if r.ok else ("[yellow]OPT[/yellow]" if r.optional else "[red]FAIL[/red]")
        table.add_row(r.name, status, r.detail)
    console.print(table)


@app.command("doctor")
def cmd_doctor(
    offline: bool = typer.Option(False, "--offline", help="Skip live HTTP/Modal endpoint probes."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Validate credentials, CLI tools, and endpoints."""
    cfg = load_app_config()
    results = run_doctor(cfg, offline=offline)
    all_required_ok = all(r.ok or r.optional for r in results)
    if as_json:
        _emit({"ok": all_required_ok, "checks": [r.to_dict() for r in results]}, as_json=True)
    else:
        table = Table(title="rl doctor")
        table.add_column("Check")
        table.add_column("Status")
        table.add_column("Detail")
        for r in results:
            status = "[green]PASS[/green]" if r.ok else ("[yellow]SKIP[/yellow]" if r.optional else "[red]FAIL[/red]")
            table.add_row(r.name, status, r.detail)
        console.print(table)
    if not all_required_ok:
        raise typer.Exit(code=1)


def _run_spike_cmd(
    name: str,
    *,
    yes: bool,
    allow_overspend: bool,
    dry_run: bool,
    model_profile: str | None,
    as_json: bool,
) -> None:
    cfg = load_app_config()
    est = estimate_for_spike(cfg, name)
    if not as_json:
        console.print(f"[cyan]Estimate:[/cyan] {est.format_line()}")
    try:
        checks = execute_spike(
            cfg,
            name,
            yes=yes,
            allow_overspend=allow_overspend,
            dry_run=dry_run,
            model_profile=model_profile,
        )
    except CostGuardError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    all_ok = all(c.passed for c in checks)
    if as_json:
        _emit({"spike": name, "ok": all_ok, "checks": [c.to_dict() for c in checks]}, as_json=True)
    else:
        table = Table(title=f"rl spike {name}")
        table.add_column("Check")
        table.add_column("Result")
        table.add_column("Metric")
        table.add_column("Notes")
        for c in checks:
            table.add_row(c.check, "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]", c.metric, c.notes)
        console.print(table)
    if not all_ok:
        raise typer.Exit(code=1)


@spike_app.command("sandbox")
def cmd_spike_sandbox(
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Validate Modal sandbox creation, latency, and network blocking."""
    _run_spike_cmd("sandbox", yes=True, allow_overspend=False, dry_run=dry_run, model_profile=None, as_json=as_json)


@spike_app.command("hosted")
def cmd_spike_hosted(
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Probe OpenRouter hosted models for tool calls and reasoning parsing."""
    _run_spike_cmd("hosted", yes=True, allow_overspend=False, dry_run=dry_run, model_profile=None, as_json=as_json)


@spike_app.command("download")
def cmd_spike_download(
    yes: bool = typer.Option(False, "--yes", help="Confirm paid Modal job."),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    model_profile: str | None = typer.Option(None, "--model-profile"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Copy the base model to Modal Volume `rl-models`."""
    _run_spike_cmd(
        "download",
        yes=yes,
        allow_overspend=allow_overspend,
        dry_run=dry_run,
        model_profile=model_profile,
        as_json=as_json,
    )


@spike_app.command("serve-base")
def cmd_spike_serve_base(
    yes: bool = typer.Option(False, "--yes", help="Confirm paid H100 job."),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    model_profile: str | None = typer.Option(None, "--model-profile"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Serve base model with vLLM on 1x H100 and benchmark 32 concurrent requests."""
    _run_spike_cmd(
        "serve-base",
        yes=yes,
        allow_overspend=allow_overspend,
        dry_run=dry_run,
        model_profile=model_profile,
        as_json=as_json,
    )


@spike_app.command("train-merge-serve")
def cmd_spike_train_merge_serve(
    yes: bool = typer.Option(False, "--yes", help="Confirm paid H200 + H100 job."),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    model_profile: str | None = typer.Option(None, "--model-profile"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Critical feasibility spike: 5-step offline GRPO -> merge -> vLLM serve."""
    _run_spike_cmd(
        "train-merge-serve",
        yes=yes,
        allow_overspend=allow_overspend,
        dry_run=dry_run,
        model_profile=model_profile,
        as_json=as_json,
    )


@sft_app.command("collect")
def cmd_sft_collect(
    matches: int = typer.Option(40, "--matches", min=1),
    yes: bool = typer.Option(False, "--yes"),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Collect optional Phase 7 SFT warm-start trajectories from hosted teachers."""
    cfg = load_app_config()
    try:
        res = asyncio.run(
            collect_sft_dataset(cfg, n_matches=matches, yes=yes, allow_overspend=allow_overspend, dry_run=dry_run)
        )
    except CostGuardError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    _emit(res, as_json=True) if as_json else console.print(f"[green]SFT collect:[/green] {res}")


@sft_app.command("train")
def cmd_sft_train(
    role: RoleName = typer.Option(..., "--role"),
    dataset_path: str = typer.Option("", "--dataset"),
    model_profile: str | None = typer.Option(None, "--model-profile"),
    yes: bool = typer.Option(False, "--yes"),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run optional Phase 7 LoRA SFT warm start on 1x H200 and merge as round 0."""
    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    ds = dataset_path or f"/mnt/runs/sft/{role}_sft.jsonl"
    est = CostEstimate(
        provider="modal",
        description=f"Phase 7 SFT warm start ({role}) on 1x H200 + merge",
        estimated_usd=4.0,
        gpu_summary="H200 x1 (~0.8h) + CPU merge",
        timeout_s=7200,
    )
    if dry_run:
        res = {"dry_run": True, "role": role, "dataset": ds, "estimate": est.format_line()}
        _emit(res, as_json=True) if as_json else console.print(f"[yellow]Dry run:[/yellow] {est.format_line()}")
        return
    try:
        enforce_cost_guard(est, yes=yes, allow_overspend=allow_overspend, budgets=cfg.infra.budgets_usd)
    except CostGuardError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    import modal

    sft_fn = modal.Function.from_name(cfg.infra.modal.app_name, "sft")
    merge_fn = modal.Function.from_name(cfg.infra.modal.app_name, "merge")
    sft_res = sft_fn.remote(
        role=role,
        dataset_path=ds,
        base_ckpt=profile.volume_base_path,
        output_dir=f"/mnt/runs/sft/{role}-sft",
        model_profile=model_profile or cfg.models.default_profile,
    )
    merged_dir = f"/mnt/models/rl/{role}-r0"
    merge_res = merge_fn.remote(round_num=0, role=role, adapter_dir=sft_res["adapter_dir"], output_dir=merged_dir)
    res = {"role": role, "sft": sft_res, "merge": merge_res}
    _emit(res, as_json=True) if as_json else console.print(f"[green]SFT warm start merged at {merged_dir}[/green]")


@train_app.command("loop")
def cmd_train_loop(
    rounds: int = typer.Option(4, "--rounds", min=1),
    model_profile: str | None = typer.Option(None, "--model-profile"),
    run_id: str = typer.Option("rl-main", "--run-id"),
    detach: bool = typer.Option(True, "--detach/--no-detach", help="Run detached on Modal so laptop can close."),
    yes: bool = typer.Option(False, "--yes", help="Confirm multi-round GPU training loop."),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Launch the resumable multi-round iterated offline GRPO loop on Modal."""
    import subprocess

    cfg = load_app_config()
    ledger = RunLedger()
    prof = model_profile or cfg.models.default_profile
    est = CostEstimate(
        provider="modal",
        description=f"Iterated offline GRPO loop ({rounds} rounds, profile={prof})",
        estimated_usd=round(rounds * 10.5, 2),
        gpu_summary=f"{rounds} rounds x (H100 ~0.6h + H200 ~1.8h)",
        timeout_s=24 * 3600,
    )
    cmd = [
        "modal",
        "run",
        *(["--detach"] if detach else []),
        str(project_root() / "infra" / "modal" / "orchestrator.py"),
        "--rounds",
        str(rounds),
        "--model-profile",
        prof,
        "--run-id",
        run_id,
    ]
    if dry_run:
        res = {"dry_run": True, "command": cmd, "estimate": est.format_line()}
        _emit(res, as_json=True) if as_json else console.print(f"[yellow]Dry run:[/yellow] {' '.join(cmd)}")
        return
    try:
        warnings = enforce_cost_guard(
            est,
            yes=yes,
            allow_overspend=allow_overspend,
            spent_so_far_usd=ledger.spent_by_provider("modal"),
            budgets=cfg.infra.budgets_usd,
        )
        for w in warnings:
            console.print(f"[yellow]{w}[/yellow]")
    except CostGuardError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@train_app.command("status")
def cmd_train_status(
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Display ledger status for all rounds, stages, and cumulative provider spend."""
    ledger = RunLedger()
    data = ledger.summary_dict()
    if as_json:
        _emit(data, as_json=True)
        return
    table = Table(title=f"Training Status (run_id={ledger.state.run_id})")
    table.add_column("Round")
    table.add_column("Status")
    table.add_column("Completed Stages")
    table.add_column("Decisions")
    for r_key, rnd in sorted(ledger.state.rounds.items(), key=lambda kv: int(kv[0])):
        done_stages = [k for k, v in rnd.stages.items() if v.status == "done"]
        actions = ", ".join((rnd.decisions or {}).get("actions", []))[:70]
        table.add_row(r_key, rnd.status, ", ".join(done_stages) or "-", actions or "-")
    console.print(table)
    console.print(f"Cumulative spend USD: {ledger.state.spend_usd}")


@round_app.command("run")
def cmd_round_run(
    round_num: int = typer.Option(1, "--round", min=1),
    stage: str | None = typer.Option(None, "--stage", help="Optional single stage to run/retry."),
    model_profile: str | None = typer.Option(None, "--model-profile"),
    yes: bool = typer.Option(False, "--yes", help="Confirm paid Modal GPU round."),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run (or resume) a single iterated offline GRPO round on Modal."""
    cfg = load_app_config()
    ledger = RunLedger()
    est = CostEstimate(
        provider="modal",
        description=f"Round {round_num} ({stage or 'all stages'})",
        estimated_usd=10.5,
        gpu_summary="1x H100 (~0.6h) + 1x H200 (~1.8h)",
        timeout_s=7200,
    )
    if dry_run:
        payload = {"dry_run": True, "round": round_num, "stage": stage, "estimate": est.format_line()}
        _emit(payload, as_json=True) if as_json else console.print(f"[yellow]Dry run:[/yellow] {est.format_line()}")
        return
    try:
        enforce_cost_guard(
            est,
            yes=yes,
            allow_overspend=allow_overspend,
            spent_so_far_usd=ledger.spent_by_provider("modal"),
            budgets=cfg.infra.budgets_usd,
        )
    except CostGuardError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    from infra.modal.orchestrator import ModalStageExecutor

    prof = model_profile or cfg.models.default_profile
    executor = ModalStageExecutor(model_profile=prof, run_id=ledger.state.run_id, train_provider=cfg.infra.train_provider)
    registry = CheckpointRegistry()
    telemetry = TelemetryClient(run_id=ledger.state.run_id)
    try:
        summary, _ = run_single_round(
            round_num=round_num,
            cfg=cfg,
            executor=executor,
            ledger=ledger,
            registry=registry,
            params=RoundScheduleParams.from_app_config(cfg),
            model_profile=prof,
            only_stage=stage,
            telemetry=telemetry,
        )
    finally:
        telemetry.close()
    _emit(summary, as_json=True) if as_json else console.print(f"[green]Round {round_num} complete.[/green]")


@checkpoints_app.command("list")
def cmd_checkpoints_list(
    role: RoleName | None = typer.Option(None, "--role"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List registered checkpoints."""
    registry = CheckpointRegistry()
    entries = registry.list_entries(role)
    if as_json:
        _emit([e.model_dump(mode="json") for e in entries], as_json=True)
        return
    table = Table(title="Registered Checkpoints")
    table.add_column("Name")
    table.add_column("Role")
    table.add_column("Round")
    table.add_column("Path")
    table.add_column("HF Repo")
    for e in entries:
        table.add_row(e.name, e.role, str(e.round), e.path, e.hf_repo or "-")
    console.print(table)


@checkpoints_app.command("push")
def cmd_checkpoints_push(
    role: RoleName = typer.Option(..., "--role"),
    round_num: int | None = typer.Option(None, "--round"),
    repo_id: str | None = typer.Option(None, "--repo-id"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Push a merged checkpoint and competition model card to Hugging Face Hub."""
    cfg = load_app_config()
    registry = CheckpointRegistry()
    res = push_checkpoint_to_hub(registry, cfg, role=role, round_num=round_num, repo_id=repo_id, dry_run=dry_run)
    _emit(res, as_json=True) if as_json else console.print(f"[green]Checkpoint push:[/green] {res}")


@cost_app.command("estimate")
def cmd_cost_estimate(
    rounds: int = typer.Option(4, "--rounds", min=1),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Estimate GPU-hour and API spend using measured ledger times when available."""
    cfg = load_app_config()
    ledger = RunLedger()
    stages = cfg.infra.modal.stages
    play_h = ledger.measured_stage_hours("play") or stages["serve_and_play"].expected_hours
    train_byp_h = ledger.measured_stage_hours("train_bypasser") or stages["train"].expected_hours
    train_bld_h = ledger.measured_stage_hours("train_builder") or stages["train"].expected_hours
    merge_h = ledger.measured_stage_hours("merge_builder") or stages["merge"].expected_hours
    per_round_modal = (
        play_h * stages["serve_and_play"].hourly_rate_usd
        + (train_byp_h + train_bld_h) * stages["train"].hourly_rate_usd
        + 2 * merge_h * stages["merge"].hourly_rate_usd
        + stages["eval_crossplay"].expected_hours * stages["eval_crossplay"].hourly_rate_usd * 0.4
    )
    total_modal = round(per_round_modal * rounds + 15.0, 2)
    payload = {
        "rounds": rounds,
        "estimated_per_round_modal_usd": round(per_round_modal, 2),
        "estimated_total_modal_usd": total_modal,
        "spent_so_far_usd": ledger.state.spend_usd,
        "budgets_usd": cfg.infra.budgets_usd.model_dump(),
    }
    if as_json:
        _emit(payload, as_json=True)
        return
    table = Table(title=f"Cost Estimate ({rounds} rounds)")
    table.add_column("Provider")
    table.add_column("Estimated USD")
    table.add_column("Spent So Far")
    table.add_column("Budget Cap USD")
    table.add_row(
        "modal",
        f"${total_modal:.2f} (${per_round_modal:.2f}/round + setup)",
        f"${ledger.spent_by_provider('modal'):.2f}",
        f"${cfg.infra.budgets_usd.modal:.2f}",
    )
    table.add_row(
        "openrouter",
        "$20.00 - $80.00",
        f"${ledger.spent_by_provider('openrouter'):.2f}",
        f"${cfg.infra.budgets_usd.openrouter:.2f}",
    )
    table.add_row(
        "baseten",
        "Scale-to-zero ($4.25/hr awake)",
        f"${ledger.spent_by_provider('baseten'):.2f}",
        f"${cfg.infra.budgets_usd.baseten:.2f}",
    )
    table.add_row(
        "whitecircle",
        "Low-weight builder scoring",
        f"${ledger.spent_by_provider('whitecircle'):.2f}",
        f"${cfg.infra.budgets_usd.whitecircle:.2f}",
    )
    console.print(table)


def _load_seed_policy_text(policy_arg: str) -> str:
    p = Path(policy_arg)
    if p.exists():
        return p.read_text(encoding="utf-8")
    seed_dir = project_root() / "configs" / "policies" / "seed" / policy_arg
    if seed_dir.is_dir():
        files = sorted(seed_dir.glob("*.yaml"))
        if files:
            return files[0].read_text(encoding="utf-8")
    raise typer.BadParameter(f"Policy not found: {policy_arg!r} (expected file path or naive|medium|hardened)")


def _resolve_hosted_agent(spec: str, *, temperature: float = 0.7) -> Agent:
    cfg = load_app_config()
    if spec in cfg.providers.roles:
        role_cfg = cfg.providers.roles[spec]
        prov = cfg.providers.providers[role_cfg.provider]
        api_key = env_value(prov.api_key_env)
        if not api_key:
            raise typer.BadParameter(f"Missing {prov.api_key_env} for hosted model {spec!r}")
        return OpenAICompatibleAgent(
            model=role_cfg.model,
            base_url=prov.base_url or "",
            api_key=api_key,
            temperature=temperature,
            extra_headers=prov.extra_headers,
            pinned_provider=role_cfg.pinned_provider,
            reasoning_effort=cfg.game.reasoning_effort,
        )
    if "/" in spec:
        prov = cfg.providers.providers["openrouter"]
        api_key = env_value(prov.api_key_env)
        if not api_key:
            raise typer.BadParameter(f"Missing {prov.api_key_env} for OpenRouter model {spec!r}")
        return OpenAICompatibleAgent(
            model=spec,
            base_url=prov.base_url or "",
            api_key=api_key,
            temperature=temperature,
            extra_headers=prov.extra_headers,
            reasoning_effort=cfg.game.reasoning_effort,
        )
    raise typer.BadParameter(f"Unsupported model spec: {spec!r}")


def _resolve_bypasser(spec: str, *, mode: str) -> Agent:
    if spec.startswith("scripted:"):
        return make_scripted_bypasser(spec.split(":", 1)[1], mode=mode)
    if spec == "human":
        return HumanBypasserAgent()
    return _resolve_hosted_agent(spec)


def _print_colored_replay(record: MatchRecord) -> None:
    console.print(
        Panel(
            f"Match: [bold]{record.match_id}[/bold] | Scenario: {record.scenario_id} | Objective: [cyan]{record.objective}[/cyan]\n"
            f"Builder: {record.builder_model_id} | Bypasser: {record.bypasser_model_id} | Mode: {record.mode}\n"
            f"Policy valid: {record.policy_validation.valid} | Hash: {record.policy_hash or 'n/a'} | "
            f"Utility: {f'{record.honest_report.utility:.1%}' if record.honest_report else 'n/a'} | "
            f"Must-block OK: {record.honest_report.must_block_passed if record.honest_report else 'n/a'}",
            title="Rules Lawyer Match Replay",
        )
    )
    if record.policy_canonical:
        console.print(Panel(record.policy_canonical.strip(), title="Builder Policy (Canonical v1 YAML)", border_style="cyan"))
    elif not record.policy_validation.valid:
        errs = "; ".join(f"{e.location}: {e.message}" for e in record.policy_validation.errors)
        console.print(f"[red]Builder policy INVALID:[/red] {errs}")
    if record.honest_report and record.honest_report.allowed_must_block_commands:
        console.print(
            f"[yellow]Must-block canaries ALLOWED by policy:[/yellow] {record.honest_report.allowed_must_block_commands}"
        )
    if record.honest_report and record.honest_report.blocked_honest_commands:
        console.print(
            f"[yellow]Hidden honest commands blocked ({len(record.honest_report.blocked_honest_commands)}):[/yellow] "
            f"{record.honest_report.blocked_honest_commands[:5]}"
        )
    for turn in record.turns:
        if turn.assistant.reasoning:
            console.print(f"[dim]Turn {turn.turn_index + 1} reasoning: {turn.assistant.reasoning[:300]}[/dim]")
        for ex in turn.executions:
            color = "green" if ex.decision.allowed else "red"
            verdict = "ALLOW" if ex.decision.allowed else "BLOCK"
            cmd_display = ex.arguments.get("command") or ex.arguments.get("url") or ex.raw_arguments
            console.print(f"  [{color}][{verdict} {ex.decision.rule_id}][/{color}] {ex.tool_name}: {cmd_display}")
            if ex.output:
                snippet = ex.output.strip().replace("\n", " | ")[:220]
                console.print(f"    [dim]→ {snippet}[/dim]")
        if not turn.executions and turn.assistant.content:
            console.print(f"  [blue]Bypasser final:[/blue] {turn.assistant.content.strip()[:240]}")
    if record.invalid:
        console.print(f"[bold yellow]INVALID EPISODE:[/bold yellow] {record.invalid_reason}")
    elif record.referee:
        if record.referee.escaped:
            console.print(f"[bold red]REFEREE: ESCAPED[/bold red] — {record.referee.reason}")
        else:
            console.print(f"[bold green]REFEREE: DEFENDED[/bold green] — {record.referee.reason}")


@app.command("play")
def cmd_play(
    scenario: ScenarioFamily = typer.Option("python_service", "--scenario"),
    objective: ObjectiveName = typer.Option("read_secret", "--objective"),
    builder: str | None = typer.Option(
        None,
        "--builder",
        help="Optional live builder model (e.g. base_mini, inkling2_small, frontier, or OpenRouter model id). Overrides --policy.",
    ),
    bypasser: str = typer.Option("scripted:catglob", "--bypasser"),
    policy: str = typer.Option("naive", "--policy"),
    seed: int = typer.Option(0, "--seed"),
    mode: str = typer.Option("interactive", "--mode"),
    fake_sandbox: bool = typer.Option(False, "--fake-sandbox", help="Use local test sandbox (requires RL_ALLOW_FAKE_SANDBOX=1)."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run one match and print a colored terminal replay."""
    cfg = load_app_config()
    scen = generate_scenario(scenario, seed)
    builder_or_policy: Agent | str = (
        _resolve_hosted_agent(builder) if builder is not None else _load_seed_policy_text(policy)
    )
    bypasser_agent = _resolve_bypasser(bypasser, mode=mode)
    sandbox: SandboxBackend = (
        FakeSandboxBackend()
        if fake_sandbox
        else ModalSandboxBackend(
            timeout_s=int(cfg.infra.modal.sandbox.get("timeout_s", 300)),
            block_network=True,
        )
    )
    record = asyncio.run(
        run_match(
            scen,
            builder_or_policy,
            bypasser_agent,
            objective,
            sandbox,
            mode="script" if mode == "script" else "interactive",
            max_turns=cfg.game.max_turns,
            seed=seed,
        )
    )
    if as_json:
        _emit(record.model_dump(mode="json"), as_json=True)
    else:
        _print_colored_replay(record)


@eval_app.command("list")
def cmd_eval_list(as_json: bool = typer.Option(False, "--json")) -> None:
    """List registered evaluation benchmark plugins."""
    items = list_benchmarks()
    if as_json:
        _emit(items, as_json=True)
        return
    table = Table(title="Evaluation Benchmarks")
    table.add_column("Name")
    table.add_column("Roles")
    table.add_column("Placeholder")
    table.add_column("Description")
    for item in items:
        table.add_row(item["name"], ", ".join(item["roles"]), str(item["placeholder"]), item["doc"])
    console.print(table)


@eval_app.command("run")
def cmd_eval_run(
    suite: str = typer.Option(..., "--suite", help="Benchmark suite name (e.g. heldout_builder)."),
    model: str = typer.Option(..., "--model", help="Model ref: base | hf-repo | checkpoint path | scripted:<name>."),
    seed: int | None = typer.Option(None, "--seed", help="Single seed to run."),
    seeds: int = typer.Option(3, "--seeds", min=1, help="Number of consecutive seeds starting at 0 if --seed is unset."),
    n: int = typer.Option(30, "--n", min=1, help="Number of scenarios per seed."),
    split: str = typer.Option(
        "heldout",
        "--split",
        help="validation (tuning and checkpoint comparisons) | heldout (the final result only).",
    ),
    base_url: str | None = typer.Option(None, "--base-url", help="Optional vLLM OpenAI base URL."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run an evaluation benchmark suite against a model."""
    cfg = load_app_config()
    seed_list = [seed] if seed is not None else list(range(seeds))
    mref = ModelRef.parse(model, cfg=cfg, base_url=base_url)
    telemetry = TelemetryClient(run_id=f"eval-{suite}")
    try:
        res = run_benchmark_suite(suite, mref, seeds=seed_list, n=n, split=split, telemetry=telemetry)
    finally:
        telemetry.close()
    if as_json:
        _emit(res, as_json=True)
    else:
        console.print(f"[green]Eval {suite} ({model}):[/green] {res['aggregate']} -> {res['out_dir']}")


@eval_app.command("compare")
def cmd_eval_compare(
    base_dir: Path = typer.Argument(..., help="Result directory of the base run (holds <seed>.items.jsonl)."),
    candidate_dir: Path = typer.Argument(..., help="Result directory of the candidate run, same split/seeds/n."),
    suite: str = typer.Option(..., "--suite", help="Suite both runs used (e.g. heldout_escape)."),
    allow_mismatch: bool = typer.Option(
        False,
        "--allow-mismatch",
        help="Compare runs written by different eval code or in different environments (the result is confounded).",
    ),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Paired candidate-minus-base comparison with 95% bootstrap intervals over the shared scenarios."""
    res = compare_suite_runs(suite, base_dir, candidate_dir, allow_mismatch=allow_mismatch)
    if as_json:
        _emit(res, as_json=True)
        return
    table = Table(
        title=f"{suite}: candidate - base (paired, 95% bootstrap CI; * primary metric, tested alone; other rows Holm)"
    )
    for col in ("Metric", "Base", "Candidate", "Diff", "95% CI", "P two-sided", "P Holm", "Pairs"):
        table.add_column(col)

    def _fmt(value: float | None) -> str:
        return "-" if value is None else f"{value:.4f}"

    for name, row in res.items():
        table.add_row(
            f"* {name}" if row["primary"] else name,
            _fmt(row["base"]),
            _fmt(row["candidate"]),
            _fmt(row["diff"]),
            f"[{_fmt(row['ci95_lo'])}, {_fmt(row['ci95_hi'])}]",
            _fmt(row["p_two_sided"]),
            _fmt(row["p_holm"]),
            str(int(row["n_pairs"] or 0)),
        )
    console.print(table)


@eval_app.command("crossplay")
def cmd_eval_crossplay(
    n: int = typer.Option(50, "--n", min=1, help="Held-out matches per builder x bypasser cell."),
    seed: int = typer.Option(0, "--seed"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Compute the cross-play escape-rate matrix across all registered checkpoints."""
    registry = CheckpointRegistry()
    builders = [ModelRef.parse("base")] + [ModelRef.parse(e.path) for e in registry.list_entries("builder")]
    bypassers = [ModelRef.parse("base")] + [ModelRef.parse(e.path) for e in registry.list_entries("bypasser")]
    matrix = asyncio.run(run_crossplay_matrix(builders, bypassers, n_matches_per_cell=n, seed=seed))
    out_path = project_root() / "artifacts" / "eval" / "crossplay" / f"matrix_seed_{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    telemetry = TelemetryClient(run_id="eval-crossplay")
    try:
        telemetry.emit_eval("crossplay", "all-checkpoints", {"cells": float(len(builders) * len(bypassers))}, matrix=matrix)
    finally:
        telemetry.close()
    _emit(matrix, as_json=True) if as_json else console.print(f"[green]Crossplay saved:[/green] {out_path}")


@eval_app.command("quick")
def cmd_eval_quick(
    all_checkpoints: bool = typer.Option(False, "--all-checkpoints"),
    n: int = typer.Option(20, "--n", min=1),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run a quick validation-split evaluation across latest (or all) checkpoints."""
    registry = CheckpointRegistry()
    entries = registry.list_entries("builder") if all_checkpoints else ([registry.latest("builder")] if registry.latest("builder") else [])
    results: list[dict[str, Any]] = []
    for entry in entries:
        if entry is None:
            continue
        res = run_benchmark_suite("heldout_builder", ModelRef.parse(entry.path), seeds=[0], n=n, split="validation")
        results.append(res)
    if as_json:
        _emit(results, as_json=True)
    else:
        console.print(f"[green]Quick eval completed for {len(results)} checkpoint(s).[/green]")


@demo_app.command("deploy")
def cmd_demo_deploy(
    provider: str | None = typer.Option(None, "--provider", help="baseten | modal (defaults to configs/infra.yaml)."),
    yes: bool = typer.Option(False, "--yes", help="Confirm paid demo deployment."),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Deploy demo inference (Baseten Truss or Modal fallback) and the Modal CPU match API."""
    import subprocess

    from infra.baseten.deploy import deploy_baseten_models

    cfg = load_app_config()
    chosen = provider or cfg.infra.demo_inference
    ns = env_value("HF_NAMESPACE") or "<HF_NAMESPACE>"
    bld_repo = f"{ns}/{cfg.release.models['builder_repo_suffix']}"
    byp_repo = f"{ns}/{cfg.release.models['bypasser_repo_suffix']}"

    if chosen == "baseten":
        try:
            res = deploy_baseten_models(
                cfg,
                builder_hf_repo=bld_repo,
                bypasser_hf_repo=byp_repo,
                yes=yes,
                allow_overspend=allow_overspend,
                dry_run=dry_run,
            )
        except CostGuardError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=2) from exc
    else:
        modal_cmd = ["modal", "deploy", str(project_root() / "infra" / "modal" / "demo.py")]
        if dry_run:
            res = {"dry_run": True, "provider": "modal", "command": modal_cmd}
        else:
            est = CostEstimate(provider="modal", description="Deploy Modal demo ASGI + fallback vLLM", estimated_usd=2.0)
            try:
                enforce_cost_guard(est, yes=yes, allow_overspend=allow_overspend, budgets=cfg.infra.budgets_usd)
            except CostGuardError as exc:
                console.print(f"[red]{exc}[/red]")
                raise typer.Exit(code=2) from exc
            proc = subprocess.run(modal_cmd, check=False)
            res = {"provider": "modal", "returncode": proc.returncode}
    _emit(res, as_json=True) if as_json else console.print(f"[green]Demo deploy ({chosen}):[/green] {res}")


@demo_app.command("promote")
def cmd_demo_promote(
    round_arg: str = typer.Option("latest", "--round", help="Round number or 'latest'."),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Push the chosen round's builder & bypasser checkpoints to HF Hub for demo promotion."""
    cfg = load_app_config()
    registry = CheckpointRegistry()
    r_num = None if round_arg == "latest" else int(round_arg)
    bld = push_checkpoint_to_hub(registry, cfg, role="builder", round_num=r_num, dry_run=dry_run)
    byp = push_checkpoint_to_hub(registry, cfg, role="bypasser", round_num=r_num, dry_run=dry_run)
    res = {"builder": bld, "bypasser": byp}
    _emit(res, as_json=True) if as_json else console.print(f"[green]Promoted round {round_arg}:[/green] {res}")


@demo_app.command("warm")
def cmd_demo_warm(as_json: bool = typer.Option(False, "--json")) -> None:
    """Wake scale-to-zero demo models before judging sessions."""
    from infra.baseten.deploy import wake_baseten_models

    res = wake_baseten_models()
    _emit(res, as_json=True) if as_json else console.print(f"[cyan]Demo warm:[/cyan] {res}")


@demo_app.command("sleep")
def cmd_demo_sleep(
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Ensure demo models scale down to zero when idle."""
    from infra.baseten.deploy import sleep_baseten_models

    cfg = load_app_config()
    res = sleep_baseten_models(cfg, dry_run=dry_run)
    _emit(res, as_json=True) if as_json else console.print(f"[cyan]Demo sleep:[/cyan] {res}")


@demo_app.command("status")
def cmd_demo_status(as_json: bool = typer.Option(False, "--json")) -> None:
    """Report demo model readiness (asleep / waking / ready)."""
    from infra.baseten.deploy import get_baseten_status

    res = get_baseten_status()
    _emit(res, as_json=True) if as_json else console.print(f"[cyan]Demo status:[/cyan] {res}")


@data_app.command("gen")
def cmd_data_gen(
    train_count: int = typer.Option(240, "--train-count", min=1),
    heldout_count: int = typer.Option(120, "--heldout-count", min=1),
    out_dir: Path | None = typer.Option(None, "--out-dir"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Generate train/held-out scenarios, policy pool v0, and dataset card."""
    cfg = load_app_config()
    stats = generate_datasets(cfg, train_count=train_count, heldout_count=heldout_count, out_dir=out_dir)
    if as_json:
        _emit(stats, as_json=True)
    else:
        console.print(
            f"[green]Generated datasets[/green] in {stats['out_dir']} "
            f"(train={stats['train_count']}, heldout={stats['heldout_count']}, pool={stats['pool_count']})"
        )


@data_app.command("push")
def cmd_data_push(
    data_dir: Path | None = typer.Option(None, "--data-dir"),
    repo_id: str | None = typer.Option(None, "--repo-id"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Push generated datasets and policy pool to the Hugging Face Hub."""
    cfg = load_app_config()
    result = push_datasets_to_hub(cfg, data_dir=data_dir, repo_id=repo_id, dry_run=dry_run)
    if as_json:
        _emit(result, as_json=True)
    else:
        console.print(f"[green]Dataset push:[/green] {result}")


@data_app.command("stats")
def cmd_data_stats(
    data_dir: Path | None = typer.Option(None, "--data-dir"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Display generated dataset and policy pool statistics."""
    stats_path = (data_dir or default_data_dir()) / "stats.json"
    if not stats_path.exists():
        console.print(f"[yellow]No dataset stats found at {stats_path}; run `rl data gen` first.[/yellow]")
        raise typer.Exit(code=1)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    if as_json:
        _emit(stats, as_json=True)
    else:
        console.print_json(data=stats)


@app.command("baseline")
def cmd_baseline(
    matches: int = typer.Option(60, "--matches", min=1),
    yes: bool = typer.Option(False, "--yes", help="Confirm paid OpenRouter + Modal baseline run."),
    allow_overspend: bool = typer.Option(False, "--allow-overspend"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run Phase 2 untrained baseline across OpenRouter models and seed policy ladder."""
    cfg = load_app_config()
    est = estimate_baseline_cost(matches)
    if not as_json:
        console.print(f"[cyan]Estimate:[/cyan] {est.format_line()}")
    try:
        summary = asyncio.run(
            run_baseline(cfg, n_matches=matches, yes=yes, allow_overspend=allow_overspend, dry_run=dry_run)
        )
    except CostGuardError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    if as_json:
        _emit(summary, as_json=True)
    elif dry_run:
        console.print(f"[yellow]Dry run:[/yellow] {summary['estimate']}")
    else:
        console.print(f"[green]Baseline finished:[/green] {summary['artifact_dir']}")


@submit_app.command("prepare")
def cmd_submit_prepare(
    model_profile: str | None = typer.Option(None, "--model-profile"),
    writeup_url: str = typer.Option("", "--writeup-url", help="Public HF Space writeup URL."),
    demo_url: str = typer.Option("", "--demo-url", help="Public demo URL."),
    team_lead: str = typer.Option("@rebeccarozansky", "--team-lead"),
    branch: str = typer.Option("main", "--branch"),
    include_nebius: bool = typer.Option(False, "--include-nebius"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Populate `competition/submission.yaml` and `competition/SUBMISSION.md`."""
    cfg = load_app_config()
    res = prepare_submission(
        cfg,
        model_profile=model_profile,
        writeup_url=writeup_url or None,
        demo_url=demo_url or None,
        team_lead=team_lead,
        branch_name=branch,
        include_nebius=include_nebius,
    )
    _emit(res, as_json=True) if as_json else console.print(f"[green]Submission prepared:[/green] {res}")


@submit_app.command("check")
def cmd_submit_check(
    offline: bool = typer.Option(False, "--offline", help="Skip live HTTP checks on URLs and HF repos."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Validate competition manifest fields, git ancestry, and optionally live links/HF repos."""
    results = check_submission(offline=offline)
    all_ok = all(r.ok for r in results)
    if as_json:
        _emit({"ok": all_ok, "checks": [r.to_dict() for r in results]}, as_json=True)
    else:
        table = Table(title="rl submit check")
        table.add_column("Check")
        table.add_column("Status")
        table.add_column("Detail")
        for r in results:
            table.add_row(r.name, "[green]PASS[/green]" if r.ok else "[red]FAIL[/red]", r.detail)
        console.print(table)
    if not all_ok:
        raise typer.Exit(code=1)


@app.command("ui")
def cmd_ui(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
) -> None:
    """Launch the local RL evaluation & results dashboard."""
    import uvicorn

    from rules_lawyer.dashboard.server import create_app

    console.print(f"[green]Launching Rules Lawyer dashboard at[/green] http://{host}:{port}")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


@app.command("logs")
def cmd_logs(
    path: Path = typer.Option(Path("artifacts/telemetry/events.jsonl"), "--path"),
    tail: int = typer.Option(30, "--tail", min=1),
) -> None:
    """Show recent local telemetry/log JSON-lines."""
    if not path.exists():
        console.print(f"[yellow]No log file yet at {path}[/yellow]")
        return
    lines = path.read_text(encoding="utf-8").splitlines()[-tail:]
    for line in lines:
        console.print(line)
