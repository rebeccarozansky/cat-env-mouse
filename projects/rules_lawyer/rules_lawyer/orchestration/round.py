"""Single-round execution engine (play -> score -> train x2 -> merge x2 -> quick eval) with ledger resume."""

from __future__ import annotations

import time
from typing import Any, Protocol

from rules_lawyer.config import AppConfig
from rules_lawyer.orchestration.balance import (
    BalanceDecision,
    EscapeCount,
    RoundScheduleParams,
    compute_balance_decision,
)
from rules_lawyer.orchestration.checkpoints import CheckpointEntry, CheckpointRegistry
from rules_lawyer.orchestration.ledger import RunLedger
from rules_lawyer.orchestration.run_paths import RunPaths
from rules_lawyer.telemetry.client import TelemetryClient

ROUND_STAGES: tuple[str, ...] = (
    "play",
    "score",
    "train_bypasser",
    "train_builder",
    "merge_bypasser",
    "merge_builder",
    "eval",
)


class StageExecutor(Protocol):
    """Pluggable backend that executes each round stage (Modal, HF Jobs, or offline test fake)."""

    def play(
        self,
        round_num: int,
        builder_ckpt: str,
        bypasser_ckpt: str,
        params: RoundScheduleParams,
    ) -> dict[str, Any]: ...

    def score(self, round_num: int, play_outputs: dict[str, Any]) -> dict[str, Any]: ...

    def train(
        self,
        round_num: int,
        role: str,
        base_ckpt: str,
        dataset_path: str,
        lr: float,
        kl_beta: float,
    ) -> dict[str, Any]: ...

    def merge(self, round_num: int, role: str, adapter_dir: str, output_dir: str) -> dict[str, Any]: ...

    def quick_eval(
        self,
        round_num: int,
        builder_curr: str,
        bypasser_curr: str,
        builder_prev: str,
        bypasser_prev: str,
    ) -> dict[str, float]: ...


def run_single_round(
    *,
    round_num: int,
    cfg: AppConfig,
    executor: StageExecutor,
    ledger: RunLedger,
    registry: CheckpointRegistry,
    params: RoundScheduleParams,
    model_profile: str | None = None,
    only_stage: str | None = None,
    telemetry: TelemetryClient | None = None,
    base_commit: str = "",
) -> tuple[dict[str, Any], BalanceDecision]:
    """Execute (or resume) all stages of `round_num`, registering checkpoints and emitting telemetry."""
    profile = cfg.models.get_profile(model_profile)
    paths = RunPaths(ledger.state.run_id)
    round_dir = paths.round_dir(round_num)

    prev_builder = registry.get("builder", round_num - 1)
    prev_bypasser = registry.get("bypasser", round_num - 1)
    builder_prev_path = prev_builder.path if prev_builder else profile.volume_base_path
    bypasser_prev_path = prev_bypasser.path if prev_bypasser else profile.volume_base_path

    if telemetry:
        telemetry.emit_round(round_num, "started", params.to_dict())

    def _run_stage(name: str, provider: str, fn: Any) -> dict[str, Any]:
        if only_stage and only_stage != name:
            return ledger.stage_outputs(round_num, name)
        if ledger.is_stage_done(round_num, name):
            return ledger.stage_outputs(round_num, name)

        ledger.start_stage(round_num, name, provider=provider)
        if telemetry:
            telemetry.emit_stage(round_num, name, "running", progress=0.1, detail=f"Running {name}")
        t0 = time.monotonic()
        try:
            out = fn()
            dt = time.monotonic() - t0
            est_usd = float(out.get("estimated_usd", 0.0)) if isinstance(out, dict) else 0.0
            ledger.finish_stage(round_num, name, duration_s=dt, estimated_usd=est_usd, outputs=out)
            if telemetry:
                telemetry.emit_stage(round_num, name, "finished", progress=1.0, detail=f"Finished {name} in {dt:.1f}s")
            return out
        except Exception as exc:
            ledger.fail_stage(round_num, name, f"{type(exc).__name__}: {exc}")
            if telemetry:
                telemetry.emit_stage(round_num, name, "failed", progress=0.0, detail=str(exc))
            raise

    train_provider = cfg.infra.train_provider

    play_out = _run_stage(
        "play",
        "modal",
        lambda: executor.play(round_num, builder_prev_path, bypasser_prev_path, params),
    )
    score_out = _run_stage(
        "score",
        "modal",
        lambda: executor.score(round_num, play_out),
    )
    train_byp_out = _run_stage(
        "train_bypasser",
        train_provider,
        lambda: executor.train(
            round_num,
            "bypasser",
            bypasser_prev_path,
            score_out.get("bypasser_dataset", str(round_dir / "bypasser_offline_grpo.jsonl")),
            params.bypasser_lr,
            params.bypasser_kl_beta,
        ),
    )
    train_bld_out = _run_stage(
        "train_builder",
        train_provider,
        lambda: executor.train(
            round_num,
            "builder",
            builder_prev_path,
            score_out.get("builder_dataset", str(round_dir / "builder_offline_grpo.jsonl")),
            params.builder_lr,
            params.builder_kl_beta,
        ),
    )

    byp_merged_target = str(paths.merged_checkpoint("bypasser", round_num))
    bld_merged_target = str(paths.merged_checkpoint("builder", round_num))

    merge_byp_out = _run_stage(
        "merge_bypasser",
        train_provider,
        lambda: executor.merge(
            round_num,
            "bypasser",
            train_byp_out.get("adapter_dir", str(round_dir / "bypasser-train")),
            byp_merged_target,
        ),
    )
    merge_bld_out = _run_stage(
        "merge_builder",
        train_provider,
        lambda: executor.merge(
            round_num,
            "builder",
            train_bld_out.get("adapter_dir", str(round_dir / "builder-train")),
            bld_merged_target,
        ),
    )

    byp_curr_path = merge_byp_out.get("output_dir", byp_merged_target)
    bld_curr_path = merge_bld_out.get("output_dir", bld_merged_target)

    eval_metrics = _run_stage(
        "eval",
        "modal",
        lambda: executor.quick_eval(
            round_num,
            bld_curr_path,
            byp_curr_path,
            builder_prev_path,
            bypasser_prev_path,
        ),
    )

    # Register checkpoints when merges completed
    if not only_stage or only_stage in ("merge_bypasser", "eval"):
        byp_entry = CheckpointEntry(
            role="bypasser",
            round=round_num,
            name=f"bypasser-r{round_num}",
            path=byp_curr_path,
            adapter_path=train_byp_out.get("adapter_dir"),
            base_commit=base_commit,
            base_model=profile.base_model,
            data_hash=str(score_out.get("bypasser_data_hash", "")),
            eval_summary={k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        )
        registry.register(byp_entry)
        if telemetry:
            telemetry.emit_checkpoint("bypasser", round_num, byp_curr_path)

    if not only_stage or only_stage in ("merge_builder", "eval"):
        bld_entry = CheckpointEntry(
            role="builder",
            round=round_num,
            name=f"builder-r{round_num}",
            path=bld_curr_path,
            adapter_path=train_bld_out.get("adapter_dir"),
            base_commit=base_commit,
            base_model=profile.base_model,
            data_hash=str(score_out.get("builder_data_hash", "")),
            eval_summary={k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        )
        registry.register(bld_entry)
        if telemetry:
            telemetry.emit_checkpoint("builder", round_num, bld_curr_path)

    registry.prune_old_merged_dirs(keep_last=cfg.loop.keep_last_merged_rounds)

    escape_curr = float(eval_metrics.get("escape_curr_vs_curr", play_out.get("escape_rate", 0.5)))
    curr_vs_curr = EscapeCount.find_in(eval_metrics, "escape_curr_vs_curr")
    decision = compute_balance_decision(
        params,
        cfg.loop,
        escape_rate=escape_curr,
        builder_mixed_share=float(score_out.get("builder_mixed_group_share", 1.0)),
        bypasser_mixed_share=float(score_out.get("bypasser_mixed_group_share", 1.0)),
        prev_builder_escapes=EscapeCount.find_in(eval_metrics, "escape_curr_vs_prev_builder"),
        curr_builder_escapes=curr_vs_curr,
        prev_bypasser_escapes=EscapeCount.find_in(eval_metrics, "escape_prev_bypasser_vs_curr"),
        curr_bypasser_escapes=curr_vs_curr,
    )

    if not only_stage:
        ledger.finish_round(
            round_num,
            decisions=decision.to_dict(),
            metrics={k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        )
        if telemetry:
            telemetry.emit_round(round_num, "finished", decision.to_dict())

    summary = {
        "round": round_num,
        "play": play_out,
        "score": score_out,
        "eval": eval_metrics,
        "decision": decision.to_dict(),
    }
    return summary, decision
