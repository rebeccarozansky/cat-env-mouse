"""Detached CPU Modal orchestrator running multi-round offline GRPO loops so the laptop can close."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from infra.modal.common import (
    CORE_SECRETS,
    RUNS_VOLUME,
    VOLUME_MOUNTS,
    app,
    commit_all_volumes,
    halo_image,
    reload_all_volumes,
)
from infra.modal.stages import eval_crossplay, merge, score_wc, serve_and_play, train


class ModalStageExecutor:
    """Executes round stages remotely on Modal GPUs/CPUs (or HF Jobs for train/merge if configured)."""

    def __init__(
        self,
        *,
        model_profile: str,
        run_id: str,
        train_provider: str = "modal",
        quick_eval_matches: int = 24,
    ) -> None:
        self._profile = model_profile
        self._run_id = run_id
        self._train_provider = train_provider
        self._quick_eval_matches = quick_eval_matches

    def play(self, round_num: int, builder_ckpt: str, bypasser_ckpt: str, params: Any) -> dict[str, Any]:
        return serve_and_play.remote(
            round_num=round_num,
            builder_ckpt=builder_ckpt,
            bypasser_ckpt=bypasser_ckpt,
            params_dict=params.to_dict(),
            model_profile=self._profile,
            run_id=self._run_id,
        )

    def score(self, round_num: int, play_outputs: dict[str, Any]) -> dict[str, Any]:
        builder_ds = play_outputs["builder_dataset"]
        wc_out = score_wc.remote(round_num=round_num, builder_dataset=builder_ds)
        return {
            **play_outputs,
            "builder_dataset": wc_out.get("builder_dataset", builder_ds),
            "whitecircle_applied": wc_out.get("whitecircle_applied", False),
        }

    def train(
        self,
        round_num: int,
        role: str,
        base_ckpt: str,
        dataset_path: str,
        lr: float,
        kl_beta: float,
    ) -> dict[str, Any]:
        if self._train_provider == "hf_jobs":
            from infra.hf_jobs.runner import launch_hf_train_job

            return launch_hf_train_job(
                round_num=round_num,
                role=role,
                base_ckpt=base_ckpt,
                dataset_path=dataset_path,
                learning_rate=lr,
                kl_beta=kl_beta,
            )
        return train.remote(
            round_num=round_num,
            role=role,
            base_ckpt=base_ckpt,
            dataset_path=dataset_path,
            learning_rate=lr,
            kl_beta=kl_beta,
            model_profile=self._profile,
        )

    def merge(self, round_num: int, role: str, adapter_dir: str, output_dir: str) -> dict[str, Any]:
        if self._train_provider == "hf_jobs":
            from infra.hf_jobs.runner import launch_hf_merge_job

            return launch_hf_merge_job(round_num=round_num, role=role, adapter_dir=adapter_dir, output_dir=output_dir)
        return merge.remote(round_num=round_num, role=role, adapter_dir=adapter_dir, output_dir=output_dir)

    def quick_eval(
        self,
        round_num: int,
        builder_curr: str,
        bypasser_curr: str,
        builder_prev: str,
        bypasser_prev: str,
    ) -> dict[str, float]:
        return eval_crossplay.remote(
            round_num=round_num,
            builder_curr=builder_curr,
            bypasser_curr=bypasser_curr,
            builder_prev=builder_prev,
            bypasser_prev=bypasser_prev,
            n_matches=self._quick_eval_matches,
            model_profile=self._profile,
        )


@app.function(
    image=halo_image,
    cpu=2.0,
    memory=8192,
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=24 * 3600,
)
def run_training_loop_remote(
    rounds: int = 4,
    model_profile: str = "inkling2-mini",
    run_id: str = "rl-main",
    allow_overspend: bool = False,
) -> dict[str, Any]:
    """Detached CPU orchestrator executing `rounds` rounds and persisting ledger & registry to `/mnt/runs`."""
    reload_all_volumes()
    from rules_lawyer.config import load_app_config
    from rules_lawyer.orchestration.checkpoints import CheckpointRegistry
    from rules_lawyer.orchestration.ledger import RunLedger
    from rules_lawyer.orchestration.loop import run_training_loop
    from rules_lawyer.telemetry.client import TelemetryClient

    cfg = load_app_config()
    ledger = RunLedger(
        Path("/mnt/runs/ledger.json"),
        run_id=run_id,
        model_profile=model_profile,
        on_save=RUNS_VOLUME.commit,
    )
    registry = CheckpointRegistry(Path("/mnt/runs/registry.json"))
    telemetry = TelemetryClient(run_id=run_id, mirror_path=Path(f"/mnt/runs/telemetry_{run_id}.jsonl"))
    executor = ModalStageExecutor(
        model_profile=model_profile,
        run_id=run_id,
        train_provider=cfg.infra.train_provider,
        quick_eval_matches=cfg.loop.quick_eval_matches,
    )
    try:
        result = run_training_loop(
            cfg=cfg,
            rounds=rounds,
            executor=executor,
            ledger=ledger,
            registry=registry,
            model_profile=model_profile,
            allow_overspend=allow_overspend,
            telemetry=telemetry,
        )
    finally:
        telemetry.close()
        commit_all_volumes()
    return result


@app.local_entrypoint()
def main(rounds: int = 4, model_profile: str = "inkling2-mini", run_id: str = "rl-main") -> None:
    """Launchable with `modal run --detach infra/modal/orchestrator.py --rounds 4`."""
    res = run_training_loop_remote.remote(rounds=rounds, model_profile=model_profile, run_id=run_id)
    print(res)
