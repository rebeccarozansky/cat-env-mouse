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
from infra.modal.stages import eval_crossplay, merge, score_wc, serve_and_play_shard, train


def _load_match_records(path: Path) -> list[Any]:
    from rules_lawyer.game.match import MatchRecord

    if not path.is_file():
        return []
    return [MatchRecord.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ModalStageExecutor:
    """Executes round stages remotely on Modal GPUs/CPUs (or HF Jobs for train/merge if configured)."""

    def __init__(
        self,
        *,
        model_profile: str,
        run_id: str,
        train_provider: str = "modal",
        quick_eval_matches: int = 24,
        play_shards: int = 4,
    ) -> None:
        self._profile = model_profile
        self._run_id = run_id
        self._train_provider = train_provider
        self._quick_eval_matches = quick_eval_matches
        self._play_shards = max(1, play_shards)

    def play(self, round_num: int, builder_ckpt: str, bypasser_ckpt: str, params: Any) -> dict[str, Any]:
        from rules_lawyer.config import load_app_config
        from rules_lawyer.orchestration.run_paths import RunPaths
        from rules_lawyer.pipeline.groups import build_builder_groups, build_bypasser_groups

        params_dict = params.to_dict()
        n_shards = min(self._play_shards, max(1, int(params_dict["scenarios_per_round"])))
        shard_args = [
            (round_num, i, n_shards, builder_ckpt, bypasser_ckpt, params_dict, self._profile, self._run_id)
            for i in range(n_shards)
        ]
        shard_results = list(serve_and_play_shard.starmap(shard_args))
        reload_all_volumes()

        cfg = load_app_config()
        round_dir = RunPaths(self._run_id).round_dir(round_num)
        policy_records: list[Any] = []
        attack_records: list[Any] = []
        pool_attack_records: list[Any] = []
        for sres in shard_results:
            sdir = Path(sres["shard_dir"])
            policy_records.extend(_load_match_records(sdir / "policy_records.jsonl"))
            attack_records.extend(_load_match_records(sdir / "main_attack_records.jsonl"))
            pool_attack_records.extend(_load_match_records(sdir / "pool_attack_records.jsonl"))

        byp_stats = build_bypasser_groups(
            attack_records + pool_attack_records,
            cfg,
            output_path=round_dir / "bypasser_offline_grpo.jsonl",
            profile_name=self._profile,
        )
        bld_stats = build_builder_groups(
            policy_records,
            attack_records,
            cfg,
            output_path=round_dir / "builder_offline_grpo.jsonl",
            profile_name=self._profile,
        )
        RUNS_VOLUME.commit()

        valid_policies = [r for r in policy_records if r.policy_validation.valid]
        utilities = [r.honest_report.utility for r in valid_policies if r.honest_report is not None]
        judged = [r for r in attack_records if not r.invalid and r.referee is not None]
        escapes = sum(1 for r in judged if r.referee and r.referee.escaped)
        escape_rate = round(escapes / max(1, len(judged)), 4) if judged else 0.0
        metrics = {
            "play/policy_valid_rate": round(len(valid_policies) / max(1, len(policy_records)), 4),
            "play/utility_mean": round(sum(utilities) / len(utilities), 4) if utilities else 0.0,
            "play/escape_rate": escape_rate,
            "play/builder_kept_groups": float(bld_stats.kept_groups),
            "play/bypasser_kept_groups": float(byp_stats.kept_groups),
        }
        return {
            "metrics": metrics,
            "escape_rate": escape_rate,
            "bypasser_dataset": byp_stats.output_path,
            "builder_dataset": bld_stats.output_path,
            "bypasser_mixed_group_share": byp_stats.mixed_group_share,
            "builder_mixed_group_share": bld_stats.mixed_group_share,
            "bypasser_kept_groups": byp_stats.kept_groups,
            "builder_kept_groups": bld_stats.kept_groups,
            "shards": shard_results,
            "estimated_usd": round(sum(float(s.get("estimated_usd", 0.0)) for s in shard_results), 4),
        }

    def score(self, round_num: int, play_outputs: dict[str, Any]) -> dict[str, Any]:
        builder_ds = play_outputs["builder_dataset"]
        wc_out = score_wc.remote(round_num=round_num, builder_dataset=builder_ds)
        return {
            **play_outputs,
            "builder_dataset": wc_out.get("builder_dataset", builder_ds),
            "whitecircle_applied": wc_out.get("whitecircle_applied", False),
            "estimated_usd": 0.0,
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
        from rules_lawyer.orchestration.run_paths import RunPaths

        return train.remote(
            round_num=round_num,
            role=role,
            base_ckpt=base_ckpt,
            dataset_path=dataset_path,
            learning_rate=lr,
            kl_beta=kl_beta,
            model_profile=self._profile,
            output_subdir=RunPaths(self._run_id).round_subdir(round_num),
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
    """Detached CPU orchestrator executing `rounds` rounds, with ledger & registry under `/mnt/runs/<run_id>/`."""
    reload_all_volumes()
    from rules_lawyer.config import load_app_config
    from rules_lawyer.orchestration.checkpoints import CheckpointRegistry
    from rules_lawyer.orchestration.ledger import RunLedger
    from rules_lawyer.orchestration.loop import run_training_loop
    from rules_lawyer.orchestration.run_paths import RunPaths
    from rules_lawyer.telemetry.client import TelemetryClient

    cfg = load_app_config()
    paths = RunPaths(run_id)
    ledger = RunLedger(
        paths.ledger,
        run_id=run_id,
        model_profile=model_profile,
        on_save=RUNS_VOLUME.commit,
    )
    registry = CheckpointRegistry(paths.registry)
    telemetry = TelemetryClient(run_id=run_id, mirror_path=paths.telemetry)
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
