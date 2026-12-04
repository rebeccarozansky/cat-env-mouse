"""Backup Hugging Face Jobs launcher (`train` & `merge` on h200 flavor with Storage Bucket)."""

from __future__ import annotations

from typing import Any

from rules_lawyer.config import env_value, load_app_config


def launch_hf_train_job(
    *,
    round_num: int,
    role: str,
    base_ckpt: str,
    dataset_path: str,
    learning_rate: float = 1.0e-5,
    kl_beta: float = 0.05,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Submit a Halo offline GRPO training job to Hugging Face Jobs (`flavor=h200`)."""
    cfg = load_app_config()
    ns = env_value("HF_NAMESPACE") or "<HF_NAMESPACE>"
    bucket = f"{ns}/{cfg.infra.hf_jobs.bucket_name}"
    out_dir = f"/outputs/r{round_num}/{role}-train"
    command = [
        "halo",
        "launch",
        "grpo/offline",
        f"projects/rules_lawyer/configs/halo/offline_grpo_{role}.yaml",
        "--",
        f"--model_name_or_path={base_ckpt}",
        f"--output_dir={out_dir}",
        f"--learning_rate={learning_rate}",
        f"--kl_beta={kl_beta}",
        "--report_to=none",
    ]
    if dry_run:
        return {"dry_run": True, "flavor": cfg.infra.hf_jobs.flavor, "bucket": bucket, "command": command}

    hf_token = env_value("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN with job.write permission is required for HF Jobs.")
    from huggingface_hub import Volume, run_job

    job = run_job(
        image=cfg.models.get_profile().halo_image_hopper,
        command=command,
        flavor=cfg.infra.hf_jobs.flavor,
        timeout=cfg.infra.hf_jobs.timeout,
        name=f"rl-r{round_num}-{role}-train",
        env={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/outputs/hf",
            "RL_DATASET_PATH": dataset_path,
        },
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    return {"job_id": job.id, "url": job.url, "adapter_dir": out_dir}


def launch_hf_merge_job(
    *,
    round_num: int,
    role: str,
    adapter_dir: str,
    output_dir: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Submit a PEFT merge job to Hugging Face Jobs."""
    cfg = load_app_config()
    ns = env_value("HF_NAMESPACE") or "<HF_NAMESPACE>"
    bucket = f"{ns}/{cfg.infra.hf_jobs.bucket_name}"
    command = [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        adapter_dir,
        "--output_dir",
        output_dir,
    ]
    if dry_run:
        return {"dry_run": True, "bucket": bucket, "command": command, "output_dir": output_dir}

    hf_token = env_value("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN with job.write permission is required for HF Jobs.")
    from huggingface_hub import Volume, run_job

    job = run_job(
        image=cfg.models.get_profile().halo_image_hopper,
        command=command,
        flavor=cfg.infra.hf_jobs.flavor,
        timeout="1h",
        name=f"rl-r{round_num}-{role}-merge",
        env={"HF_HOME": "/outputs/hf"},
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    return {"job_id": job.id, "url": job.url, "output_dir": output_dir}
