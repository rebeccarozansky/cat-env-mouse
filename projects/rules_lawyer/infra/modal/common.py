"""Shared Modal App, Volumes v2, Secrets, and container images (vLLM play + patched Halo train)."""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "rules-lawyer"
app = modal.App(APP_NAME)

# Volumes v2 mounted at identical paths in every stage (Section 8.1)
MODELS_VOLUME = modal.Volume.from_name("rl-models", create_if_missing=True, version=2)
RUNS_VOLUME = modal.Volume.from_name("rl-runs", create_if_missing=True, version=2)
HF_CACHE_VOLUME = modal.Volume.from_name("rl-hf-cache", create_if_missing=True, version=2)

VOLUME_MOUNTS: dict[str, modal.Volume] = {
    "/mnt/models": MODELS_VOLUME,
    "/mnt/runs": RUNS_VOLUME,
    "/mnt/hf": HF_CACHE_VOLUME,
}

# Modal Secrets created from `.env` by `rl setup`
SECRET_HF = modal.Secret.from_name("rl-hf")
SECRET_OPENROUTER = modal.Secret.from_name("rl-openrouter")
SECRET_BASETEN = modal.Secret.from_name("rl-baseten")
SECRET_WHITECIRCLE = modal.Secret.from_name("rl-whitecircle")
SECRET_INGEST = modal.Secret.from_name("rl-ingest")

CORE_SECRETS = [SECRET_HF, SECRET_OPENROUTER, SECRET_WHITECIRCLE, SECRET_INGEST]

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _PROJECT_ROOT.parents[1]

VLLM_PLAY_IMAGE_TAG = os.environ.get("RL_VLLM_IMAGE", "vllm/vllm-openai:nightly")
HALO_HOPPER_IMAGE_TAG = os.environ.get("RL_HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")

# Play image: vLLM nightly + modal client (fixes sitecustomize on Image Builder 2025.06) + rules_lawyer
play_image = (
    modal.Image.from_registry(VLLM_PLAY_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' "
        "openai pydantic pyyaml pathspec regex httpx rich typer jinja2 python-dotenv"
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/hf",
            "HF_DATASETS_CACHE": "/mnt/hf/datasets",
            "PYTHONPATH": "/opt/rules_lawyer",
        }
    )
    .add_local_dir(str(_PROJECT_ROOT), remote_path="/opt/rules_lawyer")
)

# Halo training image: Hopper 1.3.0 with our fork's halo/ and scripts/ overlaid onto /workspace
# so our offline-GRPO assistant-only masking patch (Section 7.3) is active inside Modal containers.
halo_image = (
    modal.Image.from_registry(HALO_HOPPER_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' "
        "openai pydantic pyyaml pathspec regex httpx rich typer jinja2 python-dotenv"
    )
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace:/opt/rules_lawyer",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/hf",
            "HF_DATASETS_CACHE": "/mnt/hf/datasets",
            "TMPDIR": "/mnt/runs/tmp",
            "HALO_DATA_ROOT": "/mnt/runs",
        }
    )
    .add_local_dir(str(_REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(_REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(str(_PROJECT_ROOT), remote_path="/opt/rules_lawyer")
)


def reload_all_volumes() -> None:
    """Reload Modal Volumes before reading outputs written by another container."""
    MODELS_VOLUME.reload()
    RUNS_VOLUME.reload()
    HF_CACHE_VOLUME.reload()


def commit_all_volumes() -> None:
    """Commit Modal Volumes after writing artifacts needed by downstream stages."""
    MODELS_VOLUME.commit()
    RUNS_VOLUME.commit()
    HF_CACHE_VOLUME.commit()
