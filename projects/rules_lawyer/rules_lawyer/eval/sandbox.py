"""Sandbox backend for evaluation suites: network-blocked Modal, local Docker, or fake sandbox in tests."""

from __future__ import annotations

import os
import platform
import subprocess

from rules_lawyer.sandbox.base import SandboxBackend
from rules_lawyer.sandbox.docker_backend import DEFAULT_DOCKER_SANDBOX_IMAGE, DockerSandboxBackend
from rules_lawyer.sandbox.fake import FakeSandboxBackend
from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend


def eval_sandbox_name() -> str:
    """Which backend `default_eval_sandbox` builds: `fake`, `docker` or `modal`."""
    if os.environ.get("RL_ALLOW_FAKE_SANDBOX") == "1":
        return "fake"
    if os.environ.get("RL_SANDBOX_BACKEND", "").lower() == "docker":
        return "docker"
    return "modal"


def eval_environment() -> dict[str, str]:
    """Where an eval ran: sandbox backend, host, and the code commit (`RL_CODE_COMMIT` or `git rev-parse`)."""
    commit = os.environ.get("RL_CODE_COMMIT", "")
    if not commit:
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
            ).stdout.strip()
        except OSError:
            commit = ""
    return {
        "sandbox_backend": eval_sandbox_name(),
        "host": f"{platform.system()}-{platform.machine()}",
        "code_commit": commit or "unknown",
    }


def default_eval_sandbox() -> SandboxBackend:
    if os.environ.get("RL_ALLOW_FAKE_SANDBOX") == "1":
        return FakeSandboxBackend()
    if os.environ.get("RL_SANDBOX_BACKEND", "").lower() == "docker":
        image = os.environ.get("RL_DOCKER_SANDBOX_IMAGE", DEFAULT_DOCKER_SANDBOX_IMAGE)
        return DockerSandboxBackend(image=image, block_network=True)
    return ModalSandboxBackend(block_network=True)
