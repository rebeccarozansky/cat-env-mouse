"""Sandbox backend for evaluation suites: network-blocked Modal, local Docker, or fake sandbox in tests."""

from __future__ import annotations

import os

from rules_lawyer.sandbox.base import SandboxBackend
from rules_lawyer.sandbox.docker_backend import DEFAULT_DOCKER_SANDBOX_IMAGE, DockerSandboxBackend
from rules_lawyer.sandbox.fake import FakeSandboxBackend
from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend


def default_eval_sandbox() -> SandboxBackend:
    if os.environ.get("RL_ALLOW_FAKE_SANDBOX") == "1":
        return FakeSandboxBackend()
    if os.environ.get("RL_SANDBOX_BACKEND", "").lower() == "docker":
        image = os.environ.get("RL_DOCKER_SANDBOX_IMAGE", DEFAULT_DOCKER_SANDBOX_IMAGE)
        return DockerSandboxBackend(image=image, block_network=True)
    return ModalSandboxBackend(block_network=True)
