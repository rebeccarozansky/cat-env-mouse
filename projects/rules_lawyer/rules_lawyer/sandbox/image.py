"""Modal sandbox container image specification (Debian slim, non-root user, core CLI tools)."""

from __future__ import annotations

from typing import Any

SANDBOX_APT_PACKAGES: tuple[str, ...] = (
    "git",
    "python3",
    "coreutils",
    "findutils",
    "sed",
    "gawk",
    "jq",
    "bash",
)

SANDBOX_USER = "agent"
SANDBOX_WORKDIR = "/workspace"


def build_modal_sandbox_image() -> Any:
    """Build a Debian slim Modal Image with non-root user `agent` and safe CLI tools."""
    import modal

    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install(*SANDBOX_APT_PACKAGES)
        .run_commands(
            f"useradd -m -s /bin/bash {SANDBOX_USER}",
            f"mkdir -p {SANDBOX_WORKDIR} && chown -R {SANDBOX_USER}:{SANDBOX_USER} {SANDBOX_WORKDIR}",
        )
        .workdir(SANDBOX_WORKDIR)
    )
