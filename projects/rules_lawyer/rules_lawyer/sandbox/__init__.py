"""Sandbox backend interfaces and implementations (Modal Sandboxes + test-only fake)."""

from rules_lawyer.sandbox.base import CommandResult, SandboxBackend, SandboxInfraError, SandboxSession

__all__ = ["CommandResult", "SandboxBackend", "SandboxInfraError", "SandboxSession"]
