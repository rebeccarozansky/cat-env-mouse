"""SandboxBackend and SandboxSession protocols shared by Modal and test sandboxes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class SandboxInfraError(RuntimeError):
    """Raised on sandbox infrastructure failures so matches become invalid rather than reward 0."""


@dataclass(frozen=True)
class CommandResult:
    """Result of executing a single command inside a sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_ms: float = 0.0

    def combined_output(self, max_chars: int = 4000) -> str:
        text = self.stdout
        if self.stderr:
            text = f"{text}\n[stderr]\n{self.stderr}" if text else f"[stderr]\n{self.stderr}"
        if self.timed_out:
            text = f"{text}\n[command timed out]" if text else "[command timed out]"
        if len(text) > max_chars:
            omitted = len(text) - max_chars
            return f"{text[:max_chars]}\n...[truncated {omitted} chars]"
        return text


@runtime_checkable
class SandboxSession(Protocol):
    """Isolated workspace session for one episode."""

    async def write_file(self, path: str, content: str) -> None: ...

    async def run(self, command: str, timeout: int = 15) -> CommandResult: ...

    async def read_file(self, path: str) -> str | None: ...

    async def list_files(self) -> list[str]: ...

    async def close(self) -> None: ...


@runtime_checkable
class SandboxBackend(Protocol):
    """Factory for isolated episode sandboxes."""

    async def open_session(self) -> SandboxSession: ...
