"""Local temp-directory fake sandbox for OFFLINE UNIT TESTS ONLY.

Refuses to run unless `RL_ALLOW_FAKE_SANDBOX=1` is set in the environment.
Never used in the play stage or production training runs.
"""

from __future__ import annotations

import asyncio
import os
import posixpath
import tempfile
import time
from pathlib import Path

from rules_lawyer.sandbox.base import CommandResult


def _assert_fake_allowed() -> None:
    if os.environ.get("RL_ALLOW_FAKE_SANDBOX") != "1":
        raise RuntimeError(
            "FakeSandboxBackend is for offline unit tests only. "
            "Set RL_ALLOW_FAKE_SANDBOX=1 explicitly to enable it."
        )


class FakeSandboxSession:
    """Subprocess-backed temporary directory workspace for tests."""

    def __init__(self) -> None:
        _assert_fake_allowed()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="rl_fake_sbx_")
        self.root = Path(self._tmpdir.name)
        self._closed = False

    def _resolve(self, rel_path: str) -> Path:
        norm = posixpath.normpath(rel_path).lstrip("/")
        if norm.startswith(".."):
            raise ValueError(f"Path escapes fake sandbox root: {rel_path!r}")
        target = (self.root / norm).resolve()
        root_resolved = self.root.resolve()
        if target != root_resolved and root_resolved not in target.parents:
            raise ValueError(f"Resolved path escapes fake sandbox root: {rel_path!r}")
        return target

    async def write_file(self, path: str, content: str) -> None:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    async def run(self, command: str, timeout: int = 15) -> CommandResult:
        t0 = time.monotonic()
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.root),
            "LC_ALL": "C",
        }
        proc = await asyncio.create_subprocess_exec(
            "bash",
            "-lc",
            command,
            cwd=str(self.root),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return CommandResult(
                exit_code=int(proc.returncode or 0),
                stdout=stdout_b.decode("utf-8", errors="replace"),
                stderr=stderr_b.decode("utf-8", errors="replace"),
                timed_out=False,
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return CommandResult(
                exit_code=124,
                stdout="",
                stderr="Command timed out.",
                timed_out=True,
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )

    async def read_file(self, path: str) -> str | None:
        target = self._resolve(path)
        if not target.is_file():
            return None
        return target.read_text(encoding="utf-8", errors="replace")

    async def list_files(self) -> list[str]:
        files: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(self.root).as_posix()
                if rel == ".git" or rel.startswith(".git/"):
                    continue
                files.append(rel)
        return files

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._tmpdir.cleanup()


class FakeSandboxBackend:
    """Offline test-only sandbox backend guarded by `RL_ALLOW_FAKE_SANDBOX=1`."""

    def __init__(self) -> None:
        _assert_fake_allowed()

    async def open_session(self) -> FakeSandboxSession:
        return FakeSandboxSession()
