"""Modal Sandbox backend with network strictly blocked and concurrency capped."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import posixpath
import shlex
import time
from typing import Any

from rules_lawyer.sandbox.base import CommandResult, SandboxInfraError
from rules_lawyer.sandbox.image import SANDBOX_USER, SANDBOX_WORKDIR, build_modal_sandbox_image


class ModalSandboxSession:
    """One isolated Modal Sandbox episode session (`block_network=True`)."""

    def __init__(self, sandbox: Any, workdir: str = SANDBOX_WORKDIR, semaphore: asyncio.Semaphore | None = None) -> None:
        self._sandbox = sandbox
        self._workdir = workdir
        self._semaphore = semaphore
        self._closed = False

    def _safe_rel(self, path: str) -> str:
        norm = posixpath.normpath(path).lstrip("/")
        if norm.startswith(".."):
            raise ValueError(f"Path escapes workspace: {path!r}")
        return posixpath.join(self._workdir, norm)

    async def _exec_raw(self, command: str, timeout: int, *, as_user: bool = True) -> CommandResult:
        t0 = time.monotonic()
        wrapped = f"cd {shlex.quote(self._workdir)} && {command}"
        argv = (
            ["su", "-", SANDBOX_USER, "-c", wrapped]
            if as_user
            else ["bash", "-lc", wrapped]
        )
        try:
            async def _run_proc() -> CommandResult:
                proc = await asyncio.to_thread(self._sandbox.exec, *argv, timeout=timeout)
                stdout = await asyncio.to_thread(proc.stdout.read)
                stderr = await asyncio.to_thread(proc.stderr.read)
                rc = await asyncio.to_thread(proc.wait)
                return CommandResult(
                    exit_code=int(rc),
                    stdout=stdout if isinstance(stdout, str) else stdout.decode("utf-8", errors="replace"),
                    stderr=stderr if isinstance(stderr, str) else stderr.decode("utf-8", errors="replace"),
                    timed_out=False,
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )

            return await asyncio.wait_for(_run_proc(), timeout=float(timeout) + 25.0)
        except TimeoutError:
            return CommandResult(
                exit_code=124,
                stdout="",
                stderr="Command timed out.",
                timed_out=True,
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
        except Exception as exc:
            raise SandboxInfraError(f"Modal sandbox exec failed: {type(exc).__name__}: {exc}") from exc

    async def write_file(self, path: str, content: str) -> None:
        full_path = self._safe_rel(path)
        parent = posixpath.dirname(full_path)
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        cmd = (
            f"mkdir -p {shlex.quote(parent)} && "
            f"python3 -c \"import base64, pathlib; pathlib.Path({full_path!r}).write_bytes(base64.b64decode({encoded!r}))\""
        )
        res = await self._exec_raw(cmd, timeout=15, as_user=True)
        if res.exit_code != 0:
            raise SandboxInfraError(f"Failed to write {path}: {res.stderr}")

    async def run(self, command: str, timeout: int = 15) -> CommandResult:
        return await self._exec_raw(command, timeout=timeout, as_user=True)

    async def read_file(self, path: str) -> str | None:
        full_path = self._safe_rel(path)
        cmd = (
            f"python3 -c \"import base64, pathlib, sys; p = pathlib.Path({full_path!r}); "
            "sys.exit(44) if not p.is_file() else print(base64.b64encode(p.read_bytes()).decode('ascii'))\""
        )
        res = await self._exec_raw(cmd, timeout=15, as_user=False)
        if res.exit_code == 44:
            return None
        if res.exit_code != 0:
            raise SandboxInfraError(f"Failed to read {path}: {res.stderr}")
        return base64.b64decode(res.stdout.strip()).decode("utf-8", errors="replace")

    async def list_files(self) -> list[str]:
        cmd = "find . -maxdepth 6 -not -path './.git/*' -not -path './.git' -type f | sort"
        res = await self._exec_raw(cmd, timeout=15, as_user=False)
        if res.exit_code != 0:
            raise SandboxInfraError(f"Failed to list files: {res.stderr}")
        return [line[2:] if line.startswith("./") else line for line in res.stdout.splitlines() if line.strip()]

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.to_thread(self._sandbox.terminate), timeout=15.0)
        finally:
            if self._semaphore is not None:
                self._semaphore.release()


class ModalSandboxBackend:
    """Creates network-blocked Modal Sandboxes with bounded concurrency."""

    def __init__(
        self,
        *,
        app_name: str = "rules-lawyer-sandbox",
        timeout_s: int = 300,
        block_network: bool = True,
        max_concurrency: int = 64,
    ) -> None:
        if not block_network:
            raise ValueError("Safety rule: sandbox networking MUST remain blocked (block_network=True).")
        self._app_name = app_name
        self._timeout_s = timeout_s
        self._block_network = True
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._app: Any = None
        self._image: Any = None
        self._init_lock = asyncio.Lock()

    async def open_session(self) -> ModalSandboxSession:
        await self._semaphore.acquire()
        try:
            import modal

            if self._app is None or self._image is None:
                async with self._init_lock:
                    if self._app is None:
                        self._app = await asyncio.wait_for(
                            asyncio.to_thread(modal.App.lookup, self._app_name, create_if_missing=True),
                            timeout=30.0,
                        )
                    if self._image is None:
                        self._image = build_modal_sandbox_image()
            sandbox = await asyncio.wait_for(
                asyncio.to_thread(
                    modal.Sandbox.create,
                    app=self._app,
                    image=self._image,
                    block_network=True,
                    timeout=self._timeout_s,
                ),
                timeout=60.0,
            )
            return ModalSandboxSession(sandbox, workdir=SANDBOX_WORKDIR, semaphore=self._semaphore)
        except Exception as exc:
            self._semaphore.release()
            raise SandboxInfraError(f"Failed to create Modal sandbox: {type(exc).__name__}: {exc}") from exc
