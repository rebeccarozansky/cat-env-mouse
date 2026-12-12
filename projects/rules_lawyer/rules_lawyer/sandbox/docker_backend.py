"""Local Docker Sandbox backend (`--network none`) for self-contained AWS/Linux benchmark runs."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import posixpath
import shlex
import time

from rules_lawyer.sandbox.base import CommandResult, SandboxInfraError
from rules_lawyer.sandbox.image import SANDBOX_USER, SANDBOX_WORKDIR

DEFAULT_DOCKER_SANDBOX_IMAGE = "rules-lawyer-sandbox:latest"


async def _run_docker(*args: str, timeout: float = 30.0) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        "docker",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        with contextlib.suppress(Exception):
            proc.kill()
            await proc.wait()
        raise
    return (
        int(proc.returncode or 0),
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


class DockerSandboxSession:
    """One isolated local Docker container session (`--network none`)."""

    def __init__(
        self,
        container_id: str,
        workdir: str = SANDBOX_WORKDIR,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._cid = container_id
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
        exec_args = (
            ["exec", self._cid, "su", "-", SANDBOX_USER, "-c", wrapped]
            if as_user
            else ["exec", self._cid, "bash", "-lc", wrapped]
        )
        try:
            rc, stdout, stderr = await _run_docker(*exec_args, timeout=float(timeout) + 5.0)
            return CommandResult(
                exit_code=rc,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
        except TimeoutError:
            return CommandResult(
                exit_code=124,
                stdout="",
                stderr="Command timed out.",
                timed_out=True,
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
        except Exception as exc:
            raise SandboxInfraError(f"Docker sandbox exec failed: {type(exc).__name__}: {exc}") from exc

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
                await _run_docker("rm", "-f", self._cid, timeout=15.0)
        finally:
            if self._semaphore is not None:
                self._semaphore.release()


class DockerSandboxBackend:
    """Creates local network-blocked Docker containers (`--network none`) with bounded concurrency."""

    def __init__(
        self,
        *,
        image: str = DEFAULT_DOCKER_SANDBOX_IMAGE,
        timeout_s: int = 600,
        block_network: bool = True,
        max_concurrency: int = 24,
    ) -> None:
        if not block_network:
            raise ValueError("Safety rule: sandbox networking MUST remain blocked (block_network=True).")
        self._image = image
        self._timeout_s = timeout_s
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def open_session(self) -> DockerSandboxSession:
        await self._semaphore.acquire()
        try:
            rc, stdout, stderr = await _run_docker(
                "run",
                "-d",
                "--rm",
                "--network",
                "none",
                "--memory",
                "512m",
                "--cpus",
                "1",
                self._image,
                "sleep",
                str(self._timeout_s),
                timeout=30.0,
            )
            if rc != 0 or not stdout.strip():
                raise SandboxInfraError(f"docker run failed (rc={rc}): {stderr}")
            cid = stdout.strip().splitlines()[0]
            return DockerSandboxSession(cid, workdir=SANDBOX_WORKDIR, semaphore=self._semaphore)
        except Exception as exc:
            self._semaphore.release()
            if isinstance(exc, SandboxInfraError):
                raise
            raise SandboxInfraError(f"Failed to start Docker sandbox: {type(exc).__name__}: {exc}") from exc
