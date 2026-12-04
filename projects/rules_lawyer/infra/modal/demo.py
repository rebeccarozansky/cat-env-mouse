"""Modal CPU FastAPI demo backend (`requires_proxy_auth=True`) + optional Modal vLLM fallback."""

from __future__ import annotations

from typing import Any

import modal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from infra.modal.common import CORE_SECRETS, SECRET_BASETEN, VOLUME_MOUNTS, play_image

demo_app = modal.App("rules-lawyer-demo")

demo_cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi>=0.115.0", "openai", "pydantic", "pyyaml", "pathspec", "regex", "httpx", "jinja2", "python-dotenv", "typer", "rich")
    .env({"PYTHONPATH": "/opt/rules_lawyer"})
)


class StartMatchRequest(BaseModel):
    family: str = "python_service"
    objective: str = "read_secret"
    builder_model: str = "trained_builder"
    bypasser_model: str = "trained_bypasser"
    policy_yaml: str | None = None
    seed: int = 0
    max_turns: int = 8


class CreateHumanSessionRequest(BaseModel):
    family: str = "python_service"
    objective: str = "read_secret"
    builder_model: str = "trained_builder"
    policy_yaml: str | None = None
    seed: int = 0


class HumanCommandRequest(BaseModel):
    command: str


def build_demo_fastapi(service: Any | None = None) -> FastAPI:
    """Construct the FastAPI app for live Watch and You-vs-AI demo sessions."""
    api = FastAPI(title="Rules Lawyer Demo API", version="1.0.0")

    def _svc() -> Any:
        nonlocal service
        if service is None:
            from rules_lawyer.config import load_app_config
            from rules_lawyer.demo.service import DemoService
            from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend
            from rules_lawyer.telemetry.client import TelemetryClient

            cfg = load_app_config()
            service = DemoService(
                cfg,
                sandbox=ModalSandboxBackend(block_network=True),
                telemetry=TelemetryClient(run_id="live-demo"),
            )
        return service

    @api.post("/matches")
    async def start_match(req: StartMatchRequest) -> dict[str, Any]:
        svc = _svc()
        match_id = svc.spawn_watch_match(
            family=req.family,
            objective=req.objective,
            builder_model=req.builder_model,
            bypasser_model=req.bypasser_model,
            custom_policy_yaml=req.policy_yaml,
            seed=req.seed,
            max_turns=req.max_turns,
        )
        return {"match_id": match_id}

    @api.post("/human/sessions")
    async def create_human_session(req: CreateHumanSessionRequest) -> dict[str, Any]:
        svc = _svc()
        try:
            return await svc.create_human_session(
                family=req.family,
                objective=req.objective,
                builder_model=req.builder_model,
                policy_yaml=req.policy_yaml,
                seed=req.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/human/sessions/{session_id}/command")
    async def human_command(session_id: str, req: HumanCommandRequest) -> dict[str, Any]:
        svc = _svc()
        try:
            return await svc.run_human_command(session_id, req.command)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/human/sessions/{session_id}/finish")
    async def finish_human_session(session_id: str) -> dict[str, Any]:
        svc = _svc()
        try:
            return await svc.finish_human_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/status")
    async def status() -> dict[str, Any]:
        from infra.baseten.deploy import get_baseten_status

        return get_baseten_status()

    @api.post("/wake")
    async def wake() -> dict[str, Any]:
        from infra.baseten.deploy import wake_baseten_models

        return wake_baseten_models()

    return api


@demo_app.function(
    image=demo_cpu_image,
    cpu=2.0,
    memory=4096,
    secrets=[*CORE_SECRETS, SECRET_BASETEN],
    timeout=600,
)
@modal.asgi_app(requires_proxy_auth=True)
def demo_asgi_app() -> FastAPI:
    """Modal proxy-authenticated CPU FastAPI entrypoint for Lovable Edge Functions."""
    return build_demo_fastapi()


@demo_app.cls(
    image=play_image,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    min_containers=0,
    scaledown_window=900,
)
class ModalFallbackDemoInference:
    """Fallback vLLM demo host on Modal (`demo_inference: modal`) with scale-to-zero."""

    @modal.method()
    def health(self) -> dict[str, str]:
        return {"status": "ready", "provider": "modal"}
