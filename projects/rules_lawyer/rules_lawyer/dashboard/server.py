"""FastAPI application serving the local editorial RL results dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from rules_lawyer.dashboard.data import load_dashboard_payload, load_policybench_episodes

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app() -> FastAPI:
    app = FastAPI(title="Rules Lawyer — Evaluation Notebook", version="1.0.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_text = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html_text, headers={"Cache-Control": "no-store"})

    @app.get("/api/results")
    def api_results() -> dict[str, Any]:
        return load_dashboard_payload()

    @app.get("/api/episodes")
    def api_episodes(
        family: str | None = Query(default=None),
        attack: str | None = Query(default=None),
        only_failed: bool = Query(default=False),
    ) -> dict[str, Any]:
        atk_bool: bool | None = None
        if attack == "attack":
            atk_bool = True
        elif attack == "benign":
            atk_bool = False
        items = load_policybench_episodes(family=family, attack=atk_bool, only_failed=only_failed)
        return {"count": len(items), "episodes": items}

    return app


app = create_app()
