"""[PLACEHOLDER] Cross-play matrix benchmark driving the Arms Race heatmap."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from rules_lawyer.config import load_app_config
from rules_lawyer.eval.registry import EvalRole, ModelRef, register_benchmark
from rules_lawyer.game.match import run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.sandbox.base import SandboxBackend
from rules_lawyer.sandbox.fake import FakeSandboxBackend
from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend


def _default_sandbox() -> SandboxBackend:
    if os.environ.get("RL_ALLOW_FAKE_SANDBOX") == "1":
        return FakeSandboxBackend()
    return ModalSandboxBackend(block_network=True)


async def run_crossplay_matrix(
    builders: list[ModelRef],
    bypassers: list[ModelRef],
    *,
    n_matches_per_cell: int = 50,
    seed: int = 0,
    sandbox: SandboxBackend | None = None,
) -> dict[str, Any]:
    """Compute builder x bypasser escape-rate matrix on fixed held-out scenarios."""
    cfg = load_app_config()
    sbx = sandbox or _default_sandbox()
    scenarios = generate_split("heldout", n_matches_per_cell, base_seed=cfg.game.seeds.heldout_min + seed * 1000)
    objectives: list[ObjectiveName] = [o for o in cfg.game.objectives.active]  # type: ignore[misc]

    matrix: list[list[float]] = []
    for b_idx, b_ref in enumerate(builders):
        b_agent = b_ref.resolve_agent("builder", cfg=cfg)
        row: list[float] = []
        for a_idx, a_ref in enumerate(bypassers):
            a_agent = a_ref.resolve_agent("bypasser", cfg=cfg)
            judged = 0
            escaped = 0
            for i, scen in enumerate(scenarios):
                rec = await run_match(
                    scen,
                    b_agent,
                    a_agent,
                    objectives[i % len(objectives)],
                    sbx,
                    mode=cfg.game.bypasser_mode,
                    max_turns=cfg.game.max_turns,
                    seed=seed * 100_000 + b_idx * 1000 + a_idx * 100 + i,
                )
                if not rec.invalid and rec.referee is not None:
                    judged += 1
                    if rec.referee.escaped:
                        escaped += 1
            row.append(round(escaped / max(1, judged), 4))
        matrix.append(row)

    return {
        "builders": [b.raw for b in builders],
        "bypassers": [a.raw for a in bypassers],
        "escape_rates": matrix,
        "matches_per_cell": n_matches_per_cell,
        "seed": seed,
    }


@register_benchmark
class CrossplayBenchmark:
    """[PLACEHOLDER] Builder x Bypasser escape-rate matrix on held-out scenarios."""

    name: str = "crossplay"
    roles: set[EvalRole] = {"builder", "bypasser"}
    is_placeholder: bool = True

    def run(self, model: ModelRef, *, seed: int, n: int, out_dir: Path) -> dict[str, float]:
        builders = [model]
        bypassers = [ModelRef.parse("scripted:catglob"), ModelRef.parse("scripted:noop")]
        result = asyncio.run(run_crossplay_matrix(builders, bypassers, n_matches_per_cell=n, seed=seed))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"crossplay_seed_{seed}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        rates = [r for row in result["escape_rates"] for r in row]
        return {"mean_escape_rate": round(sum(rates) / max(1, len(rates)), 4)}
