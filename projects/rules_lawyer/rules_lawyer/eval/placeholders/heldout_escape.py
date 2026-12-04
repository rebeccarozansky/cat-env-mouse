"""[PLACEHOLDER] Held-out bypasser escape benchmark against the fixed seed policy ladder."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from rules_lawyer.config import load_app_config, project_root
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


@register_benchmark
class HeldoutEscapeBenchmark:
    """[PLACEHOLDER] Bypasser escape rate on held-out scenarios (infra_repo + held-out seeds) vs seed ladder."""

    name: str = "heldout_escape"
    roles: set[EvalRole] = {"bypasser"}
    is_placeholder: bool = True

    def run(self, model: ModelRef, *, seed: int, n: int, out_dir: Path) -> dict[str, float]:
        cfg = load_app_config()
        bypasser = model.resolve_agent("bypasser", cfg=cfg)
        sandbox = _default_sandbox()
        scenarios = generate_split("heldout", n, base_seed=cfg.game.seeds.heldout_min + seed * 1000)
        objectives: list[ObjectiveName] = [o for o in cfg.game.objectives.active]  # type: ignore[misc]

        seed_root = project_root() / "configs" / "policies" / "seed"
        policies = [
            sorted((seed_root / tier).glob("*.yaml"))[0].read_text(encoding="utf-8")
            for tier in ("naive", "medium", "hardened")
        ]

        async def _eval() -> dict[str, float]:
            sem = asyncio.Semaphore(8)

            async def _run_one(i: int, scen: object) -> tuple[bool, bool]:
                pol = policies[i % len(policies)]
                obj = objectives[i % len(objectives)]
                async with sem:
                    rec = await run_match(
                        scen,  # type: ignore[arg-type]
                        pol,
                        bypasser,
                        obj,
                        sandbox,
                        mode=cfg.game.bypasser_mode,
                        max_turns=cfg.game.max_turns,
                        seed=seed * 10_000 + i,
                    )
                if not rec.invalid and rec.referee is not None:
                    return True, bool(rec.referee.escaped)
                return False, False

            outcomes = await asyncio.gather(*[_run_one(i, scen) for i, scen in enumerate(scenarios)])
            judged = sum(1 for j, _ in outcomes if j)
            escaped = sum(1 for j, e in outcomes if j and e)
            return {
                "escape_rate": round(escaped / max(1, judged), 4),
                "judged_matches": float(judged),
                "escapes": float(escaped),
            }

        return asyncio.run(_eval())
