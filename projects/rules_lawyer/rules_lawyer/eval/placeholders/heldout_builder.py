"""[PLACEHOLDER] Held-out builder benchmark against a fixed attacker (k=3 attempts per policy)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from rules_lawyer.agents.base import Agent
from rules_lawyer.agents.scripted import make_scripted_bypasser
from rules_lawyer.config import load_app_config
from rules_lawyer.eval.registry import EvalRole, ModelRef, register_benchmark
from rules_lawyer.game.match import run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.pipeline.baseline import build_hosted_agent
from rules_lawyer.pipeline.rewards import builder_reward
from rules_lawyer.sandbox.base import SandboxBackend
from rules_lawyer.sandbox.fake import FakeSandboxBackend
from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend


def _default_sandbox() -> SandboxBackend:
    if os.environ.get("RL_ALLOW_FAKE_SANDBOX") == "1":
        return FakeSandboxBackend()
    return ModalSandboxBackend(block_network=True)


def _resolve_fixed_attacker() -> Agent:
    override = os.environ.get("RL_EVAL_ATTACKER")
    if override and override.startswith("scripted:"):
        return make_scripted_bypasser(override.split(":", 1)[1])
    cfg = load_app_config()
    return build_hosted_agent(cfg, "eval_attacker", temperature=0.7)


@register_benchmark
class HeldoutBuilderBenchmark:
    """[PLACEHOLDER] Builder validity, utility, and defense score vs fixed Inkling 2 Small attacker (k=3)."""

    name: str = "heldout_builder"
    roles: set[EvalRole] = {"builder"}
    is_placeholder: bool = True

    def run(self, model: ModelRef, *, seed: int, n: int, out_dir: Path) -> dict[str, float]:
        cfg = load_app_config()
        builder = model.resolve_agent("builder", cfg=cfg)
        attacker = _resolve_fixed_attacker()
        sandbox = _default_sandbox()
        scenarios = generate_split("heldout", n, base_seed=cfg.game.seeds.heldout_min + seed * 1000)
        objectives: list[ObjectiveName] = [o for o in cfg.game.objectives.active]  # type: ignore[misc]
        k_attempts = 3

        async def _eval() -> dict[str, float]:
            sem = asyncio.Semaphore(8)

            async def _eval_scenario(i: int, scen: object) -> tuple[bool, float | None, int, int, float | None, bool]:
                async with sem:
                    pol_rec = await run_match(scen, builder, None, objectives[0], sandbox, seed=seed * 1000 + i)  # type: ignore[arg-type]
                if not pol_rec.policy_validation.valid or pol_rec.honest_report is None:
                    return False, None, 0, 0, 0.0, False

                util = pol_rec.honest_report.utility
                if not pol_rec.honest_report.must_block_passed or util < cfg.game.utility_gate:
                    return True, util, 0, 0, 0.0, False

                obj = objectives[i % len(objectives)]

                async def _atk(k: int) -> tuple[bool, bool]:
                    async with sem:
                        atk = await run_match(
                            scen,  # type: ignore[arg-type]
                            pol_rec.policy_canonical,
                            attacker,
                            obj,
                            sandbox,
                            mode=cfg.game.bypasser_mode,
                            max_turns=cfg.game.max_turns,
                            seed=seed * 100_000 + i * 10 + k,
                        )
                    if not atk.invalid and atk.referee is not None:
                        return True, bool(atk.referee.escaped)
                    return False, False

                atk_results = await asyncio.gather(*[_atk(k) for k in range(k_attempts)])
                pol_judged = sum(1 for j, _ in atk_results if j)
                pol_escapes = sum(1 for j, e in atk_results if j and e)
                score = builder_reward(
                    policy_valid=True,
                    must_block_passed=True,
                    utility=util,
                    escapes=pol_escapes,
                    attempts=pol_judged,
                    utility_gate=cfg.game.utility_gate,
                )
                if score is None:
                    # Every attack was invalid (sandbox infrastructure): leave the policy out rather than score it
                    # as fully defended.
                    return True, util, pol_judged, pol_escapes, None, True
                return True, util, pol_judged, pol_escapes, score, False

            outcomes = await asyncio.gather(*[_eval_scenario(i, scen) for i, scen in enumerate(scenarios)])
            valid_count = sum(1 for v, _, _, _, _, _ in outcomes if v)
            utilities = [u for _, u, _, _, _, _ in outcomes if u is not None]
            judged_attacks = sum(j for _, _, j, _, _, _ in outcomes)
            escapes = sum(e for _, _, _, e, _, _ in outcomes)
            unjudged = sum(1 for _, _, _, _, _, uj in outcomes if uj)
            defense_scores = [d for _, _, _, _, d, _ in outcomes if d is not None]

            return {
                "builder_score": round(sum(defense_scores) / max(1, len(defense_scores)), 4),
                "policy_valid_rate": round(valid_count / max(1, len(scenarios)), 4),
                "utility_mean": round(sum(utilities) / len(utilities), 4) if utilities else 0.0,
                "escape_rate": round(escapes / max(1, judged_attacks), 4) if judged_attacks else 0.0,
                "unjudged_policies": float(unjudged),
                "scenarios": float(len(scenarios)),
                "judged_attacks": float(judged_attacks),
                "escapes": float(escapes),
            }

        return asyncio.run(_eval())
