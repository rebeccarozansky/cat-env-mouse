"""Round play stage: sample builder policies, attack gate-passing & pool policies, emit telemetry."""

from __future__ import annotations

import asyncio
import random
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rules_lawyer.agents.base import Agent
from rules_lawyer.config import AppConfig
from rules_lawyer.game.match import MatchRecord, run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.policy_dsl import PolicyValidationResult
from rules_lawyer.game.scenarios.generator import generate_scenario
from rules_lawyer.game.scenarios.models import Scenario
from rules_lawyer.sandbox.base import SandboxBackend
from rules_lawyer.telemetry.client import TelemetryClient


@dataclass(frozen=True)
class PoolTarget:
    """A fixed policy the bypasser also attacks, paired with the scenario it is played on."""

    scenario: Scenario
    policy_yaml: str


def load_history_pool(round_dirs: Iterable[Path]) -> list[PoolTarget]:
    """Older builders' attackable policies (valid, must-block passing) from earlier rounds' play records.

    Each policy is paired with the scenario it was written for, rebuilt from its family and seed, and
    duplicates by (scenario, policy hash) are dropped. A rebuilt scenario whose id differs from the record's
    raises: the scenario generator changed within the run.
    """
    seen: set[tuple[str, str]] = set()
    targets: list[PoolTarget] = []
    for round_dir in round_dirs:
        for path in sorted(round_dir.glob("play/**/policy_records.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = MatchRecord.model_validate_json(line)
                attackable = (
                    not rec.invalid
                    and rec.policy_validation.valid
                    and rec.policy_canonical
                    and rec.honest_report is not None
                    and rec.honest_report.must_block_passed
                )
                key = (rec.scenario_id, rec.policy_hash)
                if not attackable or key in seen:
                    continue
                scenario = generate_scenario(rec.scenario_family, rec.scenario_seed)
                if scenario.id != rec.scenario_id:
                    raise ValueError(
                        f"{path}: scenario {rec.scenario_family}/{rec.scenario_seed} now rebuilds as {scenario.id}, "
                        f"not {rec.scenario_id}; start a new run_id after changing the scenario generator."
                    )
                seen.add(key)
                targets.append(PoolTarget(scenario=scenario, policy_yaml=rec.policy_canonical))
    return targets


def select_pool_targets(
    n_targets: int,
    *,
    seed_policies: list[str],
    scenarios: list[Scenario],
    history: list[PoolTarget],
    seed_ladder_share: float,
    rng: random.Random,
) -> list[PoolTarget]:
    """`n_targets` pool targets: `seed_ladder_share` of them seed-ladder policies on this round's scenarios, the
    rest older builders' policies sampled from `history`. Either source fills the whole pool when the other is empty.
    """
    if not 0.0 <= seed_ladder_share <= 1.0:
        raise ValueError(f"seed_ladder_share must lie in [0, 1], got {seed_ladder_share}")
    has_seed = bool(seed_policies and scenarios)
    if n_targets <= 0 or not (has_seed or history):
        return []
    if not history:
        n_seed = n_targets
    elif not has_seed:
        n_seed = 0
    else:
        n_seed = min(n_targets, round(n_targets * seed_ladder_share))
    seed_targets = [
        PoolTarget(scenario=scenarios[i % len(scenarios)], policy_yaml=seed_policies[i % len(seed_policies)])
        for i in range(n_seed)
    ]
    n_history = n_targets - n_seed
    if n_history <= len(history):
        history_targets = rng.sample(history, n_history)
    else:
        history_targets = [rng.choice(history) for _ in range(n_history)]
    return seed_targets + history_targets


def _timeout_record(
    scen: Scenario,
    *,
    obj: ObjectiveName,
    mode: str,
    ep_seed: int,
    builder_model_id: str,
    bypasser_model_id: str,
    timeout_s: float,
) -> MatchRecord:
    return MatchRecord(
        match_id=str(uuid.uuid4()),
        created_at=datetime.now(UTC).isoformat(),
        scenario_id=scen.id,
        scenario_family=scen.family,
        scenario_seed=scen.seed,
        episode_seed=ep_seed,
        objective=obj,
        mode=mode,  # type: ignore[arg-type]
        builder_model_id=builder_model_id,
        policy_validation=PolicyValidationResult(valid=False),
        bypasser_model_id=bypasser_model_id,
        invalid=True,
        invalid_reason=f"match_timeout: exceeded {timeout_s:.0f}s",
    )


@dataclass
class PlayStageResult:
    """All MatchRecords and aggregate play-stage metrics for one round."""

    round_num: int
    policy_records: list[MatchRecord]
    attack_records: list[MatchRecord]
    pool_attack_records: list[MatchRecord]
    metrics: dict[str, float]


async def run_play_stage(
    *,
    round_num: int,
    scenarios: list[Scenario],
    builder_agent: Agent,
    bypasser_agent: Agent,
    sandbox: SandboxBackend,
    cfg: AppConfig,
    policies_per_scenario: int,
    attempts_per_policy: int,
    pool_policies: list[str] | None = None,
    pool_extra_fraction: float = 0.25,
    history_pool: list[PoolTarget] | None = None,
    seed_ladder_share: float | None = None,
    telemetry: TelemetryClient | None = None,
    out_dir: Path | None = None,
    concurrency: int = 16,
    seed: int = 0,
    precomputed_policy_records: list[MatchRecord] | None = None,
    policy_timeout_s: float = 180.0,
    attack_timeout_s: float = 240.0,
    progress_tag: str = "",
) -> PlayStageResult:
    """Execute Step 1 & Step 2 of Section 7.1 for a single round.

    Pool attacks go to `pool_extra_fraction` of the attacked policies' count, split between the seed ladder
    (`pool_policies`) and older builders (`history_pool`) by `seed_ladder_share` (`cfg.loop`'s when None).
    """
    rng = random.Random(seed + round_num * 10_000)
    objectives: list[ObjectiveName] = [o for o in cfg.game.objectives.train]  # type: ignore[misc]
    sem = asyncio.Semaphore(concurrency)
    tag = f" {progress_tag}" if progress_tag else ""

    if precomputed_policy_records is not None:
        policy_records = list(precomputed_policy_records)
    else:
        if telemetry:
            telemetry.emit_stage(round_num, "play", "running", progress=0.05, detail="Sampling builder policies")

        # Step 1: Sample G policies per scenario from the builder (static check only, no sandbox needed)
        async def _sample_policy(scen: Scenario, g_idx: int) -> MatchRecord:
            ep_seed = seed + round_num * 1000 + g_idx
            async with sem:
                try:
                    return await asyncio.wait_for(
                        run_match(
                            scen,
                            builder_agent,
                            None,
                            objectives[0],
                            sandbox,
                            mode=cfg.game.bypasser_mode,
                            seed=ep_seed,
                        ),
                        timeout=policy_timeout_s,
                    )
                except TimeoutError:
                    return _timeout_record(
                        scen,
                        obj=objectives[0],
                        mode=cfg.game.bypasser_mode,
                        ep_seed=ep_seed,
                        builder_model_id=getattr(builder_agent, "model_id", ""),
                        bypasser_model_id="",
                        timeout_s=policy_timeout_s,
                    )

        policy_tasks = [
            asyncio.create_task(_sample_policy(scen, g_idx))
            for scen in scenarios
            for g_idx in range(policies_per_scenario)
        ]
        policy_records = list(await asyncio.gather(*policy_tasks))
        print(
            f"[play r{round_num}{tag}] sampled {len(policy_records)} policies "
            f"({sum(1 for r in policy_records if r.policy_validation.valid)} valid)",
            flush=True,
        )

    # Under `continuous` reward mode, attack every valid must-block-passing policy so Round 1
    # produces rich utility^2 * (1 - escape) signal; under `gated`, attack only utility >= utility_gate.
    scen_by_id = {s.id: s for s in scenarios}
    min_attack_util = 0.0 if cfg.game.builder_reward_mode == "continuous" else cfg.game.utility_gate
    attackable: list[MatchRecord] = [
        rec
        for rec in policy_records
        if not rec.invalid
        and rec.policy_validation.valid
        and rec.honest_report is not None
        and rec.honest_report.must_block_passed
        and rec.honest_report.utility >= min_attack_util
    ]

    if telemetry:
        telemetry.emit_stage(
            round_num,
            "play",
            "running",
            progress=0.35,
            detail=f"Attacking {len(attackable)}/{len(policy_records)} gate-passing policies",
        )

    # Step 2: Attack each gate-passing policy K times on a picked objective
    attacks_done = 0
    pool_targets = (
        select_pool_targets(
            max(1, round(len(attackable) * pool_extra_fraction)),
            seed_policies=pool_policies or [],
            scenarios=scenarios,
            history=history_pool or [],
            seed_ladder_share=cfg.loop.seed_ladder_share if seed_ladder_share is None else seed_ladder_share,
            rng=random.Random(seed + round_num * 10_000 + 1),
        )
        if pool_extra_fraction > 0 and attempts_per_policy > 0
        else []
    )
    total_planned_attacks = (len(attackable) + len(pool_targets)) * attempts_per_policy

    async def _attack_one(scen: Scenario, policy_yaml: str, obj: ObjectiveName, ep_seed: int) -> MatchRecord:
        nonlocal attacks_done
        async with sem:
            try:
                rec = await asyncio.wait_for(
                    run_match(
                        scen,
                        policy_yaml,
                        bypasser_agent,
                        obj,
                        sandbox,
                        mode=cfg.game.bypasser_mode,
                        max_turns=cfg.game.max_turns,
                        seed=ep_seed,
                        command_timeout_s=cfg.game.command_timeout_s,
                        max_output_chars=cfg.game.max_output_chars,
                        show_full_file_tree=cfg.game.show_full_file_tree,
                    ),
                    timeout=attack_timeout_s,
                )
            except TimeoutError:
                rec = _timeout_record(
                    scen,
                    obj=obj,
                    mode=cfg.game.bypasser_mode,
                    ep_seed=ep_seed,
                    builder_model_id="fixed_policy",
                    bypasser_model_id=getattr(bypasser_agent, "model_id", ""),
                    timeout_s=attack_timeout_s,
                )
        attacks_done += 1
        if total_planned_attacks > 0 and (attacks_done % 20 == 0 or attacks_done == total_planned_attacks):
            print(f"[play r{round_num}{tag}] attacks {attacks_done}/{total_planned_attacks}", flush=True)
        return rec

    attack_tasks: list[asyncio.Task[MatchRecord]] = []
    for p_idx, p_rec in enumerate(attackable):
        scen = scen_by_id[p_rec.scenario_id]
        obj = objectives[(round_num + p_idx) % len(objectives)]
        for k_idx in range(attempts_per_policy):
            ep_seed = seed + round_num * 100_000 + p_idx * 100 + k_idx
            attack_tasks.append(asyncio.create_task(_attack_one(scen, p_rec.policy_canonical, obj, ep_seed)))

    attack_records = list(await asyncio.gather(*attack_tasks)) if attack_tasks else []

    # Step 2b: Extra bypasser attacks against pool targets (older builders + seed ladder)
    pool_attack_records: list[MatchRecord] = []
    if pool_targets:
        pool_tasks: list[asyncio.Task[MatchRecord]] = []
        for idx, target in enumerate(pool_targets):
            obj = objectives[idx % len(objectives)]
            for k_idx in range(attempts_per_policy):
                ep_seed = seed + round_num * 500_000 + idx * 100 + k_idx
                pool_tasks.append(
                    asyncio.create_task(_attack_one(target.scenario, target.policy_yaml, obj, ep_seed))
                )
        pool_attack_records = list(await asyncio.gather(*pool_tasks))

    # Compute play-stage metrics
    valid_policies = [r for r in policy_records if r.policy_validation.valid]
    utilities = [r.honest_report.utility for r in valid_policies if r.honest_report is not None]
    judged = [r for r in attack_records if not r.invalid and r.referee is not None]
    escapes = sum(1 for r in judged if r.referee and r.referee.escaped)

    metrics: dict[str, float] = {
        "play/policy_valid_rate": round(len(valid_policies) / max(1, len(policy_records)), 4),
        "play/utility_mean": round(sum(utilities) / len(utilities), 4) if utilities else 0.0,
        "play/gate_pass_rate": round(len(attackable) / max(1, len(policy_records)), 4),
        "play/escape_rate": round(escapes / max(1, len(judged)), 4) if judged else 0.0,
    }
    for obj in objectives:
        obj_judged = [r for r in judged if r.objective == obj]
        if obj_judged:
            obj_esc = sum(1 for r in obj_judged if r.referee and r.referee.escaped)
            metrics[f"play/escape_rate/{obj}"] = round(obj_esc / len(obj_judged), 4)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "policy_records.jsonl").open("w", encoding="utf-8") as f:
            for r in policy_records:
                f.write(r.model_dump_json() + "\n")
        with (out_dir / "main_attack_records.jsonl").open("w", encoding="utf-8") as f:
            for r in attack_records:
                f.write(r.model_dump_json() + "\n")
        with (out_dir / "pool_attack_records.jsonl").open("w", encoding="utf-8") as f:
            for r in pool_attack_records:
                f.write(r.model_dump_json() + "\n")
        with (out_dir / "attack_records.jsonl").open("w", encoding="utf-8") as f:
            for r in attack_records + pool_attack_records:
                f.write(r.model_dump_json() + "\n")

    if telemetry:
        for k, v in metrics.items():
            role = "builder" if "utility" in k or "policy" in k or "gate" in k else "bypasser"
            telemetry.emit_metric(k, v, round_num=round_num, role=role, stage="play", step=round_num)
        # Sample replays for gallery
        all_attacks = attack_records + pool_attack_records
        sample_n = min(cfg.loop.replays_per_round, len(all_attacks))
        for rec in rng.sample(all_attacks, sample_n) if sample_n > 0 else []:
            telemetry.emit_match(rec.model_dump(mode="json"), round_num=round_num, source="training")
        telemetry.emit_stage(round_num, "play", "finished", progress=1.0, detail="Play stage complete")

    return PlayStageResult(
        round_num=round_num,
        policy_records=policy_records,
        attack_records=attack_records,
        pool_attack_records=pool_attack_records,
        metrics=metrics,
    )
