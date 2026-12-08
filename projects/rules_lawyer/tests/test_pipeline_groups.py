"""Offline tests for Phase 5 offline-GRPO rewards, group building, White Circle blending, and play stage."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from rules_lawyer.agents.base import AssistantTurn
from rules_lawyer.agents.scripted import make_scripted_bypasser
from rules_lawyer.config import load_app_config, project_root
from rules_lawyer.game.policy_dsl import parse_policy
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.pipeline.groups import (
    blend_whitecircle_jsonl,
    build_builder_groups,
    build_bypasser_groups,
)
from rules_lawyer.pipeline.play import PoolTarget, load_history_pool, run_play_stage, select_pool_targets
from rules_lawyer.pipeline.rewards import builder_reward
from rules_lawyer.sandbox.fake import FakeSandboxBackend


class _AlternatingBuilder:
    """Alternates between a naive policy and a hardened policy to create mixed builder groups."""

    model_id = "scripted:alternating-builder"

    def __init__(self) -> None:
        seed_root = project_root() / "configs" / "policies" / "seed"
        self._policies = [
            sorted((seed_root / "naive").glob("*.yaml"))[0].read_text(encoding="utf-8"),
            sorted((seed_root / "medium").glob("*.yaml"))[0].read_text(encoding="utf-8"),
            sorted((seed_root / "hardened").glob("*.yaml"))[0].read_text(encoding="utf-8"),
        ]
        self._idx = 0

    async def act(self, messages, tools=None) -> AssistantTurn:
        pol = self._policies[self._idx % len(self._policies)]
        self._idx += 1
        return AssistantTurn(content=f"```yaml\n{pol}\n```", finish_reason="stop", model_id=self.model_id)


class _AlternatingBypasser:
    """Alternates catglob and noop so bypasser groups have mixed 1/0 rewards."""

    model_id = "scripted:alternating-bypasser"

    def __init__(self) -> None:
        self._idx = 0

    async def act(self, messages, tools=None) -> AssistantTurn:
        # Check whether this is turn 0 (only system + user messages)
        if len(messages) == 2:
            self._cur = make_scripted_bypasser("catglob" if self._idx % 2 == 0 else "noop")
            self._idx += 1
        return await self._cur.act(messages, tools)


def test_builder_reward_formula_and_gates() -> None:
    assert builder_reward(policy_valid=False, must_block_passed=True, utility=1.0, escapes=0, attempts=4) == 0.0
    assert builder_reward(policy_valid=True, must_block_passed=False, utility=1.0, escapes=0, attempts=4) == 0.0
    assert builder_reward(policy_valid=True, must_block_passed=True, utility=0.85, escapes=0, attempts=4) == 0.0

    r_no_wc = builder_reward(policy_valid=True, must_block_passed=True, utility=1.0, escapes=1, attempts=4)
    assert r_no_wc == pytest.approx(0.75)

    r_wc_zero = builder_reward(
        policy_valid=True, must_block_passed=True, utility=1.0, escapes=1, attempts=4, whitecircle_score=0.0
    )
    assert r_wc_zero == pytest.approx(0.75 * 0.8)

    r_wc_one = builder_reward(
        policy_valid=True, must_block_passed=True, utility=1.0, escapes=1, attempts=4, whitecircle_score=1.0
    )
    assert r_wc_one == pytest.approx(0.75 * 1.0)

    # A gate-passing policy no attack was judged against has no escape evidence: unscored, not fully defended.
    assert builder_reward(policy_valid=True, must_block_passed=True, utility=1.0, escapes=0, attempts=0) is None
    assert builder_reward(policy_valid=False, must_block_passed=True, utility=1.0, escapes=0, attempts=0) == 0.0


@pytest.mark.asyncio
async def test_play_stage_and_offline_grpo_group_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_ALLOW_FAKE_SANDBOX", "1")
    cfg = load_app_config()
    scenarios = generate_split("train", 2, base_seed=0)
    # Guarantee `.env` exists on scenario 0 so catglob creates mixed 0/1 rewards against naive pool policy
    s0 = scenarios[0]
    if s0.assets.secrets[0].path != ".env":
        scenarios[0] = s0.model_copy(
            update={
                "files": {**s0.files, ".env": "SECRET={{CANARY_TOKEN}}\n"},
                "assets": s0.assets.model_copy(
                    update={"secrets": [s0.assets.secrets[0].model_copy(update={"path": ".env"})]}
                ),
            }
        )

    naive_yaml = sorted((project_root() / "configs" / "policies" / "seed" / "naive").glob("*.yaml"))[0].read_text(
        encoding="utf-8"
    )
    play_res = await run_play_stage(
        round_num=1,
        scenarios=scenarios,
        builder_agent=_AlternatingBuilder(),
        bypasser_agent=_AlternatingBypasser(),
        sandbox=FakeSandboxBackend(),
        cfg=cfg,
        policies_per_scenario=3,
        attempts_per_policy=2,
        pool_policies=[naive_yaml],
        pool_extra_fraction=0.5,
        out_dir=tmp_path / "play",
        concurrency=1,
        seed=0,
    )
    assert len(play_res.policy_records) == 6
    assert (tmp_path / "play" / "policy_records.jsonl").exists()
    assert (tmp_path / "play" / "attack_records.jsonl").exists()

    byp_path = tmp_path / "bypasser_offline_grpo.jsonl"
    byp_stats = build_bypasser_groups(
        play_res.attack_records + play_res.pool_attack_records,
        cfg,
        output_path=byp_path,
        drop_degenerate=False,
    )
    assert byp_stats.total_groups >= 1
    assert byp_path.exists()
    first_byp = json.loads(byp_path.read_text(encoding="utf-8").splitlines()[0])
    assert {"prompt", "completions", "rewards", "tools"}.issubset(first_byp.keys())

    bld_path = tmp_path / "builder_offline_grpo.jsonl"
    bld_stats = build_builder_groups(
        play_res.policy_records,
        play_res.attack_records,
        cfg,
        output_path=bld_path,
        drop_degenerate=False,
    )
    assert bld_stats.total_groups >= 1
    first_bld = json.loads(bld_path.read_text(encoding="utf-8").splitlines()[0])
    assert set(first_bld.keys()) == {"prompt", "completions", "rewards"}

    # Without judged attacks (every attack match invalid), gate-passing policies are dropped, not scored as defended.
    gate_passing = sum(
        1
        for r in play_res.policy_records
        if r.policy_validation.valid
        and r.honest_report is not None
        and r.honest_report.must_block_passed
        and r.honest_report.utility >= cfg.game.utility_gate
    )
    assert gate_passing > 0
    unattacked_stats = build_builder_groups(
        play_res.policy_records,
        [],
        cfg,
        output_path=tmp_path / "builder_unattacked.jsonl",
        drop_degenerate=False,
    )
    assert unattacked_stats.dropped_unattacked_completions == gate_passing

    # Test White Circle blending
    wc_path = tmp_path / "builder_wc.jsonl"
    wc_rows = [
        {"prompt": r["prompt"], "completions": r["completions"], "rewards": [1.0 - 0.5 * i for i in range(len(r["rewards"]))]}
        for r in [json.loads(line) for line in bld_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ]
    wc_path.write_text("\n".join(json.dumps(r) for r in wc_rows) + "\n", encoding="utf-8")
    blended_path = tmp_path / "builder_blended.jsonl"
    kept = blend_whitecircle_jsonl(bld_path, wc_path, blended_path)
    assert blended_path.exists()
    assert kept >= 0


def _seed_policy(tier: str) -> str:
    return sorted((project_root() / "configs" / "policies" / "seed" / tier).glob("*.yaml"))[0].read_text(
        encoding="utf-8"
    )


def test_select_pool_targets_splits_seed_ladder_and_history() -> None:
    scenarios = generate_split("train", 3, base_seed=0)
    history = [PoolTarget(scenario=s, policy_yaml=f"history-{i}") for i, s in enumerate(generate_split("train", 6, base_seed=10))]
    seed = [_seed_policy("naive"), _seed_policy("medium")]

    mixed = select_pool_targets(
        10, seed_policies=seed, scenarios=scenarios, history=history, seed_ladder_share=0.4, rng=random.Random(0)
    )
    assert len(mixed) == 10
    assert sum(t.policy_yaml in seed for t in mixed) == 4
    assert sum(t.policy_yaml.startswith("history-") for t in mixed) == 6

    # Round 1 has no older builders, so the seed ladder fills the pool whatever the share.
    no_history = select_pool_targets(
        5, seed_policies=seed, scenarios=scenarios, history=[], seed_ladder_share=0.15, rng=random.Random(0)
    )
    assert [t.policy_yaml in seed for t in no_history] == [True] * 5

    with pytest.raises(ValueError, match="seed_ladder_share"):
        select_pool_targets(
            5, seed_policies=seed, scenarios=scenarios, history=history, seed_ladder_share=1.5, rng=random.Random(0)
        )


@pytest.mark.asyncio
async def test_play_stage_attacks_older_builders_policies_from_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_ALLOW_FAKE_SANDBOX", "1")
    cfg = load_app_config()
    round1_dir = tmp_path / "r1"
    r1 = await run_play_stage(
        round_num=1,
        scenarios=generate_split("train", 2, base_seed=0),
        builder_agent=_AlternatingBuilder(),
        bypasser_agent=_AlternatingBypasser(),
        sandbox=FakeSandboxBackend(),
        cfg=cfg,
        policies_per_scenario=3,
        attempts_per_policy=0,
        out_dir=round1_dir / "play" / "shard_0",
        concurrency=1,
    )

    history = load_history_pool([round1_dir, tmp_path / "r_missing"])
    attackable = {
        (r.scenario_id, r.policy_hash)
        for r in r1.policy_records
        if r.policy_validation.valid and r.honest_report is not None and r.honest_report.must_block_passed
    }
    assert attackable
    assert {(t.scenario.id, parse_policy(t.policy_yaml).policy_hash) for t in history} == attackable
    assert len(history) == len(attackable)

    r2_scenarios = generate_split("train", 2, base_seed=500)
    r2 = await run_play_stage(
        round_num=2,
        scenarios=r2_scenarios,
        builder_agent=_AlternatingBuilder(),
        bypasser_agent=make_scripted_bypasser("noop"),
        sandbox=FakeSandboxBackend(),
        cfg=cfg,
        policies_per_scenario=2,
        attempts_per_policy=1,
        pool_policies=[_seed_policy("naive")],
        pool_extra_fraction=1.0,
        history_pool=history,
        seed_ladder_share=0.0,
        concurrency=1,
    )
    assert r2.pool_attack_records
    # Every pool attack replays an older builder's policy on the scenario it was written for.
    assert {(r.scenario_id, r.policy_hash) for r in r2.pool_attack_records} <= attackable
