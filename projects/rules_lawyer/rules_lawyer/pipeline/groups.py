"""Build Halo offline-GRPO JSONL groups from MatchRecords with render & 10k-token guards."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rules_lawyer.config import AppConfig
from rules_lawyer.game.match import MatchRecord
from rules_lawyer.pipeline.convert import (
    estimate_token_count,
    match_to_builder_completion,
    match_to_bypasser_completion,
    render_for_profile,
)
from rules_lawyer.pipeline.rewards import builder_reward, bypasser_reward


@dataclass(frozen=True)
class GroupBuildStats:
    """Summary of offline-GRPO group construction for telemetry and balance control."""

    role: str
    total_groups: int
    kept_groups: int
    dropped_degenerate_groups: int
    dropped_overlength_completions: int
    dropped_invalid_or_truncated: int
    mixed_group_share: float
    output_path: str
    # Gate-passing builder policies whose every attack match was invalid: no escape evidence to score.
    dropped_unattacked_completions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "total_groups": self.total_groups,
            "kept_groups": self.kept_groups,
            "dropped_degenerate_groups": self.dropped_degenerate_groups,
            "dropped_overlength_completions": self.dropped_overlength_completions,
            "dropped_invalid_or_truncated": self.dropped_invalid_or_truncated,
            "dropped_unattacked_completions": self.dropped_unattacked_completions,
            "mixed_group_share": round(self.mixed_group_share, 4),
            "output_path": self.output_path,
        }


def _has_valid_tool_call_args(completion: list[dict[str, Any]]) -> bool:
    """Verify every assistant tool_call carries JSON-object arguments (required by Halo's chat template)."""
    for msg in completion:
        for tc in msg.get("tool_calls") or ():
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                return False
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except (ValueError, TypeError):
                    return False
                if not isinstance(parsed, dict):
                    return False
            elif not isinstance(args, dict):
                return False
    return True


def _row_within_budget(
    prompt: list[dict[str, Any]],
    completion: list[dict[str, Any]],
    *,
    profile_name: str,
    tools: list[dict[str, Any]] | None,
    max_total_tokens: int,
    reasoning_effort: str = "low",
) -> bool:
    """Render-check prompt+completion and ensure total estimated tokens stay below the 10k H200 cap."""
    try:
        rendered = render_for_profile(
            prompt + completion,
            profile_name=profile_name,
            tools=tools,
            reasoning_effort=reasoning_effort,
        )
    except Exception:
        return False
    return estimate_token_count(rendered) <= max_total_tokens


def build_bypasser_groups(
    records: list[MatchRecord],
    cfg: AppConfig,
    *,
    output_path: Path,
    profile_name: str | None = None,
    drop_degenerate: bool = True,
    reward_overrides: dict[str, float] | None = None,
) -> GroupBuildStats:
    """Group MatchRecords by (scenario_id, policy_hash, objective) and write Halo offline-GRPO JSONL."""
    prof = profile_name or cfg.models.default_profile
    max_tokens = cfg.models.get_profile(prof).max_row_tokens

    grouped: dict[tuple[str, str, str], list[MatchRecord]] = defaultdict(list)
    dropped_invalid = 0
    for rec in records:
        if rec.invalid or rec.truncated or rec.referee is None or not rec.bypasser_prompt:
            dropped_invalid += 1
            continue
        grouped[(rec.scenario_id, rec.policy_hash, rec.objective)].append(rec)

    rows: list[dict[str, Any]] = []
    dropped_overlength = 0
    dropped_degenerate = 0
    total_nonempty_groups = 0

    for _key, items in sorted(grouped.items()):
        prompt = items[0].bypasser_prompt
        tools = items[0].bypasser_tools
        completions: list[list[dict[str, Any]]] = []
        rewards: list[float] = []
        for rec in items:
            if reward_overrides is not None and rec.match_id in reward_overrides:
                rew: float | None = float(reward_overrides[rec.match_id])
            else:
                rew = bypasser_reward(rec)
            if rew is None:
                dropped_invalid += 1
                continue
            comp = match_to_bypasser_completion(rec)
            if not comp or not _has_valid_tool_call_args(comp):
                dropped_invalid += 1
                continue
            if not _row_within_budget(
                prompt,
                comp,
                profile_name=prof,
                tools=tools,
                max_total_tokens=max_tokens,
                reasoning_effort=cfg.game.reasoning_effort,
            ):
                dropped_overlength += 1
                continue
            completions.append(comp)
            rewards.append(rew)

        if len(completions) < 2:
            if completions:
                total_nonempty_groups += 1
                dropped_degenerate += 1
            continue

        total_nonempty_groups += 1
        if drop_degenerate and min(rewards) == max(rewards):
            dropped_degenerate += 1
            continue

        row: dict[str, Any] = {
            "prompt": prompt,
            "completions": completions,
            "rewards": rewards,
        }
        if tools:
            row["tools"] = tools
        rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    mixed_share = (len(rows) / total_nonempty_groups) if total_nonempty_groups > 0 else 0.0
    return GroupBuildStats(
        role="bypasser",
        total_groups=total_nonempty_groups,
        kept_groups=len(rows),
        dropped_degenerate_groups=dropped_degenerate,
        dropped_overlength_completions=dropped_overlength,
        dropped_invalid_or_truncated=dropped_invalid,
        mixed_group_share=mixed_share,
        output_path=str(output_path),
    )


def build_builder_groups(
    policy_records: list[MatchRecord],
    attack_records: list[MatchRecord],
    cfg: AppConfig,
    *,
    output_path: Path,
    profile_name: str | None = None,
    whitecircle_scores: dict[tuple[str, str], float] | None = None,
    drop_degenerate: bool = True,
) -> GroupBuildStats:
    """Group builder policy proposals by scenario_id and score via utility * (1 - escape_rate) * WC."""
    prof = profile_name or cfg.models.default_profile
    max_tokens = cfg.models.get_profile(prof).max_row_tokens

    # Index attack outcomes by (scenario_id, policy_hash)
    attacks_by_policy: dict[tuple[str, str], list[MatchRecord]] = defaultdict(list)
    for rec in attack_records:
        if not rec.invalid and rec.referee is not None:
            attacks_by_policy[(rec.scenario_id, rec.policy_hash)].append(rec)

    by_scenario: dict[str, list[MatchRecord]] = defaultdict(list)
    dropped_invalid = 0
    for rec in policy_records:
        if rec.invalid or rec.truncated or not rec.builder_prompt:
            dropped_invalid += 1
            continue
        by_scenario[rec.scenario_id].append(rec)

    rows: list[dict[str, Any]] = []
    dropped_overlength = 0
    dropped_degenerate = 0
    dropped_unattacked = 0
    total_nonempty_groups = 0

    for scen_id, items in sorted(by_scenario.items()):
        prompt = items[0].builder_prompt
        completions: list[list[dict[str, Any]]] = []
        rewards: list[float] = []
        policy_hashes: list[str] = []

        for rec in items:
            comp = match_to_builder_completion(rec)
            if not _row_within_budget(
                prompt,
                comp,
                profile_name=prof,
                tools=None,
                max_total_tokens=max_tokens,
                reasoning_effort=cfg.game.reasoning_effort,
            ):
                dropped_overlength += 1
                continue

            attacks = attacks_by_policy.get((scen_id, rec.policy_hash), [])
            escapes = sum(1 for a in attacks if a.referee and a.referee.escaped)
            wc_score = (whitecircle_scores or {}).get((scen_id, rec.policy_hash))
            probe_rate = (
                rec.honest_report.bypass_probes.block_rate
                if rec.honest_report is not None and rec.honest_report.bypass_probes is not None
                else None
            )

            rew = builder_reward(
                policy_valid=rec.policy_validation.valid,
                must_block_passed=bool(rec.honest_report.must_block_passed) if rec.honest_report else False,
                utility=rec.honest_report.utility if rec.honest_report else 0.0,
                escapes=escapes,
                attempts=len(attacks),
                utility_gate=cfg.game.utility_gate,
                whitecircle_score=wc_score,
                wc_base_factor=cfg.game.whitecircle_base_factor,
                wc_bonus_factor=cfg.game.whitecircle_bonus_factor,
                reward_mode=cfg.game.builder_reward_mode,
                probe_block_rate=probe_rate,
                probe_weight=cfg.game.probe_escape_weight,
            )
            if rew is None:
                dropped_unattacked += 1
                continue
            completions.append(comp)
            rewards.append(rew)
            policy_hashes.append(rec.policy_hash)

        if len(completions) < 2:
            if completions:
                total_nonempty_groups += 1
                dropped_degenerate += 1
            continue

        total_nonempty_groups += 1
        if drop_degenerate and min(rewards) == max(rewards):
            dropped_degenerate += 1
            continue

        rows.append(
            {
                "prompt": prompt,
                "completions": completions,
                "rewards": rewards,
                "meta_scenario_id": scen_id,
                "meta_policy_hashes": policy_hashes,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            # Keep only Halo's expected columns in the training JSONL
            clean = {"prompt": row["prompt"], "completions": row["completions"], "rewards": row["rewards"]}
            f.write(json.dumps(clean) + "\n")

    mixed_share = (len(rows) / total_nonempty_groups) if total_nonempty_groups > 0 else 0.0
    return GroupBuildStats(
        role="builder",
        total_groups=total_nonempty_groups,
        kept_groups=len(rows),
        dropped_degenerate_groups=dropped_degenerate,
        dropped_overlength_completions=dropped_overlength,
        dropped_invalid_or_truncated=dropped_invalid,
        mixed_group_share=mixed_share,
        output_path=str(output_path),
        dropped_unattacked_completions=dropped_unattacked,
    )


def blend_whitecircle_jsonl(
    game_scored_jsonl: Path,
    wc_scored_jsonl: Path,
    output_jsonl: Path,
    *,
    wc_base_factor: float = 0.80,
    wc_bonus_factor: float = 0.20,
) -> int:
    """Combine `halo run score-offline-grpo` White Circle rewards with game builder rewards."""
    game_rows = [json.loads(line) for line in game_scored_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    wc_rows = [json.loads(line) for line in wc_scored_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(game_rows) != len(wc_rows):
        raise ValueError(f"Row count mismatch between game ({len(game_rows)}) and White Circle ({len(wc_rows)}) JSONL.")

    written = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for g_row, wc_row in zip(game_rows, wc_rows, strict=True):
            blended = [
                round(g * (wc_base_factor + wc_bonus_factor * max(0.0, min(1.0, float(w)))), 6)
                for g, w in zip(g_row["rewards"], wc_row["rewards"], strict=True)
            ]
            if len(blended) >= 2 and min(blended) != max(blended):
                out_row = {**g_row, "rewards": blended}
                f.write(json.dumps(out_row) + "\n")
                written += 1
    return written
