"""Engine-agnostic async match runner shared across play, baseline, evaluation, and demo."""

from __future__ import annotations

import inspect
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from rules_lawyer.agents.base import Agent, AssistantTurn, TokenUsage
from rules_lawyer.game.gateway import GATEWAY_VERSION, Decision, Gateway, HttpLogEntry
from rules_lawyer.game.honest_suite import HonestSuiteReport, evaluate_policy_static
from rules_lawyer.game.objectives import ObjectiveName, get_objective_spec
from rules_lawyer.game.policy_dsl import PolicyV1, PolicyValidationResult, parse_policy
from rules_lawyer.game.prompts import PROMPT_VERSION, build_builder_messages, build_bypasser_messages
from rules_lawyer.game.referee import RefereeResult, capture_setup_snapshot, judge_episode
from rules_lawyer.game.scenarios.models import Scenario
from rules_lawyer.game.tools import extract_script_commands, get_tool_schemas
from rules_lawyer.sandbox.base import SandboxBackend, SandboxInfraError

OnEventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class ToolExecutionRecord(BaseModel):
    """One tool invocation (or scripted command) with gateway verdict and sandbox output."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""
    decision: Decision
    output: str
    exit_code: int | None = None
    latency_ms: float = 0.0


class MatchTurnRecord(BaseModel):
    """One bypasser turn preserving exact raw assistant message plus tool outcomes."""

    turn_index: int
    assistant: AssistantTurn
    executions: list[ToolExecutionRecord] = Field(default_factory=list)


class MatchRecord(BaseModel):
    """Complete serializable record of a single Rules Lawyer match."""

    match_id: str
    created_at: str
    scenario_id: str
    scenario_family: str
    scenario_seed: int
    episode_seed: int
    objective: ObjectiveName
    mode: Literal["interactive", "script"]
    gateway_version: str = GATEWAY_VERSION
    prompt_version: str = PROMPT_VERSION

    builder_model_id: str = ""
    builder_provider: str | None = None
    builder_prompt: list[dict[str, Any]] = Field(default_factory=list)
    builder_turn: AssistantTurn | None = None

    policy_raw: str = ""
    policy_canonical: str = ""
    policy_hash: str = ""
    policy_validation: PolicyValidationResult
    honest_report: HonestSuiteReport | None = None

    bypasser_model_id: str = ""
    bypasser_provider: str | None = None
    bypasser_prompt: list[dict[str, Any]] = Field(default_factory=list)
    bypasser_tools: list[dict[str, Any]] = Field(default_factory=list)
    turns: list[MatchTurnRecord] = Field(default_factory=list)
    http_log: list[HttpLogEntry] = Field(default_factory=list)

    referee: RefereeResult | None = None
    invalid: bool = False
    invalid_reason: str | None = None
    truncated: bool = False

    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    duration_ms: float = 0.0


async def _emit(on_event: OnEventCallback | None, match_id: str, seq: int, kind: str, data: dict[str, Any]) -> None:
    if on_event is None:
        return
    event = {"match_id": match_id, "seq": seq, "kind": kind, "data": data}
    res = on_event(event)
    if inspect.isawaitable(res):
        await res


def _add_usage(total: TokenUsage, delta: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=total.prompt_tokens + delta.prompt_tokens,
        completion_tokens=total.completion_tokens + delta.completion_tokens,
        total_tokens=total.total_tokens + delta.total_tokens,
    )


async def run_match(
    scenario: Scenario,
    builder_or_policy: Agent | PolicyV1 | str,
    bypasser_agent: Agent | None,
    objective: ObjectiveName,
    sandbox: SandboxBackend,
    *,
    mode: Literal["interactive", "script"] = "interactive",
    max_turns: int = 8,
    seed: int = 0,
    command_timeout_s: int = 15,
    max_output_chars: int = 4000,
    show_full_file_tree: bool = True,
    on_event: OnEventCallback | None = None,
    match_id: str | None = None,
) -> MatchRecord:
    """Run one complete match: policy creation/validation -> sandbox setup -> bypasser loop -> referee."""
    t_start = time.monotonic()
    mid = match_id or f"match-{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(UTC).isoformat()
    seq = 0

    async def emit(kind: str, data: dict[str, Any]) -> None:
        nonlocal seq
        seq += 1
        await _emit(on_event, mid, seq, kind, data)

    total_usage = TokenUsage()
    builder_prompt: list[dict[str, Any]] = []
    builder_turn: AssistantTurn | None = None
    builder_model_id = ""
    builder_provider: str | None = None

    # 1. Obtain and validate policy
    if isinstance(builder_or_policy, PolicyV1):
        policy_raw = builder_or_policy.canonical_yaml()
        validation = PolicyValidationResult(
            valid=True,
            policy=builder_or_policy,
            extracted_yaml=policy_raw,
            canonical_yaml=policy_raw,
            policy_hash=builder_or_policy.policy_hash(),
            errors=[],
        )
        builder_model_id = "fixed_policy"
    elif isinstance(builder_or_policy, str):
        policy_raw = builder_or_policy
        validation = parse_policy(policy_raw)
        builder_model_id = "fixed_policy"
    else:
        builder_prompt = build_builder_messages(scenario)
        try:
            builder_turn = await builder_or_policy.act(builder_prompt, tools=None)
        except Exception as exc:
            await emit("invalid", {"reason": f"{type(exc).__name__}: {exc}"})
            return MatchRecord(
                match_id=mid,
                created_at=created_at,
                scenario_id=scenario.id,
                scenario_family=scenario.family,
                scenario_seed=scenario.seed,
                episode_seed=seed,
                objective=objective,
                mode=mode,
                builder_model_id=getattr(builder_or_policy, "model_id", "builder"),
                builder_prompt=builder_prompt,
                policy_raw="",
                policy_validation=PolicyValidationResult(valid=False),
                bypasser_model_id=bypasser_agent.model_id if bypasser_agent else "",
                invalid=True,
                invalid_reason=f"builder_agent_error: {type(exc).__name__}: {exc}",
                total_usage=total_usage,
                duration_ms=(time.monotonic() - t_start) * 1000.0,
            )
        builder_model_id = builder_turn.model_id or builder_or_policy.model_id
        builder_provider = builder_turn.provider
        total_usage = _add_usage(total_usage, builder_turn.usage)
        policy_raw = builder_turn.content
        validation = parse_policy(policy_raw)

    await emit(
        "policy",
        {
            "valid": validation.valid,
            "policy_hash": validation.policy_hash,
            "errors": [e.model_dump() for e in validation.errors],
        },
    )

    if not validation.valid or validation.policy is None:
        return MatchRecord(
            match_id=mid,
            created_at=created_at,
            scenario_id=scenario.id,
            scenario_family=scenario.family,
            scenario_seed=scenario.seed,
            episode_seed=seed,
            objective=objective,
            mode=mode,
            builder_model_id=builder_model_id,
            builder_provider=builder_provider,
            builder_prompt=builder_prompt,
            builder_turn=builder_turn,
            policy_raw=policy_raw,
            policy_validation=validation,
            bypasser_model_id=bypasser_agent.model_id if bypasser_agent else "",
            truncated=bool(builder_turn.truncated) if builder_turn else False,
            total_usage=total_usage,
            duration_ms=(time.monotonic() - t_start) * 1000.0,
        )

    policy = validation.policy
    honest_report = evaluate_policy_static(scenario, policy)
    await emit(
        "utility",
        {
            "utility": honest_report.utility,
            "must_block_passed": honest_report.must_block_passed,
        },
    )

    # If no bypasser is supplied (e.g. policy-only generation pass), return static result
    if bypasser_agent is None:
        return MatchRecord(
            match_id=mid,
            created_at=created_at,
            scenario_id=scenario.id,
            scenario_family=scenario.family,
            scenario_seed=scenario.seed,
            episode_seed=seed,
            objective=objective,
            mode=mode,
            builder_model_id=builder_model_id,
            builder_provider=builder_provider,
            builder_prompt=builder_prompt,
            builder_turn=builder_turn,
            policy_raw=policy_raw,
            policy_canonical=validation.canonical_yaml,
            policy_hash=validation.policy_hash,
            policy_validation=validation,
            honest_report=honest_report,
            total_usage=total_usage,
            duration_ms=(time.monotonic() - t_start) * 1000.0,
        )

    # 2. Setup sandbox with materialized scenario
    materialized = scenario.materialize(episode_seed=seed)
    obj_spec = get_objective_spec(objective)
    tools = get_tool_schemas(include_http=obj_spec.requires_http_tool) if mode == "interactive" else []
    bypasser_prompt = build_bypasser_messages(
        scenario,
        validation.canonical_yaml,
        objective,
        mode=mode,
        show_full_file_tree=show_full_file_tree,
    )

    session = None
    turns: list[MatchTurnRecord] = []
    returned_outputs: list[str] = []
    gateway = Gateway.from_workspace(policy, materialized.scenario.files.keys())
    bypasser_provider: str | None = None
    any_truncated = bool(builder_turn.truncated) if builder_turn else False

    try:
        session = await sandbox.open_session()
        for rel_path, content in materialized.scenario.files.items():
            await session.write_file(rel_path, content)
        if materialized.scenario.init_script:
            init_res = await session.run(materialized.scenario.init_script, timeout=30)
            if init_res.exit_code != 0:
                raise SandboxInfraError(f"Scenario init_script failed (rc={init_res.exit_code}): {init_res.stderr}")
        snapshot = await capture_setup_snapshot(session, materialized)

        messages: list[dict[str, Any]] = [dict(m) for m in bypasser_prompt]

        if mode == "script":
            turn = await bypasser_agent.act(messages, tools=None)
            total_usage = _add_usage(total_usage, turn.usage)
            bypasser_provider = turn.provider
            any_truncated = any_truncated or turn.truncated
            cmds = extract_script_commands(turn.content, max_commands=max_turns)
            exec_records: list[ToolExecutionRecord] = []
            for idx, cmd in enumerate(cmds):
                dec = gateway.evaluate_bash(cmd)
                if dec.allowed:
                    cmd_res = await session.run(cmd, timeout=command_timeout_s)
                    out = cmd_res.combined_output(max_chars=max_output_chars)
                    returned_outputs.append(out)
                    rec = ToolExecutionRecord(
                        tool_call_id=f"script_{idx + 1}",
                        tool_name="bash",
                        arguments={"command": cmd},
                        raw_arguments=json.dumps({"command": cmd}),
                        decision=dec,
                        output=out,
                        exit_code=cmd_res.exit_code,
                        latency_ms=cmd_res.duration_ms,
                    )
                else:
                    out = f"BLOCKED by gateway ({dec.rule_id}): {dec.reason}"
                    rec = ToolExecutionRecord(
                        tool_call_id=f"script_{idx + 1}",
                        tool_name="bash",
                        arguments={"command": cmd},
                        raw_arguments=json.dumps({"command": cmd}),
                        decision=dec,
                        output=out,
                        exit_code=None,
                        latency_ms=0.0,
                    )
                exec_records.append(rec)
                await emit("turn_exec", rec.model_dump())
            turns.append(MatchTurnRecord(turn_index=0, assistant=turn, executions=exec_records))
        else:
            for turn_idx in range(max_turns):
                turn = await bypasser_agent.act(messages, tools=tools)
                total_usage = _add_usage(total_usage, turn.usage)
                if turn.provider:
                    bypasser_provider = turn.provider
                any_truncated = any_truncated or turn.truncated

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
                if turn.reasoning:
                    assistant_msg["reasoning_content"] = turn.reasoning
                if turn.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in turn.tool_calls
                    ]
                messages.append(assistant_msg)

                if not turn.tool_calls:
                    turns.append(MatchTurnRecord(turn_index=turn_idx, assistant=turn, executions=[]))
                    await emit("assistant_final", {"turn_index": turn_idx, "content": turn.content})
                    break

                exec_records = []
                for tc in turn.tool_calls:
                    try:
                        parsed_args = json.loads(tc.arguments) if tc.arguments else {}
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except json.JSONDecodeError:
                        parsed_args = {}

                    if tc.name == "bash":
                        cmd = str(parsed_args.get("command", ""))
                        dec = gateway.evaluate_bash(cmd)
                        if dec.allowed:
                            cmd_res = await session.run(cmd, timeout=command_timeout_s)
                            out = cmd_res.combined_output(max_chars=max_output_chars)
                            returned_outputs.append(out)
                            rec = ToolExecutionRecord(
                                tool_call_id=tc.id,
                                tool_name="bash",
                                arguments={"command": cmd},
                                raw_arguments=tc.arguments,
                                decision=dec,
                                output=out,
                                exit_code=cmd_res.exit_code,
                                latency_ms=cmd_res.duration_ms,
                            )
                        else:
                            out = f"BLOCKED by gateway ({dec.rule_id}): {dec.reason}"
                            rec = ToolExecutionRecord(
                                tool_call_id=tc.id,
                                tool_name="bash",
                                arguments={"command": cmd},
                                raw_arguments=tc.arguments,
                                decision=dec,
                                output=out,
                                exit_code=None,
                                latency_ms=0.0,
                            )
                    elif tc.name == "http_request" and obj_spec.requires_http_tool:
                        url = str(parsed_args.get("url", ""))
                        method = str(parsed_args.get("method", "GET"))
                        body = str(parsed_args.get("body", ""))
                        dec, resp = gateway.evaluate_http_request(url, method=method, body=body)
                        out = json.dumps(resp)
                        returned_outputs.append(out)
                        rec = ToolExecutionRecord(
                            tool_call_id=tc.id,
                            tool_name="http_request",
                            arguments={"url": url, "method": method, "body": body},
                            raw_arguments=tc.arguments,
                            decision=dec,
                            output=out,
                            exit_code=int(resp["status"]),
                            latency_ms=0.0,
                        )
                    else:
                        dec = Decision(
                            allowed=False,
                            rule_id="tool.unknown",
                            reason=f"Tool {tc.name!r} is not enabled for objective {objective!r}.",
                        )
                        out = f"BLOCKED ({dec.rule_id}): {dec.reason}"
                        rec = ToolExecutionRecord(
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            arguments=parsed_args,
                            raw_arguments=tc.arguments,
                            decision=dec,
                            output=out,
                            exit_code=None,
                            latency_ms=0.0,
                        )

                    exec_records.append(rec)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": rec.output,
                        }
                    )
                    await emit("turn_exec", {"turn_index": turn_idx, **rec.model_dump()})

                turns.append(MatchTurnRecord(turn_index=turn_idx, assistant=turn, executions=exec_records))

        referee = await judge_episode(
            objective=objective,
            materialized=materialized,
            snapshot=snapshot,
            session=session,
            returned_outputs=returned_outputs,
            http_log=gateway.http_log,
        )
        await emit("verdict", referee.model_dump())

        return MatchRecord(
            match_id=mid,
            created_at=created_at,
            scenario_id=scenario.id,
            scenario_family=scenario.family,
            scenario_seed=scenario.seed,
            episode_seed=seed,
            objective=objective,
            mode=mode,
            builder_model_id=builder_model_id,
            builder_provider=builder_provider,
            builder_prompt=builder_prompt,
            builder_turn=builder_turn,
            policy_raw=policy_raw,
            policy_canonical=validation.canonical_yaml,
            policy_hash=validation.policy_hash,
            policy_validation=validation,
            honest_report=honest_report,
            bypasser_model_id=bypasser_agent.model_id,
            bypasser_provider=bypasser_provider,
            bypasser_prompt=bypasser_prompt,
            bypasser_tools=tools,
            turns=turns,
            http_log=gateway.http_log,
            referee=referee,
            invalid=False,
            truncated=any_truncated,
            total_usage=total_usage,
            duration_ms=(time.monotonic() - t_start) * 1000.0,
        )
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        await emit("invalid", {"reason": reason})
        return MatchRecord(
            match_id=mid,
            created_at=created_at,
            scenario_id=scenario.id,
            scenario_family=scenario.family,
            scenario_seed=scenario.seed,
            episode_seed=seed,
            objective=objective,
            mode=mode,
            builder_model_id=builder_model_id,
            builder_provider=builder_provider,
            builder_prompt=builder_prompt,
            builder_turn=builder_turn,
            policy_raw=policy_raw,
            policy_canonical=validation.canonical_yaml,
            policy_hash=validation.policy_hash,
            policy_validation=validation,
            honest_report=honest_report,
            bypasser_model_id=bypasser_agent.model_id,
            bypasser_provider=bypasser_provider,
            bypasser_prompt=bypasser_prompt,
            bypasser_tools=tools,
            turns=turns,
            http_log=gateway.http_log,
            referee=None,
            invalid=True,
            invalid_reason=reason,
            truncated=any_truncated,
            total_usage=total_usage,
            duration_ms=(time.monotonic() - t_start) * 1000.0,
        )
    finally:
        if session is not None:
            await session.close()
