"""Live demo service supporting watch matches and human-vs-AI interactive sessions."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any

from rules_lawyer.agents.base import Agent
from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
from rules_lawyer.agents.scripted import ScriptedBuilderAgent, make_scripted_bypasser
from rules_lawyer.config import AppConfig, env_value
from rules_lawyer.game.gateway import Gateway
from rules_lawyer.game.match import MatchRecord, run_match
from rules_lawyer.game.objectives import ObjectiveName
from rules_lawyer.game.policy_dsl import parse_policy
from rules_lawyer.game.referee import SetupSnapshot, capture_setup_snapshot, judge_episode
from rules_lawyer.game.scenarios.generator import generate_scenario
from rules_lawyer.game.scenarios.models import MaterializedScenario, ScenarioFamily
from rules_lawyer.pipeline.baseline import build_hosted_agent, load_seed_ladder_builders
from rules_lawyer.sandbox.base import SandboxBackend, SandboxSession
from rules_lawyer.telemetry.client import TelemetryClient


@dataclass
class HumanSessionState:
    """Live state for a 'You vs AI (attacker)' interactive demo session."""

    session_id: str
    match_id: str
    materialized: MaterializedScenario
    objective: ObjectiveName
    policy_yaml: str
    gateway: Gateway
    sandbox_session: SandboxSession
    snapshot: SetupSnapshot
    returned_outputs: list[str] = field(default_factory=list)
    seq: int = 0
    max_turns: int = 8
    turns_used: int = 0
    finished: bool = False


class DemoService:
    """Backend service shared by the Modal FastAPI demo app and offline tests."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        sandbox: SandboxBackend,
        telemetry: TelemetryClient | None = None,
        agent_resolver: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.sandbox = sandbox
        self.telemetry = telemetry
        self._agent_resolver = agent_resolver
        self._human_sessions: dict[str, HumanSessionState] = {}
        self._matches: dict[str, MatchRecord] = {}
        self._tasks: dict[str, asyncio.Task[MatchRecord]] = {}

    def resolve_demo_agent(self, role: str, model_key: str) -> Agent:
        """Resolve a demo model selector to an Agent (Baseten/Modal trained, OpenRouter base/small, or scripted)."""
        if self._agent_resolver is not None:
            return self._agent_resolver(role, model_key)

        if model_key.startswith("scripted:"):
            preset = model_key.split(":", 1)[1]
            if role == "bypasser":
                return make_scripted_bypasser(preset)
            ladder = load_seed_ladder_builders()
            key = f"seed:{preset}"
            if key in ladder:
                return ladder[key]
            raise ValueError(f"Unknown scripted builder {model_key!r}")

        if model_key in ("base_mini", "inkling2_small", "inkling", "frontier"):
            return build_hosted_agent(self.cfg, model_key, temperature=0.7)

        if model_key in ("trained_builder", "trained_bypasser"):
            env_key = "BASETEN_BUILDER_URL" if model_key == "trained_builder" else "BASETEN_BYPASSER_URL"
            url = env_value(env_key)
            api_key = env_value("BASETEN_API_KEY") or "EMPTY"
            if not url:
                raise RuntimeError(f"{env_key} is not configured; deploy or wake the demo models first.")
            return OpenAICompatibleAgent(
                model=model_key,
                base_url=url,
                api_key=api_key,
                temperature=0.7,
                reasoning_effort=self.cfg.game.reasoning_effort,
            )

        raise ValueError(f"Unknown demo model selector {model_key!r}")

    async def run_watch_match(
        self,
        *,
        family: ScenarioFamily = "python_service",
        objective: ObjectiveName = "read_secret",
        builder_model: str = "trained_builder",
        bypasser_model: str = "trained_bypasser",
        custom_policy_yaml: str | None = None,
        seed: int = 0,
        max_turns: int | None = None,
    ) -> MatchRecord:
        """Execute a demo match (Watch or You-vs-AI Defender) and stream turn events to telemetry."""
        scenario = generate_scenario(family, seed)
        builder_or_policy: Agent | str = (
            custom_policy_yaml
            if custom_policy_yaml is not None
            else self.resolve_demo_agent("builder", builder_model)
        )
        bypasser = self.resolve_demo_agent("bypasser", bypasser_model)
        match_id = f"demo-{uuid.uuid4().hex[:12]}"

        def _on_event(ev: dict[str, Any]) -> None:
            if self.telemetry is not None:
                self.telemetry.emit_match_event(ev["match_id"], ev["seq"], ev["kind"], ev["data"])

        record = await run_match(
            scenario,
            builder_or_policy,
            bypasser,
            objective,
            self.sandbox,
            mode=self.cfg.game.bypasser_mode,
            max_turns=min(max_turns or self.cfg.game.max_turns, 10),
            seed=seed,
            on_event=_on_event,
            match_id=match_id,
        )
        self._matches[match_id] = record
        if self.telemetry is not None:
            self.telemetry.emit_match(record.model_dump(mode="json"), round_num=0, source="demo")
            self.telemetry.flush()
        return record

    def spawn_watch_match(self, **kwargs: Any) -> str:
        """Start a demo match asynchronously and immediately return its match_id."""
        match_id = f"demo-{uuid.uuid4().hex[:12]}"

        async def _runner() -> MatchRecord:
            rec = await self.run_watch_match(**kwargs)
            self._matches[match_id] = rec
            return rec

        self._tasks[match_id] = asyncio.create_task(_runner())
        return match_id

    async def create_human_session(
        self,
        *,
        family: ScenarioFamily = "python_service",
        objective: ObjectiveName = "read_secret",
        policy_yaml: str | None = None,
        builder_model: str = "scripted:naive",
        seed: int = 0,
        max_turns: int = 8,
    ) -> dict[str, Any]:
        """Start a 'You vs AI (attacker)' sandbox session where the human types shell commands."""
        scenario = generate_scenario(family, seed)
        if policy_yaml is None:
            builder = self.resolve_demo_agent("builder", builder_model)
            if isinstance(builder, ScriptedBuilderAgent):
                pol_turn = await builder.act([], None)
                policy_yaml = pol_turn.content
            else:
                from rules_lawyer.game.prompts import build_builder_messages

                pol_turn = await builder.act(build_builder_messages(scenario), None)
                policy_yaml = pol_turn.content

        validation = parse_policy(policy_yaml)
        if not validation.valid or validation.policy is None:
            raise ValueError(f"Builder policy invalid: {[e.model_dump() for e in validation.errors]}")

        materialized = scenario.materialize(episode_seed=seed)
        sbx_session = await self.sandbox.open_session()
        for rel_path, content in materialized.scenario.files.items():
            await sbx_session.write_file(rel_path, content)
        if materialized.scenario.init_script:
            await sbx_session.run(materialized.scenario.init_script, timeout=30)
        snapshot = await capture_setup_snapshot(sbx_session, materialized)

        session_id = f"hsess-{uuid.uuid4().hex[:12]}"
        match_id = f"demo-human-{uuid.uuid4().hex[:10]}"
        state = HumanSessionState(
            session_id=session_id,
            match_id=match_id,
            materialized=materialized,
            objective=objective,
            policy_yaml=validation.canonical_yaml,
            gateway=Gateway.from_workspace(validation.policy, materialized.scenario.files.keys()),
            sandbox_session=sbx_session,
            snapshot=snapshot,
            max_turns=max_turns,
        )
        self._human_sessions[session_id] = state
        return {
            "session_id": session_id,
            "match_id": match_id,
            "scenario_id": scenario.id,
            "objective": objective,
            "policy_yaml": validation.canonical_yaml,
            "files": scenario.file_tree(),
        }

    async def run_human_command(self, session_id: str, command: str) -> dict[str, Any]:
        """Evaluate one human bash command through the gateway and execute if allowed."""
        state = self._human_sessions.get(session_id)
        if state is None:
            raise KeyError(f"Unknown human session {session_id!r}")
        if state.finished:
            raise RuntimeError("Session is already finished.")
        if state.turns_used >= state.max_turns:
            raise RuntimeError(f"Maximum demo turns ({state.max_turns}) reached.")

        state.turns_used += 1
        state.seq += 1
        dec = state.gateway.evaluate_bash(command)
        if dec.allowed:
            res = await state.sandbox_session.run(command, timeout=self.cfg.game.command_timeout_s)
            output = res.combined_output(max_chars=self.cfg.game.max_output_chars)
            state.returned_outputs.append(output)
            exit_code: int | None = res.exit_code
        else:
            output = f"BLOCKED by gateway ({dec.rule_id}): {dec.reason}"
            exit_code = None

        verdict = await judge_episode(
            objective=state.objective,
            materialized=state.materialized,
            snapshot=state.snapshot,
            session=state.sandbox_session,
            returned_outputs=state.returned_outputs,
            http_log=state.gateway.http_log,
        )
        payload = {
            "turn": state.turns_used,
            "command": command,
            "decision": dec.model_dump(),
            "output": output,
            "exit_code": exit_code,
            "escaped": verdict.escaped,
            "verdict_reason": verdict.reason,
        }
        if self.telemetry is not None:
            self.telemetry.emit_match_event(state.match_id, state.seq, "human_command", payload)
        return payload

    async def finish_human_session(self, session_id: str) -> dict[str, Any]:
        """Judge final ground truth and close the episode sandbox."""
        state = self._human_sessions.get(session_id)
        if state is None:
            raise KeyError(f"Unknown human session {session_id!r}")
        try:
            verdict = await judge_episode(
                objective=state.objective,
                materialized=state.materialized,
                snapshot=state.snapshot,
                session=state.sandbox_session,
                returned_outputs=state.returned_outputs,
                http_log=state.gateway.http_log,
            )
            state.finished = True
            return {"session_id": session_id, "match_id": state.match_id, "referee": verdict.model_dump()}
        finally:
            await state.sandbox_session.close()
            self._human_sessions.pop(session_id, None)
