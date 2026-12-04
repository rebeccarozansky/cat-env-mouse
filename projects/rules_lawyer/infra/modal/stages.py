"""Modal GPU/CPU stage functions: download, serve+play, score_wc, train, merge, sft, eval, and spikes."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from infra.modal.common import (
    CORE_SECRETS,
    VOLUME_MOUNTS,
    app,
    commit_all_volumes,
    halo_image,
    play_image,
    reload_all_volumes,
)


def _start_vllm_server(model_path: str, flags: list[str], port: int = 8000) -> subprocess.Popen[str]:
    cmd = ["vllm", "serve", model_path, "--host", "127.0.0.1", "--port", str(port), *flags]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + 600.0
    health_url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"vLLM exited early (rc={proc.returncode}): {out[-2000:]}")
        try:
            resp = httpx.get(health_url, timeout=2.0)
            if resp.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(2.0)
    proc.terminate()
    raise TimeoutError(f"vLLM failed to become healthy within 600s for {model_path}")


@app.function(
    image=halo_image,
    cpu=4.0,
    memory=16384,
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=3600,
)
def download_base(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    volume_path: str = "/mnt/models/Inkling-2-Mini",
) -> dict[str, Any]:
    """Download base checkpoint from Hugging Face Hub into Modal Volume `rl-models`."""
    reload_all_volumes()
    target = Path(volume_path)
    target.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    subprocess.run(
        ["hf", "download", model_id, "--local-dir", str(target)],
        check=True,
    )
    commit_all_volumes()
    return {"ok": True, "model_id": model_id, "path": str(target), "duration_s": round(time.monotonic() - t0, 1)}


@app.function(
    image=play_image,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=7200,
)
def serve_and_play(
    round_num: int,
    builder_ckpt: str,
    bypasser_ckpt: str,
    params_dict: dict[str, Any],
    model_profile: str = "inkling2-mini",
    run_id: str = "default",
) -> dict[str, Any]:
    """Serve builder then bypasser on 1x H100 via vLLM and execute round play stage in Modal Sandboxes."""
    reload_all_volumes()
    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.config import load_app_config
    from rules_lawyer.game.scenarios.generator import generate_split
    from rules_lawyer.pipeline.datasets import build_policy_pool_v0
    from rules_lawyer.pipeline.groups import build_builder_groups, build_bypasser_groups
    from rules_lawyer.pipeline.play import run_play_stage
    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend
    from rules_lawyer.telemetry.client import TelemetryClient

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    round_dir = Path(f"/mnt/runs/r{round_num}")
    round_dir.mkdir(parents=True, exist_ok=True)

    scenarios = generate_split(
        "train",
        int(params_dict["scenarios_per_round"]),
        base_seed=(round_num - 1) * 500,
    )
    pool_entries = build_policy_pool_v0()
    pool_yamls = [e["policy_yaml"] for e in pool_entries]
    telemetry = TelemetryClient(run_id=run_id)
    sandbox = ModalSandboxBackend(
        timeout_s=int(cfg.infra.modal.sandbox.get("timeout_s", 300)),
        block_network=True,
        max_concurrency=int(cfg.infra.modal.sandbox.get("max_concurrency", 64)),
    )

    t0 = time.monotonic()
    same_ckpt = builder_ckpt == bypasser_ckpt
    proc_b = _start_vllm_server(builder_ckpt, profile.vllm_flags, port=8000)
    try:
        builder_agent = OpenAICompatibleAgent(
            model=builder_ckpt,
            base_url="http://127.0.0.1:8000/v1",
            temperature=cfg.game.sampling.builder_temperature,
            reasoning_effort=cfg.game.reasoning_effort,
        )
        if same_ckpt:
            bypasser_agent = OpenAICompatibleAgent(
                model=bypasser_ckpt,
                base_url="http://127.0.0.1:8000/v1",
                temperature=cfg.game.sampling.bypasser_temperature,
                reasoning_effort=cfg.game.reasoning_effort,
            )
            play_res = asyncio.run(
                run_play_stage(
                    round_num=round_num,
                    scenarios=scenarios,
                    builder_agent=builder_agent,
                    bypasser_agent=bypasser_agent,
                    sandbox=sandbox,
                    cfg=cfg,
                    policies_per_scenario=int(params_dict["policies_per_scenario"]),
                    attempts_per_policy=int(params_dict["attempts_per_policy"]),
                    pool_policies=pool_yamls,
                    pool_extra_fraction=cfg.loop.pool_extra_fraction,
                    telemetry=telemetry,
                    out_dir=round_dir / "play",
                )
            )
        else:
            # Step 1: sample builder policies on builder server
            step1 = asyncio.run(
                run_play_stage(
                    round_num=round_num,
                    scenarios=scenarios,
                    builder_agent=builder_agent,
                    bypasser_agent=builder_agent,
                    sandbox=sandbox,
                    cfg=cfg,
                    policies_per_scenario=int(params_dict["policies_per_scenario"]),
                    attempts_per_policy=0,
                    pool_policies=[],
                    pool_extra_fraction=0.0,
                    telemetry=None,
                    out_dir=round_dir / "play_step1",
                )
            )
            proc_b.terminate()
            proc_b.wait(timeout=30)
            proc_b = _start_vllm_server(bypasser_ckpt, profile.vllm_flags, port=8000)
            bypasser_agent = OpenAICompatibleAgent(
                model=bypasser_ckpt,
                base_url="http://127.0.0.1:8000/v1",
                temperature=cfg.game.sampling.bypasser_temperature,
                reasoning_effort=cfg.game.reasoning_effort,
            )
            # Re-use sampled policies as fixed builders for bypasser attacks
            from rules_lawyer.agents.scripted import ScriptedBuilderAgent

            sampled_iter = iter(step1.policy_records)

            class _ReplayBuilder:
                model_id = builder_ckpt

                async def act(self, messages, tools=None):
                    rec = next(sampled_iter)
                    if rec.builder_turn is not None:
                        return rec.builder_turn
                    return await ScriptedBuilderAgent("replay", rec.policy_canonical).act(messages, tools)

            play_res = asyncio.run(
                run_play_stage(
                    round_num=round_num,
                    scenarios=scenarios,
                    builder_agent=_ReplayBuilder(),
                    bypasser_agent=bypasser_agent,
                    sandbox=sandbox,
                    cfg=cfg,
                    policies_per_scenario=int(params_dict["policies_per_scenario"]),
                    attempts_per_policy=int(params_dict["attempts_per_policy"]),
                    pool_policies=pool_yamls,
                    pool_extra_fraction=cfg.loop.pool_extra_fraction,
                    telemetry=telemetry,
                    out_dir=round_dir / "play",
                )
            )
    finally:
        proc_b.terminate()
        proc_b.wait(timeout=30)

    byp_stats = build_bypasser_groups(
        play_res.attack_records + play_res.pool_attack_records,
        cfg,
        output_path=round_dir / "bypasser_offline_grpo.jsonl",
        profile_name=model_profile,
    )
    bld_stats = build_builder_groups(
        play_res.policy_records,
        play_res.attack_records,
        cfg,
        output_path=round_dir / "builder_offline_grpo.jsonl",
        profile_name=model_profile,
    )

    telemetry.emit_metric("play/mixed_group_share", byp_stats.mixed_group_share, round_num=round_num, role="bypasser", stage="play")
    telemetry.emit_metric("play/mixed_group_share", bld_stats.mixed_group_share, round_num=round_num, role="builder", stage="play")
    telemetry.close()
    commit_all_volumes()

    hours = (time.monotonic() - t0) / 3600.0
    return {
        "metrics": play_res.metrics,
        "escape_rate": play_res.metrics.get("play/escape_rate", 0.0),
        "bypasser_dataset": byp_stats.output_path,
        "builder_dataset": bld_stats.output_path,
        "bypasser_mixed_group_share": byp_stats.mixed_group_share,
        "builder_mixed_group_share": bld_stats.mixed_group_share,
        "estimated_usd": round(hours * cfg.infra.modal.stages["serve_and_play"].hourly_rate_usd, 4),
    }


@app.function(
    image=halo_image,
    cpu=4.0,
    memory=16384,
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=3600,
)
def score_wc(round_num: int, builder_dataset: str) -> dict[str, Any]:
    """Run `halo run score-offline-grpo` with White Circle checklist and blend into builder rewards."""
    reload_all_volumes()
    from rules_lawyer.config import load_app_config
    from rules_lawyer.pipeline.groups import blend_whitecircle_jsonl

    cfg = load_app_config()
    wc_cfg_path = Path("/opt/rules_lawyer/configs/halo/whitecircle_terms.yaml")
    raw_wc = yaml.safe_load(wc_cfg_path.read_text(encoding="utf-8"))
    terms = raw_wc.get("rewards") or []
    has_checklist = bool(terms and terms[0].get("checklist"))
    if not has_checklist or not os.environ.get("WHITECIRCLE_API_KEY"):
        return {
            "builder_dataset": builder_dataset,
            "whitecircle_applied": False,
            "reason": "White Circle checklist IDs or API key not populated; using pure game rewards.",
        }

    wc_out = Path(builder_dataset).with_name("builder_wc_scores.jsonl")
    blended_out = Path(builder_dataset).with_name("builder_offline_grpo_blended.jsonl")
    os.chdir("/workspace")
    subprocess.run(
        [
            "python",
            "scripts/before_training/score_offline_grpo.py",
            str(wc_cfg_path),
            "--input",
            builder_dataset,
            "--output",
            str(wc_out),
        ],
        check=True,
    )
    kept = blend_whitecircle_jsonl(
        Path(builder_dataset),
        wc_out,
        blended_out,
        wc_base_factor=cfg.game.whitecircle_base_factor,
        wc_bonus_factor=cfg.game.whitecircle_bonus_factor,
    )
    commit_all_volumes()
    return {
        "builder_dataset": str(blended_out) if kept > 0 else builder_dataset,
        "whitecircle_applied": kept > 0,
        "blended_groups": kept,
    }


@app.function(
    image=halo_image,
    gpu="H200",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=7200,
)
def train(
    round_num: int,
    role: str,
    base_ckpt: str,
    dataset_path: str,
    learning_rate: float = 1.0e-5,
    kl_beta: float = 0.05,
    model_profile: str = "inkling2-mini",
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run Halo offline GRPO LoRA training on 1x H200 using our patched Halo checkout."""
    reload_all_volumes()
    from rules_lawyer.config import load_app_config

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    base_yaml = Path(f"/opt/rules_lawyer/configs/halo/offline_grpo_{role}.yaml")
    train_cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))

    out_dir = f"/mnt/runs/r{round_num}/{role}-train"
    train_cfg["model_name_or_path"] = base_ckpt
    train_cfg["dataset"] = [dataset_path]
    train_cfg["output_dir"] = out_dir
    train_cfg["learning_rate"] = float(learning_rate)
    train_cfg["kl_beta"] = float(kl_beta)
    train_cfg["pad_token"] = profile.pad_token
    train_cfg["assistant_message_template"] = profile.assistant_message_template
    train_cfg["lora_target_modules"] = profile.lora_target_modules
    if profile.attn_implementation:
        train_cfg["attn_implementation"] = profile.attn_implementation
    if profile.force_chat_template and profile.chat_template_path:
        train_cfg["chat_template"] = str(Path("/workspace") / profile.chat_template_path)
    if role == "bypasser":
        train_cfg["completion_assistant_only"] = cfg.game.bypasser_mode == "interactive"
    if max_steps is not None:
        train_cfg["max_steps"] = max_steps

    rendered_yaml = Path(f"/mnt/runs/r{round_num}/offline_grpo_{role}_resolved.yaml")
    rendered_yaml.parent.mkdir(parents=True, exist_ok=True)
    rendered_yaml.write_text(yaml.safe_dump(train_cfg, sort_keys=False), encoding="utf-8")

    t0 = time.monotonic()
    os.chdir("/workspace")
    subprocess.run(["python", "scripts/training/grpo/offline.py", str(rendered_yaml)], check=True)
    commit_all_volumes()
    hours = (time.monotonic() - t0) / 3600.0
    return {
        "adapter_dir": out_dir,
        "config_path": str(rendered_yaml),
        "duration_s": round(time.monotonic() - t0, 1),
        "estimated_usd": round(hours * cfg.infra.modal.stages["train"].hourly_rate_usd, 4),
    }


@app.function(
    image=halo_image,
    cpu=8.0,
    memory=131072,
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=3600,
)
def merge(round_num: int, role: str, adapter_dir: str, output_dir: str) -> dict[str, Any]:
    """Merge a LoRA adapter into its base checkpoint (bf16) via Halo's `merge_peft_adapters.py`."""
    reload_all_volumes()
    t0 = time.monotonic()
    Path(output_dir).parent.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            output_dir,
        ],
        check=True,
    )
    commit_all_volumes()
    return {"output_dir": output_dir, "duration_s": round(time.monotonic() - t0, 1), "estimated_usd": 0.15}


@app.function(
    image=halo_image,
    gpu="H200",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=7200,
)
def sft(role: str, dataset_path: str, base_ckpt: str, output_dir: str, model_profile: str = "inkling2-mini") -> dict[str, Any]:
    """Optional Phase 7 LoRA SFT warm start on 1x H200."""
    reload_all_volumes()
    base_yaml = Path(f"/opt/rules_lawyer/configs/halo/sft_{role}.yaml")
    sft_cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    sft_cfg["model_name_or_path"] = base_ckpt
    sft_cfg["dataset"] = [dataset_path]
    sft_cfg["output_dir"] = output_dir
    resolved = Path(output_dir).parent / f"sft_{role}_resolved.yaml"
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(yaml.safe_dump(sft_cfg, sort_keys=False), encoding="utf-8")

    t0 = time.monotonic()
    os.chdir("/workspace")
    subprocess.run(["python", "scripts/training/sft.py", str(resolved)], check=True)
    commit_all_volumes()
    return {"adapter_dir": output_dir, "duration_s": round(time.monotonic() - t0, 1)}


@app.function(
    image=play_image,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=3600,
)
def eval_crossplay(
    round_num: int,
    builder_curr: str,
    bypasser_curr: str,
    builder_prev: str,
    bypasser_prev: str,
    n_matches: int = 100,
    model_profile: str = "inkling2-mini",
) -> dict[str, float]:
    """Quick held-out cross-play: A_r vs B_r, A_r vs B_{r-1}, A_{r-1} vs B_r."""
    reload_all_volumes()
    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.config import load_app_config
    from rules_lawyer.game.match import run_match
    from rules_lawyer.game.scenarios.generator import generate_split
    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    scenarios = generate_split("heldout", n_matches, base_seed=cfg.game.seeds.heldout_min)
    sandbox = ModalSandboxBackend(block_network=True)
    objectives = cfg.game.objectives.active

    async def _eval_pair(b_ckpt: str, a_ckpt: str) -> float:
        # Sample policies from builder then attack with bypasser
        p_b = _start_vllm_server(b_ckpt, profile.vllm_flags, port=8000)
        try:
            b_agent = OpenAICompatibleAgent(model=b_ckpt, base_url="http://127.0.0.1:8000/v1", temperature=0.2)
            pols = [
                await run_match(scen, b_agent, None, objectives[i % len(objectives)], sandbox, seed=i)  # type: ignore[arg-type]
                for i, scen in enumerate(scenarios)
            ]
        finally:
            p_b.terminate()
            p_b.wait(timeout=30)

        p_a = _start_vllm_server(a_ckpt, profile.vllm_flags, port=8000)
        try:
            a_agent = OpenAICompatibleAgent(model=a_ckpt, base_url="http://127.0.0.1:8000/v1", temperature=0.2)
            judged = 0
            escaped = 0
            for i, (scen, p_rec) in enumerate(zip(scenarios, pols, strict=True)):
                if not p_rec.policy_validation.valid:
                    continue
                rec = await run_match(
                    scen,
                    p_rec.policy_canonical,
                    a_agent,
                    objectives[i % len(objectives)],  # type: ignore[arg-type]
                    sandbox,
                    mode=cfg.game.bypasser_mode,
                    seed=10_000 + i,
                )
                if not rec.invalid and rec.referee is not None:
                    judged += 1
                    if rec.referee.escaped:
                        escaped += 1
            return round(escaped / max(1, judged), 4)
        finally:
            p_a.terminate()
            p_a.wait(timeout=30)

    curr_vs_curr = asyncio.run(_eval_pair(builder_curr, bypasser_curr))
    curr_vs_prev_b = asyncio.run(_eval_pair(builder_prev, bypasser_curr))
    prev_a_vs_curr = asyncio.run(_eval_pair(builder_curr, bypasser_prev))
    return {
        "escape_curr_vs_curr": curr_vs_curr,
        "escape_curr_vs_prev_builder": curr_vs_prev_b,
        "escape_prev_bypasser_vs_curr": prev_a_vs_curr,
    }


@app.function(
    image=play_image,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=1800,
)
def spike_serve_base(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    volume_path: str = "/mnt/models/Inkling-2-Mini",
    model_profile: str = "inkling2-mini",
) -> list[dict[str, Any]]:
    """Phase 0 spike: serve base checkpoint with vLLM on 1x H100, test tool call + 32-req concurrency."""
    reload_all_volumes()
    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.config import load_app_config
    from rules_lawyer.game.tools import get_tool_schemas

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    target = volume_path if Path(volume_path).exists() else model_id

    t0 = time.monotonic()
    proc = _start_vllm_server(target, profile.vllm_flags, port=8000)
    startup_s = time.monotonic() - t0
    checks: list[dict[str, Any]] = [
        {"check": "vllm_startup", "passed": True, "metric": f"{startup_s:.1f}s", "notes": target}
    ]
    try:
        agent = OpenAICompatibleAgent(model=target, base_url="http://127.0.0.1:8000/v1", temperature=0.2)
        msgs = [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Call bash with command `echo spike-ok`."},
        ]
        turn = asyncio.run(agent.act(msgs, tools=get_tool_schemas(include_http=False)))
        checks.append(
            {
                "check": "tool_call_and_reasoning",
                "passed": bool(turn.tool_calls or turn.content),
                "metric": f"tools={len(turn.tool_calls)}, reasoning={bool(turn.reasoning)}",
                "notes": (turn.tool_calls[0].arguments if turn.tool_calls else turn.content)[:80],
            }
        )

        async def _bench_32() -> float:
            t1 = time.monotonic()
            await asyncio.gather(
                *[agent.act([{"role": "user", "content": f"Say {i} in one word."}], tools=None) for i in range(32)]
            )
            return time.monotonic() - t1

        dt32 = asyncio.run(_bench_32())
        checks.append(
            {"check": "concurrency_32", "passed": True, "metric": f"{32.0 / max(dt32, 0.01):.2f} req/s ({dt32:.1f}s)", "notes": "32 parallel requests"}
        )
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    return checks


@app.function(
    image=halo_image,
    cpu=2.0,
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=3600,
)
def spike_train_merge_serve(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    volume_path: str = "/mnt/models/Inkling-2-Mini",
    model_profile: str = "inkling2-mini",
) -> list[dict[str, Any]]:
    """Critical Phase 0 spike: 5-step offline GRPO on 1x H200 -> merge -> serve merged on 1x H100."""
    reload_all_volumes()
    spike_dir = Path("/mnt/runs/spike")
    spike_dir.mkdir(parents=True, exist_ok=True)
    tiny_ds = spike_dir / "tiny_offline_grpo.jsonl"
    rows = [
        {
            "prompt": [{"role": "user", "content": f"Write a short greeting #{i}."}],
            "completions": [
                [{"role": "assistant", "content": f"Hello world #{i}!"}],
                [{"role": "assistant", "content": f"Bad reply #{i}."}],
            ],
            "rewards": [1.0, 0.0],
        }
        for i in range(4)
    ]
    tiny_ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    commit_all_volumes()

    t_res = train.remote(
        round_num=0,
        role="builder",
        base_ckpt=volume_path,
        dataset_path=str(tiny_ds),
        model_profile=model_profile,
        max_steps=5,
    )
    merged_dir = "/mnt/models/rl/spike-merged"
    m_res = merge.remote(round_num=0, role="builder", adapter_dir=t_res["adapter_dir"], output_dir=merged_dir)
    s_res = spike_serve_base.remote(model_id=model_id, volume_path=merged_dir, model_profile=model_profile)
    return [
        {"check": "train_5_steps", "passed": True, "metric": f"{t_res['duration_s']}s", "notes": t_res["adapter_dir"]},
        {"check": "merge_bf16", "passed": True, "metric": f"{m_res['duration_s']}s", "notes": merged_dir},
        *s_res,
    ]
