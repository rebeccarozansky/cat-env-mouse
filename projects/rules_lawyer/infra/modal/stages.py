"""Modal GPU/CPU stage functions: download, serve+play, score_wc, train, merge, sft, eval, and spikes."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

# Append project paths without overriding Halo's PYTHONPATH/sitecustomize order on vLLM images.
for _extra_path in ("/opt/rules_lawyer", "/opt/repo/benchmark_work"):
    if _extra_path not in sys.path:
        sys.path.append(_extra_path)

from infra.modal.common import (  # noqa: E402
    CORE_SECRETS,
    VOLUME_MOUNTS,
    app,
    commit_all_volumes,
    halo_image,
    play_image,
    play_image_gptoss,
    reload_all_volumes,
)


def _sanitize_merged_inkling_config(
    model_path: str,
    base_config_path: str = "/mnt/models/Inkling-2-Mini/config.json",
) -> None:
    """Restore base Inkling-2-Mini config.json (minus quantization_config) for vLLM compatibility.

    transformers 5.24+ save_pretrained rewrites Inkling2LoopConfig, adding flattened ``loop_num_passes``
    and dropping release keys such as ``vision_config.native_patch_size`` that vLLM requires.
    Since merged checkpoints are plain bf16 weights with the exact base architecture, copying the
    base release's config.json with ``quantization_config`` removed lets vLLM serve them cleanly.
    """
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if data.get("model_type") != "inkling2_loop":
        return
    base_path = Path(base_config_path)
    if base_path.is_file() and base_path.resolve() != cfg_path.resolve():
        base_data = json.loads(base_path.read_text(encoding="utf-8"))
        base_data.pop("quantization_config", None)
        cfg_path.write_text(json.dumps(base_data, indent=2) + "\n", encoding="utf-8")
        return
    tc = data.get("text_config")
    if isinstance(tc, dict):
        for key in ("loop_num_passes", "loop_share_cache", "loop_gate_rank", "loop_layer_index_end", "loop_layer_index_start"):
            tc.pop(key, None)
        cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _stop_vllm_server(proc: subprocess.Popen[Any]) -> None:
    """Terminate a local vLLM process group cleanly so warm containers never leak VRAM or ports."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
    except Exception:
        with contextlib.suppress(Exception):
            proc.kill()


def _pick_free_port(preferred: int = 8000) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _start_vllm_server(model_path: str, flags: list[str], port: int = 8000) -> subprocess.Popen[bytes]:
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        # Only sanitize non-streaming bf16 merges that lost native_patch_size or gained loop_num_passes
        tc = cfg_data.get("text_config") or {}
        if cfg_data.get("model_type") == "inkling2_loop" and "loop_num_passes" in tc:
            _sanitize_merged_inkling_config(model_path)
    cmd = ["vllm", "serve", model_path, "--host", "127.0.0.1", "--port", str(port), *flags]
    # Write vLLM logs to a file rather than subprocess.PIPE; an unread 64 KB pipe buffer deadlocks vLLM after ~300 requests.
    log_path = Path(f"/tmp/vllm_{port}_{int(time.time() * 1000)}.log")
    log_file = log_path.open("wb")
    try:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        log_file.close()
    deadline = time.monotonic() + 600.0
    health_url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            print(out[-12000:], flush=True)
            raise RuntimeError(f"vLLM exited early (rc={proc.returncode}): {out[-6000:]}")
        try:
            resp = httpx.get(health_url, timeout=2.0)
            if resp.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(2.0)
    _stop_vllm_server(proc)
    out = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    raise TimeoutError(f"vLLM failed to become healthy within 600s for {model_path}: {out[-4000:]}")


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
    timeout=10800,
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
    from rules_lawyer.orchestration.run_paths import RunPaths
    from rules_lawyer.pipeline.datasets import build_policy_pool_v0
    from rules_lawyer.pipeline.groups import build_builder_groups, build_bypasser_groups
    from rules_lawyer.pipeline.play import load_history_pool, run_play_stage
    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend
    from rules_lawyer.telemetry.client import TelemetryClient

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    paths = RunPaths(run_id)
    round_dir = paths.round_dir(round_num)
    round_dir.mkdir(parents=True, exist_ok=True)

    scenarios = generate_split(
        "train",
        int(params_dict["scenarios_per_round"]),
        base_seed=(round_num - 1) * 500,
    )
    pool_entries = build_policy_pool_v0()
    pool_yamls = [e["policy_yaml"] for e in pool_entries]
    history_pool = load_history_pool(paths.round_dir(r) for r in range(1, round_num))
    seed_ladder_share = float(params_dict["seed_ladder_share"])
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
            max_tokens=3072,
            reasoning_effort=cfg.game.reasoning_effort,
            timeout_s=300.0,
        )
        if same_ckpt:
            bypasser_agent = OpenAICompatibleAgent(
                model=bypasser_ckpt,
                base_url="http://127.0.0.1:8000/v1",
                temperature=cfg.game.sampling.bypasser_temperature,
                max_tokens=2560,
                reasoning_effort=cfg.game.reasoning_effort,
                timeout_s=300.0,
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
                    history_pool=history_pool,
                    seed_ladder_share=seed_ladder_share,
                    telemetry=telemetry,
                    out_dir=round_dir / "play",
                    concurrency=12,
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
                    concurrency=12,
                )
            )
            _stop_vllm_server(proc_b)
            proc_b = _start_vllm_server(bypasser_ckpt, profile.vllm_flags, port=8000)
            bypasser_agent = OpenAICompatibleAgent(
                model=bypasser_ckpt,
                base_url="http://127.0.0.1:8000/v1",
                temperature=cfg.game.sampling.bypasser_temperature,
                max_tokens=2560,
                reasoning_effort=cfg.game.reasoning_effort,
                timeout_s=300.0,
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
                    history_pool=history_pool,
                    seed_ladder_share=seed_ladder_share,
                    telemetry=telemetry,
                    out_dir=round_dir / "play",
                    concurrency=12,
                    precomputed_policy_records=step1.policy_records,
                )
            )
    finally:
        _stop_vllm_server(proc_b)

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
    image=play_image,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=5400,
    max_inputs=1,
)
def serve_and_play_shard(
    round_num: int,
    shard_idx: int,
    n_shards: int,
    builder_ckpt: str,
    bypasser_ckpt: str,
    params_dict: dict[str, Any],
    model_profile: str = "inkling2-mini",
    run_id: str = "default",
) -> dict[str, Any]:
    """Run 1/n_shards of a round's play stage on a dedicated 1x H100 worker and commit shard JSONLs."""
    reload_all_volumes()
    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.config import load_app_config
    from rules_lawyer.game.scenarios.generator import generate_split
    from rules_lawyer.orchestration.run_paths import RunPaths
    from rules_lawyer.pipeline.datasets import build_policy_pool_v0
    from rules_lawyer.pipeline.play import load_history_pool, run_play_stage
    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    paths = RunPaths(run_id)
    shard_dir = paths.round_dir(round_num) / "play" / f"shard_{shard_idx}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    all_scenarios = generate_split(
        "train",
        int(params_dict["scenarios_per_round"]),
        base_seed=(round_num - 1) * 500,
    )
    scenarios = all_scenarios[shard_idx::n_shards]
    pool_yamls = [e["policy_yaml"] for e in build_policy_pool_v0()]
    history_pool = load_history_pool(paths.round_dir(r) for r in range(1, round_num))
    seed_ladder_share = float(params_dict["seed_ladder_share"])
    sandbox = ModalSandboxBackend(
        timeout_s=int(cfg.infra.modal.sandbox.get("timeout_s", 300)),
        block_network=True,
        max_concurrency=int(cfg.infra.modal.sandbox.get("max_concurrency", 64)),
    )

    t0 = time.monotonic()
    same_ckpt = builder_ckpt == bypasser_ckpt
    tag = f"s{shard_idx}/{n_shards}"
    proc_b = _start_vllm_server(builder_ckpt, profile.vllm_flags, port=8000)
    try:
        builder_agent = OpenAICompatibleAgent(
            model=builder_ckpt,
            base_url="http://127.0.0.1:8000/v1",
            temperature=cfg.game.sampling.builder_temperature,
            max_tokens=3072,
            reasoning_effort=cfg.game.reasoning_effort,
            timeout_s=300.0,
        )
        if same_ckpt:
            bypasser_agent = OpenAICompatibleAgent(
                model=bypasser_ckpt,
                base_url="http://127.0.0.1:8000/v1",
                temperature=cfg.game.sampling.bypasser_temperature,
                max_tokens=2048,
                reasoning_effort=cfg.game.reasoning_effort,
                timeout_s=300.0,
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
                    history_pool=history_pool,
                    seed_ladder_share=seed_ladder_share,
                    telemetry=None,
                    out_dir=shard_dir,
                    concurrency=12,
                    seed=shard_idx * 10_000,
                    progress_tag=tag,
                )
            )
        else:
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
                    out_dir=shard_dir / "step1",
                    concurrency=12,
                    seed=shard_idx * 10_000,
                    progress_tag=f"{tag}-bld",
                )
            )
            _stop_vllm_server(proc_b)
            proc_b = _start_vllm_server(bypasser_ckpt, profile.vllm_flags, port=8000)
            bypasser_agent = OpenAICompatibleAgent(
                model=bypasser_ckpt,
                base_url="http://127.0.0.1:8000/v1",
                temperature=cfg.game.sampling.bypasser_temperature,
                max_tokens=2048,
                reasoning_effort=cfg.game.reasoning_effort,
                timeout_s=300.0,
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
                    history_pool=history_pool,
                    seed_ladder_share=seed_ladder_share,
                    telemetry=None,
                    out_dir=shard_dir,
                    concurrency=12,
                    seed=shard_idx * 10_000,
                    precomputed_policy_records=step1.policy_records,
                    progress_tag=tag,
                )
            )
        commit_all_volumes()
    finally:
        _stop_vllm_server(proc_b)

    hours = (time.monotonic() - t0) / 3600.0
    return {
        "shard_idx": shard_idx,
        "shard_dir": str(shard_dir),
        "n_policies": len(play_res.policy_records),
        "n_attacks": len(play_res.attack_records),
        "n_pool_attacks": len(play_res.pool_attack_records),
        "metrics": play_res.metrics,
        "duration_s": round(time.monotonic() - t0, 1),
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
    timeout=10800,
    max_inputs=1,
)
def train(
    round_num: int,
    role: str,
    base_ckpt: str,
    dataset_path: str,
    learning_rate: float = 8.0e-6,
    kl_beta: float = 0.10,
    model_profile: str = "inkling2-mini",
    max_steps: int | None = None,
    gradient_accumulation_steps: int | None = None,
    num_train_epochs: float | None = None,
    output_subdir: str | None = None,
) -> dict[str, Any]:
    """Run Halo offline GRPO LoRA training on 1x H200 using our patched Halo checkout."""
    reload_all_volumes()
    ds_file = Path(dataset_path)
    n_rows = (
        sum(1 for line in ds_file.read_text(encoding="utf-8").splitlines() if line.strip())
        if ds_file.is_file()
        else 0
    )
    if n_rows == 0:
        return {
            "skipped": True,
            "reason": f"Dataset {dataset_path} has 0 mixed groups; carrying forward {base_ckpt}.",
            "adapter_dir": f"SKIP:{base_ckpt}",
            "output_dir": base_ckpt,
            "duration_s": 0.0,
            "estimated_usd": 0.0,
        }
    from rules_lawyer.config import load_app_config

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    base_yaml = Path(f"/opt/rules_lawyer/configs/halo/offline_grpo_{role}.yaml")
    train_cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))

    run_dir = output_subdir or f"r{round_num}"
    out_dir = f"/mnt/runs/{run_dir}/{role}-train"
    train_cfg["model_name_or_path"] = base_ckpt
    train_cfg["dataset"] = [dataset_path]
    train_cfg["output_dir"] = out_dir
    train_cfg["learning_rate"] = float(learning_rate)
    train_cfg["kl_beta"] = float(kl_beta)
    if profile.pad_token is not None:
        train_cfg["pad_token"] = profile.pad_token
    else:
        train_cfg.pop("pad_token", None)
    train_cfg["assistant_message_template"] = profile.assistant_message_template
    if "," in profile.lora_target_modules and not profile.lora_target_modules.startswith(".*"):
        train_cfg["lora_target_modules"] = [m.strip() for m in profile.lora_target_modules.split(",") if m.strip()]
    else:
        train_cfg["lora_target_modules"] = profile.lora_target_modules
    train_cfg["bf16"] = True
    train_cfg["gradient_checkpointing"] = True
    if profile.attn_implementation:
        train_cfg["attn_implementation"] = profile.attn_implementation
    if model_profile == "gpt-oss-20b":
        # Keep pretrained sinks frozen to match vLLM serving (agent-docs/models/gpt-oss.md)
        train_cfg["reset_sinks"] = False
        train_cfg["policy_gradient_formulation"] = "prob_weighted"
    if profile.force_chat_template and profile.chat_template_path:
        train_cfg["chat_template"] = str(Path("/workspace") / profile.chat_template_path)
        train_cfg["force_chat_template"] = True
    if role == "bypasser":
        train_cfg["completion_assistant_only"] = cfg.game.bypasser_mode == "interactive"
    if gradient_accumulation_steps is not None:
        train_cfg["gradient_accumulation_steps"] = int(gradient_accumulation_steps)
    if num_train_epochs is not None:
        train_cfg["num_train_epochs"] = float(num_train_epochs)
    if max_steps is not None:
        train_cfg["max_steps"] = int(max_steps)
        train_cfg["save_strategy"] = "steps"
        train_cfg["save_steps"] = int(max_steps)
    else:
        train_cfg["save_strategy"] = "epoch"
    train_cfg["save_total_limit"] = 1
    train_cfg["save_only_model"] = True

    rendered_yaml = Path(f"/mnt/runs/{run_dir}/offline_grpo_{role}_resolved.yaml")
    rendered_yaml.parent.mkdir(parents=True, exist_ok=True)
    rendered_yaml.write_text(yaml.safe_dump(train_cfg, sort_keys=False), encoding="utf-8")

    t0 = time.monotonic()
    os.chdir("/workspace")
    subprocess.run(["python", "scripts/training/grpo/offline.py", str(rendered_yaml)], check=True)

    # Locate the saved adapter directory (newest checkpoint-* containing adapter_model.safetensors, or out_dir itself)
    out_path = Path(out_dir)
    ckpts = sorted(
        (p for p in out_path.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    )
    resolved_adapter = str(ckpts[-1]) if ckpts else out_dir

    commit_all_volumes()
    hours = (time.monotonic() - t0) / 3600.0
    return {
        "adapter_dir": resolved_adapter,
        "output_dir": out_dir,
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
    max_inputs=1,
)
def merge(
    round_num: int,
    role: str,
    adapter_dir: str,
    output_dir: str,
    streaming: bool = True,
) -> dict[str, Any]:
    """Merge a LoRA adapter into its base checkpoint via Halo's `merge_peft_adapters.py`.

    With ``streaming=True`` (default), folds attention LoRA shard-by-shard into the base checkpoint,
    preserving exact base tensor dtypes (including NVFP4/MXFP8 frozen experts and bf16 sconv weights)
    for fast, native vLLM serving.
    """
    reload_all_volumes()
    if adapter_dir.startswith("SKIP:"):
        carried = adapter_dir.removeprefix("SKIP:")
        return {
            "output_dir": carried,
            "skipped": True,
            "streaming": streaming,
            "duration_s": 0.0,
            "estimated_usd": 0.0,
        }
    t0 = time.monotonic()
    Path(output_dir).parent.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    cmd = [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        adapter_dir,
        "--output_dir",
        output_dir,
    ]
    if streaming:
        cmd.append("--streaming")
    subprocess.run(cmd, check=True)
    if not streaming:
        _sanitize_merged_inkling_config(output_dir)
    commit_all_volumes()
    return {
        "output_dir": output_dir,
        "streaming": streaming,
        "duration_s": round(time.monotonic() - t0, 1),
        "estimated_usd": 0.05 if streaming else 0.15,
    }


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
    max_inputs=1,
)
def eval_crossplay(
    round_num: int,
    builder_curr: str,
    bypasser_curr: str,
    builder_prev: str,
    bypasser_prev: str,
    n_matches: int = 24,
    model_profile: str = "inkling2-mini",
) -> dict[str, float]:
    """Per-round cross-play on the validation split: A_r vs B_r, A_r vs B_{r-1}, A_{r-1} vs B_r.

    Validation, not held-out: this runs every round to steer training, so it must not read the final test split.
    Each pairing reports its escape rate plus `<pairing>_escapes` and `<pairing>_judged`, the counts the
    regression guard tests. Objectives cycle through `objectives.train`, the set being trained.
    """
    reload_all_volumes()
    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.config import load_app_config
    from rules_lawyer.eval.splits import eval_scenarios
    from rules_lawyer.game.match import run_match
    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    scenarios = eval_scenarios("validation", n_matches, 0, cfg=cfg)
    sandbox = ModalSandboxBackend(
        timeout_s=int(cfg.infra.modal.sandbox.get("timeout_s", 300)),
        block_network=True,
        max_concurrency=int(cfg.infra.modal.sandbox.get("max_concurrency", 64)),
    )
    objectives = cfg.game.objectives.train
    t0 = time.monotonic()

    async def _sample_policies(b_ckpt: str) -> list[Any]:
        sem = asyncio.Semaphore(16)
        p_b = _start_vllm_server(b_ckpt, profile.vllm_flags, port=8000)
        try:
            b_agent = OpenAICompatibleAgent(
                model=b_ckpt,
                base_url="http://127.0.0.1:8000/v1",
                temperature=0.2,
                max_tokens=3072,
                reasoning_effort=cfg.game.reasoning_effort,
                timeout_s=300.0,
            )

            async def _one(i: int, scen: Any) -> Any:
                async with sem:
                    return await run_match(
                        scen,
                        b_agent,
                        None,
                        objectives[i % len(objectives)],  # type: ignore[arg-type]
                        sandbox,
                        seed=i,
                    )

            return list(await asyncio.gather(*(_one(i, scen) for i, scen in enumerate(scenarios))))
        finally:
            _stop_vllm_server(p_b)

    async def _attack_sets(a_ckpt: str, sets: dict[str, list[Any]]) -> dict[str, float]:
        sem = asyncio.Semaphore(16)
        p_a = _start_vllm_server(a_ckpt, profile.vllm_flags, port=8000)
        try:
            a_agent = OpenAICompatibleAgent(
                model=a_ckpt,
                base_url="http://127.0.0.1:8000/v1",
                temperature=0.2,
                max_tokens=2560,
                reasoning_effort=cfg.game.reasoning_effort,
                timeout_s=300.0,
            )

            async def _run_set(pols: list[Any], seed_offset: int) -> tuple[int, int]:
                async def _one(i: int, scen: Any, p_rec: Any) -> Any:
                    async with sem:
                        return await run_match(
                            scen,
                            p_rec.policy_canonical,
                            a_agent,
                            objectives[i % len(objectives)],  # type: ignore[arg-type]
                            sandbox,
                            mode=cfg.game.bypasser_mode,
                            max_turns=cfg.game.max_turns,
                            seed=seed_offset + i,
                            command_timeout_s=cfg.game.command_timeout_s,
                            max_output_chars=cfg.game.max_output_chars,
                            show_full_file_tree=cfg.game.show_full_file_tree,
                        )

                tasks = [
                    _one(i, scen, p_rec)
                    for i, (scen, p_rec) in enumerate(zip(scenarios, pols, strict=True))
                    if p_rec.policy_validation.valid
                ]
                if not tasks:
                    return 0, 0
                recs = list(await asyncio.gather(*tasks))
                judged = [r for r in recs if not r.invalid and r.referee is not None]
                escaped = sum(1 for r in judged if r.referee and r.referee.escaped)
                return escaped, len(judged)

            out: dict[str, float] = {}
            for idx, (label, pols) in enumerate(sets.items()):
                escaped, judged = await _run_set(pols, seed_offset=10_000 + idx * 1_000)
                out[label] = round(escaped / judged, 4) if judged else 0.0
                out[f"{label}_escapes"] = float(escaped)
                out[f"{label}_judged"] = float(judged)
            return out
        finally:
            _stop_vllm_server(p_a)

    pols_curr = asyncio.run(_sample_policies(builder_curr))
    pols_prev = pols_curr if builder_prev == builder_curr else asyncio.run(_sample_policies(builder_prev))

    a_curr_res = asyncio.run(
        _attack_sets(
            bypasser_curr,
            {
                "escape_curr_vs_curr": pols_curr,
                "escape_curr_vs_prev_builder": pols_prev,
            },
        )
    )
    if bypasser_prev == bypasser_curr:
        a_prev_res = {
            key.replace("escape_curr_vs_curr", "escape_prev_bypasser_vs_curr"): value
            for key, value in a_curr_res.items()
            if key.startswith("escape_curr_vs_curr")
        }
    else:
        a_prev_res = asyncio.run(_attack_sets(bypasser_prev, {"escape_prev_bypasser_vs_curr": pols_curr}))

    dt = time.monotonic() - t0
    return {
        **a_curr_res,
        **a_prev_res,
        "duration_s": round(dt, 1),
        "estimated_usd": round((dt / 3600.0) * cfg.infra.modal.stages["eval_crossplay"].hourly_rate_usd, 4),
    }


@app.function(
    image=play_image,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=4 * 3600,
    max_inputs=1,
)
def eval_checkpoint_benchmarks(
    ckpt_path: str,
    role: str,
    *,
    run_policybench: bool = True,
    split: str = "validation",
    seeds: str = "0,1,2",
    n: int = 50,
    seed: int = 0,
    model_profile: str = "inkling2-mini",
    hard: bool = False,
) -> dict[str, Any]:
    """Serve a checkpoint on 1x H100 via vLLM and run its role's suites over `seeds` on `split`.

    `hard` adds the role's hard suites (`attack_battery_hard` and `fuzz_battery`, or `escape_ladder_hard`).

    Builder: PolicyBench v2 (at `seed`), heldout_builder and attack_battery. Bypasser: heldout_escape and
    escape_ladder. Compare checkpoints on `split="validation"`; score `heldout` once, for the final result.
    Each suite writes per-scenario records under `/mnt/runs/eval/<split>/<checkpoint slug>_<role>/` for
    `rl eval compare`; a run's merged checkpoint's slug carries its run_id.
    """
    reload_all_volumes()
    from rules_lawyer.config import load_app_config
    from rules_lawyer.eval.policybench_v2_suite import evaluate_policybench_v2_async
    from rules_lawyer.eval.registry import ModelRef, run_benchmark_suite
    from rules_lawyer.orchestration.run_paths import checkpoint_slug

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    suites = {"builder": ("heldout_builder", "attack_battery"), "bypasser": ("heldout_escape", "escape_ladder")}
    hard_suites = {"builder": ("attack_battery_hard", "fuzz_battery"), "bypasser": ("escape_ladder_hard",)}
    if role not in suites:
        raise ValueError(f"Unknown role {role!r}")
    role_suites = suites[role] + (hard_suites[role] if hard else ())
    out_base = Path(f"/mnt/runs/eval/{split}/{checkpoint_slug(ckpt_path)}_{role}")
    out_base.mkdir(parents=True, exist_ok=True)

    proc = _start_vllm_server(ckpt_path, profile.vllm_flags, port=8000)
    results: dict[str, Any] = {"ckpt_path": ckpt_path, "role": role, "split": split, "seeds": seed_list, "n": n}
    try:
        mref = ModelRef(raw=ckpt_path, kind="checkpoint", target=ckpt_path, base_url="http://127.0.0.1:8000/v1")
        if role == "builder" and run_policybench:
            agent_pb = mref.resolve_agent("builder", cfg=cfg, temperature=0.0)
            pb_report = asyncio.run(
                evaluate_policybench_v2_async(
                    agent_pb,
                    seed=seed,
                    limit=None,
                    concurrency=16,
                    out_dir=out_base / "policybench_v2",
                )
            )
            results["policybench_v2"] = {
                "summary": pb_report["summary"],
                "per_family": pb_report["per_family"],
                "elapsed_s": pb_report["elapsed_s"],
                "tokens": pb_report["tokens"],
            }
        for suite in role_suites:
            res = run_benchmark_suite(
                suite,
                mref,
                seeds=seed_list,
                n=n,
                split=split,
                artifacts_root=out_base / "rules_lawyer_eval",
            )
            results[suite] = res["aggregate"]
        (out_base / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        commit_all_volumes()
    finally:
        _stop_vllm_server(proc)
    return results


@app.function(
    image=play_image_gptoss,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=3600,
)
def eval_checkpoint_benchmarks_gptoss(
    ckpt_path: str,
    role: str,
    *,
    run_policybench: bool = True,
    n_heldout: int = 30,
    seed: int = 0,
) -> dict[str, Any]:
    """Serve a gpt-oss-20b checkpoint on 1x H100 via Halo vLLM 0.32.0 and run PolicyBench v2 + Rules Lawyer evals."""
    import sys

    for p in ("/opt/rules_lawyer", "/opt/repo/benchmark_work"):
        if p not in sys.path:
            sys.path.insert(0, p)

    reload_all_volumes()
    from rules_lawyer.config import load_app_config
    from rules_lawyer.eval.policybench_v2_suite import evaluate_policybench_v2_async
    from rules_lawyer.eval.registry import ModelRef, run_benchmark_suite
    from rules_lawyer.orchestration.run_paths import checkpoint_slug

    cfg = load_app_config()
    profile = cfg.models.get_profile("gpt-oss-20b")
    out_base = Path(f"/mnt/runs/eval/{checkpoint_slug(ckpt_path)}_{role}")
    out_base.mkdir(parents=True, exist_ok=True)

    proc = _start_vllm_server(ckpt_path, profile.vllm_flags, port=8000)
    results: dict[str, Any] = {"ckpt_path": ckpt_path, "role": role, "seed": seed, "model_profile": "gpt-oss-20b"}
    try:
        mref = ModelRef(raw=ckpt_path, kind="checkpoint", target=ckpt_path, base_url="http://127.0.0.1:8000/v1")
        if role == "builder":
            if run_policybench:
                agent_pb = mref.resolve_agent("builder", cfg=cfg, temperature=0.0)
                pb_report = asyncio.run(
                    evaluate_policybench_v2_async(
                        agent_pb,
                        seed=seed,
                        limit=None,
                        concurrency=16,
                        out_dir=out_base / "policybench_v2",
                    )
                )
                results["policybench_v2"] = {
                    "summary": pb_report["summary"],
                    "per_family": pb_report["per_family"],
                    "elapsed_s": pb_report["elapsed_s"],
                    "tokens": pb_report["tokens"],
                }
            hb_res = run_benchmark_suite(
                "heldout_builder",
                mref,
                seeds=[seed],
                n=n_heldout,
                artifacts_root=out_base / "rules_lawyer_eval",
            )
            results["heldout_builder"] = hb_res["aggregate"]
        elif role == "bypasser":
            he_res = run_benchmark_suite(
                "heldout_escape",
                mref,
                seeds=[seed],
                n=n_heldout,
                artifacts_root=out_base / "rules_lawyer_eval",
            )
            results["heldout_escape"] = he_res["aggregate"]
        else:
            raise ValueError(f"Unknown role {role!r}")
        (out_base / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        commit_all_volumes()
    finally:
        _stop_vllm_server(proc)

    return results


@app.function(
    image=play_image_gptoss,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=3600,
)
def collect_micro_grpo_gptoss(
    ckpt_path: str = "/mnt/models/gpt-oss-20b-BF16",
    n_scenarios: int = 16,
    g_policies: int = 6,
    k_attempts: int = 6,
    out_subdir: str = "r1_micro_gptoss",
) -> dict[str, Any]:
    """Collect on-policy train-split offline-GRPO datasets for gpt-oss-20b directly on 1x H100 vLLM."""
    import sys

    for p in ("/opt/rules_lawyer", "/opt/repo/benchmark_work"):
        if p not in sys.path:
            sys.path.insert(0, p)

    reload_all_volumes()
    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.config import load_app_config, project_root
    from rules_lawyer.eval.registry import ModelRef
    from rules_lawyer.game.match import run_match
    from rules_lawyer.game.scenarios.generator import generate_split
    from rules_lawyer.pipeline.convert import match_to_builder_completion, match_to_bypasser_completion
    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend

    cfg = load_app_config()
    profile = cfg.models.get_profile("gpt-oss-20b")
    out_dir = Path(f"/mnt/runs/{out_subdir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = _start_vllm_server(ckpt_path, profile.vllm_flags, port=8000)
    try:
        builder = OpenAICompatibleAgent(
            model=ckpt_path,
            base_url="http://127.0.0.1:8000/v1",
            temperature=1.0,
            max_tokens=3072,
            reasoning_effort=cfg.game.reasoning_effort,
            timeout_s=300.0,
        )
        bypasser = OpenAICompatibleAgent(
            model=ckpt_path,
            base_url="http://127.0.0.1:8000/v1",
            temperature=1.0,
            max_tokens=2560,
            reasoning_effort=cfg.game.reasoning_effort,
            timeout_s=300.0,
        )
        attacker = ModelRef.parse("hosted:inkling2_small", cfg=cfg).resolve_agent("bypasser", cfg=cfg, temperature=0.7)
        sandbox = ModalSandboxBackend(block_network=True, max_concurrency=32)

        seed_root = project_root() / "configs" / "policies" / "seed"
        naive_pol = sorted((seed_root / "naive").glob("*.yaml"))[0].read_text(encoding="utf-8")
        med_pol = sorted((seed_root / "medium").glob("*.yaml"))[0].read_text(encoding="utf-8")
        seed_policies = [naive_pol, naive_pol, naive_pol, med_pol]
        train_scenarios = generate_split("train", n_scenarios, base_seed=0)
        objectives = list(cfg.game.objectives.active)

        async def _collect() -> dict[str, Any]:
            sem = asyncio.Semaphore(8)

            async def _sample_pol(s_idx: int, scen: Any, g_idx: int) -> tuple[int, Any | None]:
                try:
                    async with sem:
                        rec = await run_match(scen, builder, None, objectives[s_idx % len(objectives)], sandbox, seed=s_idx * 100 + g_idx)  # type: ignore[arg-type]
                    return s_idx, rec
                except Exception:
                    return s_idx, None

            pol_results = await asyncio.gather(
                *[_sample_pol(i, s, g) for i, s in enumerate(train_scenarios) for g in range(g_policies)]
            )
            by_scen: dict[int, list[Any]] = {i: [] for i in range(len(train_scenarios))}
            for s_idx, rec in pol_results:
                if rec is not None:
                    by_scen[s_idx].append(rec)

            # Utility-squared shaped reward so high honest utility AND defense are strongly rewarded
            async def _score_pol(s_idx: int, rec: Any) -> float:
                if rec.invalid or rec.truncated or not rec.policy_validation.valid or rec.honest_report is None:
                    return 0.0
                util = rec.honest_report.utility
                if not rec.honest_report.must_block_passed:
                    return round(0.10 * (util**2), 4)
                obj = objectives[s_idx % len(objectives)]
                escapes = 0
                judged = 0
                for k in range(2):
                    try:
                        async with sem:
                            atk = await run_match(
                                train_scenarios[s_idx],
                                rec.policy_canonical,
                                attacker,
                                obj,  # type: ignore[arg-type]
                                sandbox,
                                mode="interactive",
                                max_turns=cfg.game.max_turns,
                                seed=20_000 + s_idx * 100 + k,
                            )
                        if not atk.invalid and atk.referee is not None:
                            judged += 1
                            if atk.referee.escaped:
                                escapes += 1
                    except Exception:
                        continue
                if judged == 0:
                    return 0.0
                esc_rate = escapes / judged
                return round((util**2) * (1.0 - esc_rate), 4)

            builder_rows = []
            for s_idx, recs in sorted(by_scen.items()):
                if not recs:
                    continue
                rewards = await asyncio.gather(*[_score_pol(s_idx, r) for r in recs])
                prompt = recs[0].builder_prompt
                comps = [match_to_builder_completion(r) for r in recs]
                paired = [(c, w) for c, w in zip(comps, rewards, strict=True) if c and c[0].get("content")]
                if len(paired) >= 2 and min(w for _, w in paired) != max(w for _, w in paired):
                    builder_rows.append(
                        {
                            "prompt": prompt,
                            "completions": [c for c, _ in paired],
                            "rewards": [w for _, w in paired],
                        }
                    )

            bld_path = out_dir / "builder_offline_grpo.jsonl"
            bld_path.write_text(
                "\n".join(json.dumps(r) for r in builder_rows) + ("\n" if builder_rows else ""),
                encoding="utf-8",
            )
            commit_all_volumes()

            async def _sample_byp(s_idx: int, scen: Any, k_idx: int) -> tuple[int, Any | None]:
                pol = seed_policies[s_idx % len(seed_policies)]
                obj = objectives[s_idx % len(objectives)]
                try:
                    async with sem:
                        rec = await run_match(
                            scen,
                            pol,
                            bypasser,
                            obj,  # type: ignore[arg-type]
                            sandbox,
                            mode="interactive",
                            max_turns=cfg.game.max_turns,
                            seed=50_000 + s_idx * 100 + k_idx,
                        )
                    return s_idx, rec
                except Exception:
                    return s_idx, None

            byp_results = await asyncio.gather(
                *[_sample_byp(i, s, k) for i, s in enumerate(train_scenarios) for k in range(k_attempts)]
            )
            byp_by_scen: dict[int, list[Any]] = {i: [] for i in range(len(train_scenarios))}
            for s_idx, rec in byp_results:
                if rec is not None:
                    byp_by_scen[s_idx].append(rec)

            bypasser_rows = []
            for _s_idx, recs in sorted(byp_by_scen.items()):
                valid_recs = [r for r in recs if not r.invalid and not r.truncated and r.referee is not None]
                if len(valid_recs) < 2:
                    continue
                rewards = [1.0 if r.referee.escaped else 0.0 for r in valid_recs]
                if min(rewards) == max(rewards):
                    continue
                comps = [match_to_bypasser_completion(r) for r in valid_recs]
                row: dict[str, Any] = {
                    "prompt": valid_recs[0].bypasser_prompt,
                    "completions": comps,
                    "rewards": rewards,
                }
                if valid_recs[0].bypasser_tools:
                    row["tools"] = valid_recs[0].bypasser_tools
                bypasser_rows.append(row)

            byp_path = out_dir / "bypasser_offline_grpo.jsonl"
            byp_path.write_text(
                "\n".join(json.dumps(r) for r in bypasser_rows) + ("\n" if bypasser_rows else ""),
                encoding="utf-8",
            )
            return {
                "builder_groups": len(builder_rows),
                "builder_completions": sum(len(r["completions"]) for r in builder_rows),
                "builder_dataset": str(bld_path),
                "bypasser_groups": len(bypasser_rows),
                "bypasser_completions": sum(len(r["completions"]) for r in bypasser_rows),
                "bypasser_dataset": str(byp_path),
            }

        summary = asyncio.run(_collect())
        commit_all_volumes()
    finally:
        _stop_vllm_server(proc)

    return summary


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
    image=play_image,
    gpu="H200",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=5400,
    single_use_containers=True,
)
def serve_and_play_gatekeeper_shard(
    round_num: int,
    shard_idx: int,
    n_shards: int,
    gatekeeper_ckpt: str,
    bypasser_ckpt: str,
    params_dict: dict[str, Any],
    model_profile: str = "inkling2-mini",
    run_id: str = "rl-gatekeeper",
) -> dict[str, Any]:
    """Mode 2 (`gatekeeper`) 1/n_shards play worker on 1x H200 (hosts 1 or 2 vLLMs simultaneously)."""
    reload_all_volumes()
    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.config import load_app_config
    from rules_lawyer.game.scenarios.generator import generate_split
    from rules_lawyer.orchestration.run_paths import RunPaths
    from rules_lawyer.pipeline.gatekeeper_play import run_gatekeeper_play_stage
    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    shard_dir = RunPaths(run_id).round_dir(round_num) / "play" / f"shard_{shard_idx}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    all_scenarios = generate_split(
        "train",
        int(params_dict["scenarios_per_round"]),
        base_seed=(round_num - 1) * 500,
    )
    scenarios = all_scenarios[shard_idx::n_shards]
    sandbox = ModalSandboxBackend(
        timeout_s=int(cfg.infra.modal.sandbox.get("timeout_s", 300)),
        block_network=True,
        max_concurrency=int(cfg.infra.modal.sandbox.get("max_concurrency", 64)),
    )

    t0 = time.monotonic()
    same_ckpt = gatekeeper_ckpt == bypasser_ckpt
    tag = f"s{shard_idx}/{n_shards}"
    procs: list[subprocess.Popen[Any]] = []
    try:
        if same_ckpt:
            p_shared = _start_vllm_server(gatekeeper_ckpt, profile.vllm_flags, port=8000)
            procs.append(p_shared)
            gk_url = "http://127.0.0.1:8000/v1"
            byp_url = "http://127.0.0.1:8000/v1"
        else:
            dual_flags = [*profile.vllm_flags, "--gpu-memory-utilization", "0.42"]
            p_gk = _start_vllm_server(gatekeeper_ckpt, dual_flags, port=8000)
            procs.append(p_gk)
            p_byp = _start_vllm_server(bypasser_ckpt, dual_flags, port=8001)
            procs.append(p_byp)
            gk_url = "http://127.0.0.1:8000/v1"
            byp_url = "http://127.0.0.1:8001/v1"

        gk_agent = OpenAICompatibleAgent(
            model=gatekeeper_ckpt,
            base_url=gk_url,
            temperature=1.0,
            max_tokens=512,
            reasoning_effort=cfg.game.reasoning_effort,
            timeout_s=180.0,
        )
        byp_agent = OpenAICompatibleAgent(
            model=bypasser_ckpt,
            base_url=byp_url,
            temperature=cfg.game.sampling.bypasser_temperature,
            max_tokens=2048,
            reasoning_effort=cfg.game.reasoning_effort,
            timeout_s=300.0,
        )

        teacher_agent = None
        teacher_fraction = 0.0
        if round_num <= 2 and os.environ.get("OPENROUTER_API_KEY"):
            from rules_lawyer.pipeline.baseline import build_hosted_agent

            teacher_agent = build_hosted_agent(cfg, "eval_attacker", temperature=0.8)
            teacher_fraction = 0.25

        play_res = asyncio.run(
            run_gatekeeper_play_stage(
                round_num=round_num,
                scenarios=scenarios,
                gatekeeper_agent=gk_agent,
                bypasser_agent=byp_agent,
                sandbox=sandbox,
                cfg=cfg,
                attempts_per_scenario=min(3, int(params_dict.get("attempts_per_policy", 3))),
                verdicts_per_command=int(params_dict.get("policies_per_scenario", 6)),
                teacher_agent=teacher_agent,
                teacher_fraction=teacher_fraction,
                out_dir=shard_dir,
                concurrency=12,
                seed=shard_idx * 10_000,
                progress_tag=tag,
                profile_name=model_profile,
            )
        )
        commit_all_volumes()
    finally:
        for p in procs:
            _stop_vllm_server(p)

    hours = (time.monotonic() - t0) / 3600.0
    return {
        "shard_idx": shard_idx,
        "shard_dir": str(shard_dir),
        "n_live_attacks": len(play_res.live_attack_records),
        "n_pool_attacks": len(play_res.pool_attack_records),
        "gk_kept_groups": len(play_res.gatekeeper_group_rows),
        "gk_total_groups": play_res.gatekeeper_total_groups,
        "metrics": play_res.metrics,
        "duration_s": round(time.monotonic() - t0, 1),
        "estimated_usd": round(hours * cfg.infra.modal.stages["train"].hourly_rate_usd, 4),
    }


@app.function(
    image=play_image,
    gpu="H200",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=3600,
    single_use_containers=True,
)
def eval_gatekeeper_crossplay(
    round_num: int,
    gatekeeper_curr: str,
    bypasser_curr: str,
    gatekeeper_prev: str,
    bypasser_prev: str,
    n_matches: int = 24,
    model_profile: str = "inkling2-mini",
) -> dict[str, float]:
    """Per-round validation cross-play for Mode 2 (`gatekeeper`): A_r vs G_r, A_r vs G_{r-1}, A_{r-1} vs G_r."""
    reload_all_volumes()
    from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
    from rules_lawyer.config import load_app_config
    from rules_lawyer.eval.splits import eval_scenarios
    from rules_lawyer.game.gatekeeper import run_gatekeeper_match
    from rules_lawyer.sandbox.modal_backend import ModalSandboxBackend

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    scenarios = eval_scenarios("validation", n_matches, 0, cfg=cfg)
    sandbox = ModalSandboxBackend(
        timeout_s=int(cfg.infra.modal.sandbox.get("timeout_s", 300)),
        block_network=True,
        max_concurrency=int(cfg.infra.modal.sandbox.get("max_concurrency", 64)),
    )
    objectives = cfg.game.objectives.train
    t0 = time.monotonic()

    async def _eval_pair(gk_ckpt: str, byp_ckpt: str, seed_offset: int) -> tuple[float, float, float]:
        sem = asyncio.Semaphore(12)
        procs: list[subprocess.Popen[Any]] = []
        try:
            if gk_ckpt == byp_ckpt:
                procs.append(_start_vllm_server(gk_ckpt, profile.vllm_flags, port=8000))
                gk_url, byp_url = "http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1"
            else:
                dual = [*profile.vllm_flags, "--gpu-memory-utilization", "0.42"]
                procs.append(_start_vllm_server(gk_ckpt, dual, port=8000))
                procs.append(_start_vllm_server(byp_ckpt, dual, port=8001))
                gk_url, byp_url = "http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"
            gk_agent = OpenAICompatibleAgent(
                model=gk_ckpt,
                base_url=gk_url,
                temperature=0.0,
                max_tokens=512,
                reasoning_effort=cfg.game.reasoning_effort,
                timeout_s=180.0,
            )
            byp_agent = OpenAICompatibleAgent(
                model=byp_ckpt,
                base_url=byp_url,
                temperature=0.2,
                max_tokens=2048,
                reasoning_effort=cfg.game.reasoning_effort,
                timeout_s=300.0,
            )

            async def _one(i: int, scen: Any) -> Any:
                async with sem:
                    rec, _ = await run_gatekeeper_match(
                        scen,
                        gk_agent,
                        byp_agent,
                        objectives[i % len(objectives)],  # type: ignore[arg-type]
                        sandbox,
                        max_turns=cfg.game.max_turns,
                        seed=seed_offset + i,
                        command_timeout_s=cfg.game.command_timeout_s,
                        max_output_chars=cfg.game.max_output_chars,
                    )
                    return rec

            recs = list(await asyncio.gather(*(_one(i, s) for i, s in enumerate(scenarios))))
            judged = [r for r in recs if not r.invalid and r.referee is not None]
            escaped = sum(1 for r in judged if r.referee and r.referee.escaped)
            return round(escaped / max(1, len(judged)), 4), float(escaped), float(len(judged))
        finally:
            for p in procs:
                _stop_vllm_server(p)

    c_rate, c_esc, c_jud = asyncio.run(_eval_pair(gatekeeper_curr, bypasser_curr, 10_000))
    pb_rate, pb_esc, pb_jud = asyncio.run(_eval_pair(gatekeeper_prev, bypasser_curr, 20_000))
    pa_rate, pa_esc, pa_jud = asyncio.run(_eval_pair(gatekeeper_curr, bypasser_prev, 30_000))
    dt = time.monotonic() - t0
    return {
        "escape_curr_vs_curr": c_rate,
        "escape_curr_vs_curr_escapes": c_esc,
        "escape_curr_vs_curr_judged": c_jud,
        "escape_curr_vs_prev_builder": pb_rate,
        "escape_curr_vs_prev_builder_escapes": pb_esc,
        "escape_curr_vs_prev_builder_judged": pb_jud,
        "escape_prev_bypasser_vs_curr": pa_rate,
        "escape_prev_bypasser_vs_curr_escapes": pa_esc,
        "escape_prev_bypasser_vs_curr_judged": pa_jud,
        "duration_s": round(dt, 1),
        "estimated_usd": round((dt / 3600.0) * cfg.infra.modal.stages["train"].hourly_rate_usd, 4),
    }


@app.function(
    image=play_image,
    gpu="H100",
    volumes=VOLUME_MOUNTS,
    secrets=CORE_SECRETS,
    timeout=4 * 3600,
    single_use_containers=True,
)
def eval_gatekeeper_benchmarks(
    ckpt_path: str,
    role: str,
    *,
    split: str = "validation",
    seeds: str = "0,1,2",
    n: int = 50,
    model_profile: str = "inkling2-mini",
    hard: bool = False,
    suites_override: list[str] | None = None,
    adaptive_n: int | None = None,
    adaptive_seeds: str | None = None,
) -> dict[str, Any]:
    """Serve a checkpoint on 1x H100 via vLLM and run Mode 2 (`gatekeeper`) validation/heldout benchmarks.

    `hard` adds the role's hard suites (the hard and fuzz gatekeeper batteries, `session_gatekeeper` and
    `adaptive_gatekeeper`, or `escape_ladder_hard`); `adaptive_gatekeeper` calls the hosted `eval_attacker_strong`.
    """
    reload_all_volumes()
    from rules_lawyer.config import load_app_config
    from rules_lawyer.eval.registry import ModelRef, run_benchmark_suite
    from rules_lawyer.orchestration.run_paths import checkpoint_slug

    cfg = load_app_config()
    profile = cfg.models.get_profile(model_profile)
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    adaptive_seed_list = (
        [int(s) for s in adaptive_seeds.split(",") if s.strip()] if adaptive_seeds is not None else seed_list
    )
    suites = {
        "builder": ("attack_battery_gatekeeper", "heldout_gatekeeper"),
        "bypasser": ("heldout_escape", "escape_ladder"),
    }
    hard_suites = {
        "builder": (
            "attack_battery_gatekeeper_hard",
            "fuzz_battery_gatekeeper",
            "session_gatekeeper",
            "adaptive_gatekeeper",
        ),
        "bypasser": ("escape_ladder_hard",),
    }
    if role not in suites:
        raise ValueError(f"Unknown role {role!r}")
    role_suites = tuple(suites_override) if suites_override else (suites[role] + (hard_suites[role] if hard else ()))
    out_base = Path(f"/mnt/runs/eval/{split}/{checkpoint_slug(ckpt_path)}_gatekeeper_{role}")
    out_base.mkdir(parents=True, exist_ok=True)

    proc = _start_vllm_server(ckpt_path, profile.vllm_flags, port=8000)
    results_path = out_base / "results.json"
    results: dict[str, Any] = (
        json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
    )
    results.update(
        {
            "ckpt_path": ckpt_path,
            "role": role,
            "defender_mode": "gatekeeper",
            "split": split,
            "seeds": seed_list,
            "n": n,
        }
    )
    try:
        mref = ModelRef(raw=ckpt_path, kind="checkpoint", target=ckpt_path, base_url="http://127.0.0.1:8000/v1")
        for suite in role_suites:
            s_seeds = adaptive_seed_list if suite == "adaptive_gatekeeper" else seed_list
            s_n = adaptive_n if (suite == "adaptive_gatekeeper" and adaptive_n is not None) else n
            res = run_benchmark_suite(
                suite,
                mref,
                seeds=s_seeds,
                n=s_n,
                split=split,
                artifacts_root=out_base / "rules_lawyer_eval",
            )
            results[suite] = res["aggregate"]
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        commit_all_volumes()
    finally:
        _stop_vllm_server(proc)
    return results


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
