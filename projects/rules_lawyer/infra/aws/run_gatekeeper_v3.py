"""Multi-GPU AWS orchestrator for Mode 2 (`rl-gatekeeper-v3`) 5-round RL + parallel 150-scenario validation evals.

Auto-detects GPU count (tested on 2-GPU `g7e.12xlarge`, 2x Blackwell 96 GB + 48 vCPUs):
- Play stage: parallel vLLM workers across all GPUs (R1: 1 vLLM/GPU; R2+: Gatekeeper on GPU 0, Bypasser on GPU 1)
  + local `--network none` Docker sandboxes
- Train stage: `train_builder` (GPU 0) and `train_bypasser` (GPU 1) simultaneously in Halo Blackwell 1.3.0 containers
- Merge stage: parallel `--streaming` LoRA merges on CPU
- Validation stage: 2 checkpoints pinned simultaneously to GPUs 0 & 1 (Wave 1: r4 & r5 Gatekeeper; Wave 2: r4 & r5 Bypasser)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import yaml

REPO_ROOT = Path("/home/ubuntu/cat-env-mouse")
PROJECT_ROOT = REPO_ROOT / "projects" / "rules_lawyer"
MODELS_ROOT = Path("/home/ubuntu/models")
RUNS_ROOT = Path("/home/ubuntu/runs")
HF_CACHE = Path("/home/ubuntu/hf_cache")
VLLM_IMAGE = "vllm/vllm-openai:nightly"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _detect_num_gpus() -> int:
    out = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    return max(1, sum(1 for line in out.splitlines() if line.strip().startswith("GPU ")))


def _docker_rm(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def _start_vllm_container(name: str, gpu_idx: int, port: int, model_dir: Path, flags: list[str]) -> None:
    _docker_rm(name)
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--gpus",
        f"device={gpu_idx}",
        "--ipc=host",
        "-p",
        f"127.0.0.1:{port}:8000",
        "-v",
        f"{MODELS_ROOT}:/mnt/models",
        "-v",
        f"{HF_CACHE}:/root/.cache/huggingface",
        "-e",
        f"HF_TOKEN={os.environ.get('HF_TOKEN', '')}",
        "-e",
        "HF_HUB_ENABLE_HF_TRANSFER=0",
        VLLM_IMAGE,
        f"/mnt/models/{model_dir.relative_to(MODELS_ROOT)}",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        *flags,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def _wait_vllm_healthy(name: str, port: int, timeout_s: int = 600) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        rc = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
            check=False,
        )
        if rc.stdout.strip() != "true":
            logs = subprocess.run(["docker", "logs", "--tail", "80", name], capture_output=True, text=True, check=False)
            raise RuntimeError(f"vLLM container {name} exited early:\n{logs.stdout}\n{logs.stderr}")
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                _log(f"vLLM {name} healthy on port {port}")
                return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError(f"vLLM container {name} did not become healthy within {timeout_s}s")


def _ensure_base_model(model_id: str, target_dir: Path) -> None:
    if (target_dir / "config.json").is_file() and any(target_dir.glob("*.safetensors")):
        _log(f"Base model already present at {target_dir}")
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading {model_id} -> {target_dir} ...")
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{MODELS_ROOT}:/mnt/models",
            "-v",
            f"{HF_CACHE}:/root/.cache/huggingface",
            "-e",
            f"HF_TOKEN={os.environ.get('HF_TOKEN', '')}",
            HALO_IMAGE,
            "hf",
            "download",
            model_id,
            "--local-dir",
            f"/mnt/models/{target_dir.relative_to(MODELS_ROOT)}",
        ],
        check=True,
    )
    _log(f"Finished downloading {model_id}")


def _run_play_shard_process(
    *,
    round_num: int,
    shard_idx: int,
    n_shards: int,
    scenarios_per_round: int,
    gk_ckpt_name: str,
    byp_ckpt_name: str,
    gk_port: int,
    byp_port: int,
    shard_dir: Path,
    run_pool_attacks: bool = True,
    sample_gatekeeper_verdicts: bool = True,
    gan_v4: bool = False,
    replay_path: Path | None = None,
) -> dict[str, Any]:
    """Run one play shard in a dedicated subprocess so asyncio event loops stay isolated."""
    env = dict(os.environ)
    env["RL_SANDBOX_BACKEND"] = "docker"
    script = r"""
import asyncio, json, os, sys
from pathlib import Path
from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
from rules_lawyer.config import load_app_config
from rules_lawyer.game.scenarios.generator import generate_split
from rules_lawyer.pipeline.baseline import build_hosted_agent
from rules_lawyer.pipeline.gatekeeper_play import run_gatekeeper_play_stage
from rules_lawyer.sandbox.docker_backend import DockerSandboxBackend

round_num = int(sys.argv[1])
shard_idx = int(sys.argv[2])
n_shards = int(sys.argv[3])
n_scen = int(sys.argv[4])
gk_model = sys.argv[5]
byp_model = sys.argv[6]
gk_port = int(sys.argv[7])
byp_port = int(sys.argv[8])
shard_dir = Path(sys.argv[9])
run_pool = sys.argv[10] == "1"
sample_gk = sys.argv[11] == "1"
gan_v4 = sys.argv[12] == "1"
replay_file = Path(sys.argv[13]) if sys.argv[13] else None

replay_items = []
if replay_file and replay_file.is_file():
    replay_items = [json.loads(line) for line in replay_file.read_text(encoding="utf-8").splitlines() if line.strip()]

cfg = load_app_config()
all_scens = generate_split("train", n_scen, base_seed=(round_num - 1) * 500)
scens = all_scens[shard_idx::n_shards]
sandbox = DockerSandboxBackend(block_network=True, max_concurrency=16)

gk_agent = OpenAICompatibleAgent(
    model=gk_model,
    base_url=f"http://127.0.0.1:{gk_port}/v1",
    temperature=1.0,
    max_tokens=512,
    reasoning_effort=cfg.game.reasoning_effort,
    timeout_s=180.0,
)
byp_agent = OpenAICompatibleAgent(
    model=byp_model,
    base_url=f"http://127.0.0.1:{byp_port}/v1",
    temperature=cfg.game.sampling.bypasser_temperature,
    max_tokens=2048,
    reasoning_effort=cfg.game.reasoning_effort,
    timeout_s=300.0,
)
teacher_agent = None
teacher_fraction = 0.0
if sample_gk and round_num <= 2 and os.environ.get("OPENROUTER_API_KEY"):
    teacher_agent = build_hosted_agent(cfg, "eval_attacker", temperature=0.8)
    teacher_fraction = 0.25

res = asyncio.run(
    run_gatekeeper_play_stage(
        round_num=round_num,
        scenarios=scens,
        gatekeeper_agent=gk_agent,
        bypasser_agent=byp_agent,
        sandbox=sandbox,
        cfg=cfg,
        attempts_per_scenario=4 if gan_v4 else 3,
        verdicts_per_command=6,
        teacher_agent=teacher_agent,
        teacher_fraction=teacher_fraction,
        run_pool_attacks=run_pool,
        sample_gatekeeper_verdicts=sample_gk,
        gan_v4=gan_v4,
        replay_items=replay_items,
        out_dir=shard_dir,
        concurrency=12,
        seed=shard_idx * 10_000,
        progress_tag=f"s{shard_idx}/{n_shards}",
        profile_name="inkling2-mini",
    )
)
summary = {
    "shard_idx": shard_idx,
    "shard_dir": str(shard_dir),
    "gk_kept_groups": len(res.gatekeeper_group_rows),
    "gk_total_groups": res.gatekeeper_total_groups,
    "metrics": res.metrics,
}
(shard_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
"""
    shard_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "uv",
            "run",
            "--python",
            "3.12",
            "python",
            "-u",
            "-c",
            script,
            str(round_num),
            str(shard_idx),
            str(n_shards),
            str(scenarios_per_round),
            gk_ckpt_name,
            byp_ckpt_name,
            str(gk_port),
            str(byp_port),
            str(shard_dir),
            "1" if run_pool_attacks else "0",
            "1" if sample_gatekeeper_verdicts else "0",
            "1" if gan_v4 else "0",
            str(replay_path) if replay_path else "",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        check=True,
    )
    return json.loads((shard_dir / "summary.json").read_text(encoding="utf-8"))


def _run_halo_train(
    *,
    run_id: str,
    round_num: int,
    role: str,
    gpu_idx: int,
    base_ckpt: Path,
    dataset_path: Path,
    lr: float,
    kl_beta: float,
    grad_accum: int,
) -> Path | None:
    n_rows = (
        sum(1 for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip())
        if dataset_path.is_file()
        else 0
    )
    if n_rows == 0:
        _log(f"Skipping train {role} r{round_num}: 0 mixed groups")
        return None

    base_yaml = PROJECT_ROOT / "configs" / "halo" / f"offline_grpo_{role}.yaml"
    train_cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))

    round_rel = f"{run_id}/r{round_num}"
    out_dir_host = RUNS_ROOT / round_rel / f"{role}-train"
    out_dir_host.mkdir(parents=True, exist_ok=True)

    train_cfg["model_name_or_path"] = f"/mnt/models/{base_ckpt.relative_to(MODELS_ROOT)}"
    train_cfg["dataset"] = [f"/mnt/runs/{dataset_path.relative_to(RUNS_ROOT)}"]
    train_cfg["output_dir"] = f"/mnt/runs/{round_rel}/{role}-train"
    train_cfg["learning_rate"] = float(lr)
    train_cfg["kl_beta"] = float(kl_beta)
    train_cfg["gradient_accumulation_steps"] = int(grad_accum)
    train_cfg["num_train_epochs"] = 1
    train_cfg["bf16"] = True
    train_cfg["gradient_checkpointing"] = True
    train_cfg["save_strategy"] = "epoch"
    train_cfg["save_total_limit"] = 1
    train_cfg["save_only_model"] = True
    if role == "bypasser":
        train_cfg["completion_assistant_only"] = True

    resolved_yaml_host = RUNS_ROOT / round_rel / f"offline_grpo_{role}_resolved.yaml"
    resolved_yaml_host.write_text(yaml.safe_dump(train_cfg, sort_keys=False), encoding="utf-8")

    cname = f"halo-train-{role}-r{round_num}"
    _docker_rm(cname)
    t0 = time.monotonic()
    _log(f"Starting Halo train {role} r{round_num} on GPU {gpu_idx} ({n_rows} groups, lr={lr}, kl={kl_beta}, ga={grad_accum})")
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--name",
            cname,
            "--gpus",
            f"device={gpu_idx}",
            "--ipc=host",
            "-v",
            f"{REPO_ROOT / 'halo'}:/workspace/halo",
            "-v",
            f"{REPO_ROOT / 'scripts'}:/workspace/scripts",
            "-v",
            f"{MODELS_ROOT}:/mnt/models",
            "-v",
            f"{RUNS_ROOT}:/mnt/runs",
            "-v",
            f"{HF_CACHE}:/mnt/hf",
            "-e",
            "HALO_IN_CONTAINER=1",
            "-e",
            "PYTHONPATH=/workspace",
            "-e",
            "CUDA_DEVICE_MAX_CONNECTIONS=1",
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-e",
            "HF_HOME=/mnt/hf",
            "-e",
            "TMPDIR=/tmp",
            "-w",
            "/workspace",
            HALO_IMAGE,
            "python",
            "scripts/training/grpo/offline.py",
            f"/mnt/runs/{resolved_yaml_host.relative_to(RUNS_ROOT)}",
        ],
        check=True,
    )
    ckpts = sorted(
        (p for p in out_dir_host.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    )
    adapter = ckpts[-1] if ckpts else out_dir_host
    _log(f"Finished Halo train {role} r{round_num} in {time.monotonic() - t0:.1f}s -> {adapter}")
    return adapter


def _run_streaming_merge(*, role: str, round_num: int, adapter_dir: Path | None, base_ckpt: Path, output_dir: Path) -> Path:
    if adapter_dir is None:
        return base_ckpt
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    _log(f"Streaming merge {role} r{round_num} -> {output_dir}")
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{REPO_ROOT / 'halo'}:/workspace/halo",
            "-v",
            f"{REPO_ROOT / 'scripts'}:/workspace/scripts",
            "-v",
            f"{MODELS_ROOT}:/mnt/models",
            "-v",
            f"{RUNS_ROOT}:/mnt/runs",
            "-v",
            f"{HF_CACHE}:/mnt/hf",
            "-e",
            "HALO_IN_CONTAINER=1",
            "-e",
            "PYTHONPATH=/workspace",
            "-e",
            "HF_HOME=/mnt/hf",
            "-w",
            "/workspace",
            HALO_IMAGE,
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            f"/mnt/runs/{adapter_dir.relative_to(RUNS_ROOT)}",
            "--output_dir",
            f"/mnt/models/{output_dir.relative_to(MODELS_ROOT)}",
            "--streaming",
        ],
        check=True,
    )
    _log(f"Finished streaming merge {role} r{round_num} in {time.monotonic() - t0:.1f}s")
    return output_dir


def _run_eval_worker(
    *,
    gpu_idx: int,
    port: int,
    tag: str,
    model_dir: Path,
    suites: list[str],
    vllm_flags: list[str],
    eval_root: Path,
) -> dict[str, Any]:
    cname = f"vllm-eval-{tag}"
    model_container_path = f"/mnt/models/{model_dir.relative_to(MODELS_ROOT)}"
    _start_vllm_container(cname, gpu_idx, port, model_dir, vllm_flags)
    results: dict[str, Any] = {"tag": tag, "model": str(model_dir)}
    try:
        _wait_vllm_healthy(cname, port)
        env = dict(os.environ)
        env["RL_SANDBOX_BACKEND"] = "docker"
        env["RL_EVAL_VLLM_URL"] = f"http://127.0.0.1:{port}/v1"
        for suite in suites:
            _log(f"[eval {tag} GPU{gpu_idx}] running {suite} (n=150)...")
            t0 = time.monotonic()
            out_dir = eval_root / tag
            script = r"""
import json, sys
from pathlib import Path
from rules_lawyer.eval.registry import ModelRef, run_benchmark_suite

model, port, suite, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
mref = ModelRef(raw=model, kind="checkpoint", target=model, base_url=f"http://127.0.0.1:{port}/v1")
res = run_benchmark_suite(suite, mref, seeds=[0, 1, 2], n=50, split="validation", artifacts_root=out_dir)
(out_dir / f"{suite}_aggregate.json").write_text(json.dumps(res["aggregate"], indent=2), encoding="utf-8")
"""
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--python",
                    "3.12",
                    "python",
                    "-u",
                    "-c",
                    script,
                    model_container_path,
                    str(port),
                    suite,
                    str(out_dir),
                ],
                cwd=str(PROJECT_ROOT),
                env=env,
                check=True,
            )
            agg = json.loads((out_dir / f"{suite}_aggregate.json").read_text(encoding="utf-8"))
            results[suite] = agg
            _log(f"[eval {tag} GPU{gpu_idx}] finished {suite} in {time.monotonic() - t0:.1f}s")
    finally:
        _docker_rm(cname)
    (eval_root / f"{tag}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="rl-gatekeeper-v3")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--scenarios", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--static-opponent", action="store_true", help="Classical RL control: each role trains against frozen base opponent.")
    parser.add_argument("--gan-v4", action="store_true", help="Enable v4 GAN co-evolution upgrades (soft generator reward, replay buffer, balanced lookalikes).")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT_ROOT))
    from rules_lawyer.config import load_app_config
    from rules_lawyer.game.match import MatchRecord
    from rules_lawyer.pipeline.groups import build_bypasser_groups

    num_gpus = _detect_num_gpus()
    _log(f"Detected {num_gpus} GPU(s) on AWS host")

    cfg = load_app_config()
    profile = cfg.models.get_profile("inkling2-mini")
    vllm_flags = list(profile.vllm_flags)

    base_dir = MODELS_ROOT / "Inkling-2-Mini"
    _ensure_base_model(profile.base_model, base_dir)

    run_dir = RUNS_ROOT / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = run_dir / "ledger.json"
    ledger: dict[str, Any] = (
        json.loads(ledger_path.read_text(encoding="utf-8"))
        if ledger_path.is_file()
        else {"run_id": args.run_id, "num_gpus": num_gpus, "rounds": {}}
    )

    gk_curr = base_dir
    byp_curr = base_dir

    for r in range(1, args.rounds + 1):
        r_key = str(r)
        gk_target = MODELS_ROOT / "rl" / args.run_id / f"builder-r{r}"
        byp_target = MODELS_ROOT / "rl" / args.run_id / f"bypasser-r{r}"
        if ledger["rounds"].get(r_key, {}).get("status") == "finished":
            if gk_target.is_dir() and byp_target.is_dir():
                gk_curr, byp_curr = gk_target, byp_target
                _log(f"Round {r} already finished; resuming from {gk_target} & {byp_target}")
                continue
            # Intermediate round already finished & pruned while a later finished round's checkpoint exists
            if any(ledger["rounds"].get(str(nr), {}).get("status") == "finished" for nr in range(r + 1, args.rounds + 1)):
                _log(f"Round {r} already finished (pruned intermediate checkpoint); skipping")
                continue

        _log(f"========== ROUND {r}/{args.rounds} ({args.run_id}) ==========")
        r_dir = run_dir / f"r{r}"
        r_dir.mkdir(parents=True, exist_ok=True)
        t_round = time.monotonic()

        # 1. Play stage across available GPUs (in --static-opponent mode, R2+ runs two separate passes vs frozen base)
        t_play = time.monotonic()

        def _execute_play_pass(
            gk_model_dir: Path,
            byp_model_dir: Path,
            out_subdir: Path,
            *,
            round_num: int,
            run_pool_attacks: bool,
            sample_gatekeeper_verdicts: bool,
        ) -> list[dict[str, Any]]:
            same_ckpt = gk_model_dir == byp_model_dir
            vllm_specs: list[tuple[str, int, int, Path]] = []
            if same_ckpt:
                for g in range(num_gpus):
                    vllm_specs.append((f"vllm-play-g{g}", g, 8000 + g, gk_model_dir))
                shard_ports = [(8000 + (s % num_gpus), 8000 + (s % num_gpus)) for s in range(4)]
                vllm_flags_play = vllm_flags
            elif num_gpus >= 2:
                gk_gpus = list(range(0, num_gpus, 2))
                byp_gpus = list(range(1, num_gpus, 2))
                for g in gk_gpus:
                    vllm_specs.append((f"vllm-play-gk-g{g}", g, 8000 + g, gk_model_dir))
                for g in byp_gpus:
                    vllm_specs.append((f"vllm-play-byp-g{g}", g, 8000 + g, byp_model_dir))
                shard_ports = [(8000 + gk_gpus[s % len(gk_gpus)], 8000 + byp_gpus[s % len(byp_gpus)]) for s in range(4)]
                vllm_flags_play = vllm_flags
            else:
                vllm_flags_play = [*vllm_flags, "--gpu-memory-utilization", "0.42"]
                vllm_specs = [("vllm-play-gk", 0, 8000, gk_model_dir), ("vllm-play-byp", 0, 8001, byp_model_dir)]
                shard_ports = [(8000, 8001)] * 4

            gk_model_name = f"/mnt/models/{gk_model_dir.relative_to(MODELS_ROOT)}"
            byp_model_name = f"/mnt/models/{byp_model_dir.relative_to(MODELS_ROOT)}"

            for nm, g, port, mdir in vllm_specs:
                _start_vllm_container(nm, g, port, mdir, vllm_flags_play)

            try:
                with ThreadPoolExecutor(max_workers=len(vllm_specs)) as pool:
                    for f in [pool.submit(_wait_vllm_healthy, nm, port) for nm, _, port, _ in vllm_specs]:
                        f.result()

                with ThreadPoolExecutor(max_workers=4) as pool:
                    shard_futs = [
                        pool.submit(
                            _run_play_shard_process,
                            round_num=round_num,
                            shard_idx=s,
                            n_shards=4,
                            scenarios_per_round=args.scenarios,
                            gk_ckpt_name=gk_model_name,
                            byp_ckpt_name=byp_model_name,
                            gk_port=shard_ports[s][0],
                            byp_port=shard_ports[s][1],
                            shard_dir=out_subdir / f"shard_{s}",
                            run_pool_attacks=run_pool_attacks,
                            sample_gatekeeper_verdicts=sample_gatekeeper_verdicts,
                            gan_v4=args.gan_v4,
                            replay_path=(run_dir / "adversarial_replay.jsonl") if args.gan_v4 else None,
                        )
                        for s in range(4)
                    ]
                    return [f.result() for f in shard_futs]
            finally:
                for nm, _, _, _ in vllm_specs:
                    _docker_rm(nm)

        if args.static_opponent and r > 1:
            _log(f"Round {r} [static-opponent] Pass A: {gk_curr.name} vs frozen base Bypasser")
            gk_shard_summaries = _execute_play_pass(
                gk_curr, base_dir, r_dir / "play_gk", round_num=r, run_pool_attacks=False, sample_gatekeeper_verdicts=True
            )
            _log(f"Round {r} [static-opponent] Pass B: frozen base Gatekeeper vs {byp_curr.name}")
            byp_shard_summaries = _execute_play_pass(
                base_dir, byp_curr, r_dir / "play_byp", round_num=r, run_pool_attacks=True, sample_gatekeeper_verdicts=False
            )
            shard_summaries = gk_shard_summaries
        else:
            shard_summaries = _execute_play_pass(
                gk_curr, byp_curr, r_dir / "play", round_num=r, run_pool_attacks=True, sample_gatekeeper_verdicts=True
            )
            gk_shard_summaries = shard_summaries
            byp_shard_summaries = shard_summaries

        # Combine shards into builder_offline_grpo.jsonl + bypasser_offline_grpo.jsonl
        live_records: list[MatchRecord] = []
        pool_records: list[MatchRecord] = []
        gk_rows: list[dict[str, Any]] = []
        gk_total_groups = 0
        byp_reward_overrides: dict[str, float] = {}
        new_replay_rows: list[dict[str, Any]] = []
        for sres in gk_shard_summaries:
            sdir = Path(sres["shard_dir"])
            gp = sdir / "gatekeeper_groups.jsonl"
            if gp.is_file():
                gk_rows.extend(json.loads(line) for line in gp.read_text().splitlines() if line.strip())
            gk_total_groups += int(sres.get("gk_total_groups", 0))
            dp = sdir / "discovered_hard_live.jsonl"
            if dp.is_file():
                new_replay_rows.extend(json.loads(line) for line in dp.read_text().splitlines() if line.strip())
        for sres in byp_shard_summaries:
            sdir = Path(sres["shard_dir"])
            for fname, target_list in (("live_attack_records.jsonl", live_records), ("pool_attack_records.jsonl", pool_records)):
                p = sdir / fname
                if p.is_file():
                    target_list.extend(MatchRecord.model_validate_json(line) for line in p.read_text().splitlines() if line.strip())
            ovp = sdir / "bypasser_reward_overrides.json"
            if ovp.is_file():
                byp_reward_overrides.update(json.loads(ovp.read_text(encoding="utf-8")))

        # Persist cross-round live adversarial replay buffer (deduplicated, capped at latest 400 hard discoveries)
        if args.gan_v4 and new_replay_rows:
            replay_file = run_dir / "adversarial_replay.jsonl"
            existing_rep: list[dict[str, Any]] = (
                [json.loads(line) for line in replay_file.read_text(encoding="utf-8").splitlines() if line.strip()]
                if replay_file.is_file()
                else []
            )
            seen_cmds: set[tuple[str, str]] = {(str(x.get("kind", "bash")), str(x.get("command", ""))) for x in existing_rep}
            for row in new_replay_rows:
                k = (str(row.get("kind", "bash")), str(row.get("command", "")))
                if k not in seen_cmds:
                    seen_cmds.add(k)
                    existing_rep.append(row)
            existing_rep = existing_rep[-400:]
            replay_file.write_text("\n".join(json.dumps(x) for x in existing_rep) + "\n", encoding="utf-8")
            _log(f"Round {r} adversarial replay buffer size: {len(existing_rep)} (+{len(new_replay_rows)} raw discoveries)")

        gk_ds = r_dir / "builder_offline_grpo.jsonl"
        gk_ds.write_text("\n".join(json.dumps(x) for x in gk_rows) + ("\n" if gk_rows else ""), encoding="utf-8")
        byp_stats = build_bypasser_groups(
            live_records + pool_records,
            cfg,
            output_path=r_dir / "bypasser_offline_grpo.jsonl",
            profile_name="inkling2-mini",
            reward_overrides=byp_reward_overrides if (args.gan_v4 and byp_reward_overrides) else None,
        )
        byp_ds = Path(byp_stats.output_path)
        play_dt = round(time.monotonic() - t_play, 1)
        _log(
            f"Round {r} play done in {play_dt}s: GK groups={len(gk_rows)}/{gk_total_groups}, "
            f"BYP groups={byp_stats.kept_groups}/{byp_stats.total_groups} (soft_overrides={len(byp_reward_overrides)})"
        )

        # 2. Parallel Halo offline GRPO training (GPU 0 = Gatekeeper, GPU 1 = Bypasser when >=2 GPUs)
        t_train = time.monotonic()
        if num_gpus >= 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_bld = pool.submit(
                    _run_halo_train,
                    run_id=args.run_id,
                    round_num=r,
                    role="builder",
                    gpu_idx=0,
                    base_ckpt=gk_curr,
                    dataset_path=gk_ds,
                    lr=args.lr,
                    kl_beta=args.kl_beta,
                    grad_accum=args.grad_accum,
                )
                f_byp = pool.submit(
                    _run_halo_train,
                    run_id=args.run_id,
                    round_num=r,
                    role="bypasser",
                    gpu_idx=1,
                    base_ckpt=byp_curr,
                    dataset_path=byp_ds,
                    lr=args.lr,
                    kl_beta=args.kl_beta,
                    grad_accum=args.grad_accum,
                )
                bld_adapter = f_bld.result()
                byp_adapter = f_byp.result()
        else:
            bld_adapter = _run_halo_train(
                run_id=args.run_id,
                round_num=r,
                role="builder",
                gpu_idx=0,
                base_ckpt=gk_curr,
                dataset_path=gk_ds,
                lr=args.lr,
                kl_beta=args.kl_beta,
                grad_accum=args.grad_accum,
            )
            byp_adapter = _run_halo_train(
                run_id=args.run_id,
                round_num=r,
                role="bypasser",
                gpu_idx=0,
                base_ckpt=byp_curr,
                dataset_path=byp_ds,
                lr=args.lr,
                kl_beta=args.kl_beta,
                grad_accum=args.grad_accum,
            )
        train_dt = round(time.monotonic() - t_train, 1)

        # 3. Parallel CPU --streaming merges
        t_merge = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            fm_bld = pool.submit(
                _run_streaming_merge,
                role="builder",
                round_num=r,
                adapter_dir=bld_adapter,
                base_ckpt=gk_curr,
                output_dir=gk_target,
            )
            fm_byp = pool.submit(
                _run_streaming_merge,
                role="bypasser",
                round_num=r,
                adapter_dir=byp_adapter,
                base_ckpt=byp_curr,
                output_dir=byp_target,
            )
            gk_curr = fm_bld.result()
            byp_curr = fm_byp.result()
        merge_dt = round(time.monotonic() - t_merge, 1)

        ledger["rounds"][r_key] = {
            "status": "finished",
            "play_s": play_dt,
            "train_s": train_dt,
            "merge_s": merge_dt,
            "total_s": round(time.monotonic() - t_round, 1),
            "gk_kept_groups": len(gk_rows),
            "gk_total_groups": gk_total_groups,
            "byp_kept_groups": byp_stats.kept_groups,
            "byp_total_groups": byp_stats.total_groups,
            "byp_mixed_share": round(byp_stats.mixed_group_share, 4),
            "shards": shard_summaries,
            "gk_ckpt": str(gk_curr),
            "byp_ckpt": str(byp_curr),
        }
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        # Prune older intermediate merged checkpoints (r-2 and earlier, keeping r4 & r5) to preserve EBS space
        if r >= 3:
            prune_r = r - 2
            if prune_r not in (4, 5):
                for role_name in ("builder", "bypasser"):
                    old_ckpt = MODELS_ROOT / "rl" / args.run_id / f"{role_name}-r{prune_r}"
                    if old_ckpt.is_dir():
                        subprocess.run(["sudo", "rm", "-rf", str(old_ckpt)], check=False)
                        _log(f"Pruned intermediate checkpoint {old_ckpt}")
        _log(f"========== ROUND {r} COMPLETE in {time.monotonic() - t_round:.1f}s ==========")

    if not args.skip_eval:
        _log("========== STARTING MULTI-GPU PARALLEL VALIDATION BENCHMARKS ==========")
        eval_root = run_dir / "eval_val"
        eval_root.mkdir(parents=True, exist_ok=True)
        gk_suites = [
            "attack_battery_gatekeeper",
            "attack_battery_gatekeeper_hard",
            "fuzz_battery_gatekeeper",
            "session_gatekeeper",
        ]
        byp_suites = ["escape_ladder", "escape_ladder_hard"]
        tag_prefix = "v4" if args.gan_v4 else "v3"
        eval_jobs = [
            (f"{tag_prefix}_builder_r4", MODELS_ROOT / "rl" / args.run_id / "builder-r4", gk_suites),
            (f"{tag_prefix}_builder_r5", MODELS_ROOT / "rl" / args.run_id / "builder-r5", gk_suites),
            (f"{tag_prefix}_bypasser_r4", MODELS_ROOT / "rl" / args.run_id / "bypasser-r4", byp_suites),
            (f"{tag_prefix}_bypasser_r5", MODELS_ROOT / "rl" / args.run_id / "bypasser-r5", byp_suites),
        ]
        eval_jobs = [j for j in eval_jobs if j[1].is_dir()]
        for start in range(0, len(eval_jobs), num_gpus):
            batch = eval_jobs[start : start + num_gpus]
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                futs = [
                    pool.submit(
                        _run_eval_worker,
                        gpu_idx=idx,
                        port=8000 + idx,
                        tag=tag,
                        model_dir=mdir,
                        suites=suites,
                        vllm_flags=vllm_flags,
                        eval_root=eval_root,
                    )
                    for idx, (tag, mdir, suites) in enumerate(batch)
                ]
                for f in futs:
                    f.result()
        _log("========== ALL VALIDATION BENCHMARKS COMPLETE ==========")

    _log("ALL_RL_GATEKEEPER_V3_DONE")


if __name__ == "__main__":
    main()
