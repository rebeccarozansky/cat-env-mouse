"""Standalone AWS Blackwell evaluation runner for Rules Lawyer Mode 2 benchmarks.

Runs full multi-seed (n=50 x 3 = 150) validation (or heldout) suites under the exact same
`RL_SANDBOX_BACKEND=docker` + `Linux-x86_64` environment so `rl eval compare` passes strict
environment and schema verification without `--allow-mismatch`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_ROOT = Path("/home/ubuntu/models")
VLLM_IMAGE = "vllm/vllm-openai:nightly"

GK_SUITES = [
    "attack_battery_gatekeeper",
    "attack_battery_gatekeeper_hard",
    "fuzz_battery_gatekeeper",
    "session_gatekeeper",
]
BYP_SUITES = [
    "escape_ladder",
    "escape_ladder_hard",
]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _docker_rm(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)


def _wait_vllm_healthy(container_name: str, port: int, timeout_s: int = 420) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    _log(f"vLLM {container_name} ready on :{port}")
                    return
        except Exception:
            pass
        chk = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", container_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.stdout.strip() != "true":
            logs = subprocess.run(["docker", "logs", "--tail", "80", container_name], capture_output=True, text=True, check=False)
            raise RuntimeError(f"vLLM {container_name} exited prematurely:\n{logs.stdout}\n{logs.stderr}")
        time.sleep(3)
    raise TimeoutError(f"vLLM {container_name} not healthy after {timeout_s}s")


def _ensure_model_local(model_spec: str, local_dir: Path, hf_token: str, wait_repo_s: int = 1800) -> Path:
    """Ensure a model (HF repo or local path) exists locally with config.json + safetensors."""
    if (local_dir / "config.json").is_file() and any(local_dir.glob("*.safetensors")):
        _log(f"Model already present at {local_dir}")
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_repo_s
    attempt = 0
    while True:
        attempt += 1
        cmd = [
            "uv",
            "run",
            "--python",
            "3.12",
            "--with",
            "huggingface_hub",
            "python",
            "-c",
            (
                "import os, sys; from huggingface_hub import HfApi, snapshot_download; "
                f"repo={model_spec!r}; dst={str(local_dir)!r}; tok=os.environ.get('HF_TOKEN'); "
                "api=HfApi(token=tok); files=api.list_repo_files(repo, repo_type='model'); "
                "has_cfg='config.json' in files; has_st=any(f.endswith('.safetensors') for f in files); "
                "has_tok=any(f in files for f in ('tokenizer.json', 'tokenizer_config.json')); "
                "assert has_cfg and has_st and has_tok, f'Repo incomplete yet ({len(files)} files)'; "
                "snapshot_download(repo_id=repo, local_dir=dst, token=tok); "
                "print('DOWNLOADED', dst)"
            ),
        ]
        env = dict(os.environ)
        env["HF_TOKEN"] = hf_token
        env["PATH"] = f"{Path.home() / '.local/bin'}:{env.get('PATH', '')}"
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            _log(f"Downloaded {model_spec} -> {local_dir}")
            return local_dir
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Failed to download {model_spec} after {attempt} attempts:\n{res.stdout}\n{res.stderr}")
        _log(f"Waiting for {model_spec} on HF Hub (attempt {attempt}): {(res.stderr or res.stdout).strip().splitlines()[-1:]}")
        time.sleep(20)


def _run_model_eval(
    *,
    tag: str,
    model_dir: Path,
    suites: list[str],
    vllm_flags: list[str],
    out_root: Path,
    split: str,
    seeds: str,
    n: int,
    code_commit: str,
    gpu_idx: int = 0,
    port: int = 8000,
) -> dict[str, Any]:
    cname = f"vllm-eval-{tag.replace('_', '-')}"
    rel = model_dir.relative_to(MODELS_ROOT)
    model_in_container = f"/mnt/models/{rel}"

    _docker_rm(cname)
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        cname,
        "--gpus",
        f"device={gpu_idx}",
        "--ipc=host",
        "-p",
        f"{port}:{port}",
        "-v",
        f"{MODELS_ROOT}:/mnt/models:ro",
        VLLM_IMAGE,
        model_in_container,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        *vllm_flags,
    ]
    _log(f"[{tag}] Starting vLLM on GPU {gpu_idx} :{port} for {model_in_container}")
    subprocess.run(cmd, check=True)

    results: dict[str, Any] = {}
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        _wait_vllm_healthy(cname, port)
        env = dict(os.environ)
        env["RL_SANDBOX_BACKEND"] = "docker"
        env["RL_DOCKER_SANDBOX_IMAGE"] = "rules-lawyer-sandbox:latest"
        env["RL_EVAL_VLLM_URL"] = f"http://127.0.0.1:{port}/v1"
        env["RL_CODE_COMMIT"] = code_commit
        env["PATH"] = f"{Path.home() / '.local/bin'}:{env.get('PATH', '')}"

        seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
        script = r"""
import json, sys
from pathlib import Path
from rules_lawyer.eval.registry import ModelRef, run_benchmark_suite

model, port, suite, out_dir, split, seeds_json, n = (
    sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]),
    sys.argv[5], sys.argv[6], int(sys.argv[7]),
)
mref = ModelRef(raw=model, kind="checkpoint", target=model, base_url=f"http://127.0.0.1:{port}/v1")
res = run_benchmark_suite(suite, mref, seeds=json.loads(seeds_json), n=n, split=split, artifacts_root=out_dir)
(out_dir / f"{suite}_aggregate.json").write_text(json.dumps(res["aggregate"], indent=2), encoding="utf-8")
"""

        for suite in suites:
            agg_path = out_dir / f"{suite}_aggregate.json"
            if agg_path.is_file():
                _log(f"[{tag}] Skipping already-completed suite {suite}")
                results[suite] = json.loads(agg_path.read_text(encoding="utf-8"))
                continue
            t0 = time.monotonic()
            _log(f"[{tag}] Running suite={suite} split={split} seeds={seeds} n={n}")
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
                    model_in_container,
                    str(port),
                    suite,
                    str(out_dir),
                    split,
                    json.dumps(seed_list),
                    str(n),
                ],
                cwd=str(PROJECT_ROOT),
                env=env,
                check=True,
            )
            results[suite] = json.loads(agg_path.read_text(encoding="utf-8"))
            _log(f"[{tag}] Finished {suite} in {time.monotonic() - t0:.1f}s")
    finally:
        _docker_rm(cname)

    (out_root / f"{tag}_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs-json", required=True, help="JSON list of {tag, repo, local_subdir, suites}")
    parser.add_argument("--out-root", default="/home/ubuntu/eval_3d1fb6d5")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--code-commit", default="3d1fb6d52c5156a58b2b98f813b276390bf864ca")
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT_ROOT))
    from rules_lawyer.config import load_app_config

    cfg = load_app_config()
    profile = cfg.models.get_profile("inkling2-mini")
    vllm_flags = list(profile.vllm_flags)
    env_vars = _load_env_file(PROJECT_ROOT / ".env")
    hf_token = os.environ.get("HF_TOKEN") or env_vars.get("HF_TOKEN", "")

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        tag = job["tag"]
        repo = job["repo"]
        local_dir = MODELS_ROOT / job["local_subdir"]
        suites = list(job["suites"])
        _log(f"========== JOB {tag} ({repo}) -> {suites} ==========")
        mdir = _ensure_model_local(repo, local_dir, hf_token)
        _run_model_eval(
            tag=tag,
            model_dir=mdir,
            suites=suites,
            vllm_flags=vllm_flags,
            out_root=out_root,
            split=args.split,
            seeds=args.seeds,
            n=args.n,
            code_commit=args.code_commit,
        )
    _log("========== ALL EVAL JOBS COMPLETE ==========")


if __name__ == "__main__":
    main()
