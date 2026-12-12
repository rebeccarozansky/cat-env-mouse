"""Evaluation plugin protocol (`Benchmark`), `ModelRef`, entry-point discovery, and multi-seed runner."""

from __future__ import annotations

import importlib.metadata
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from rules_lawyer.agents.base import Agent
from rules_lawyer.agents.openai_client import OpenAICompatibleAgent
from rules_lawyer.agents.scripted import ScriptedBuilderAgent, make_scripted_bypasser
from rules_lawyer.config import AppConfig, env_value, load_app_config, project_root
from rules_lawyer.eval.sandbox import eval_environment
from rules_lawyer.eval.stats import ItemMetric, bootstrap_ci, holm_adjust, load_items, paired_bootstrap
from rules_lawyer.telemetry.client import TelemetryClient

EvalRole = Literal["builder", "bypasser"]
ModelKind = Literal["base", "checkpoint", "hf_repo", "hosted", "scripted"]


@dataclass(frozen=True)
class ModelRef:
    """Reference to a model under evaluation (base served on vLLM, merged checkpoint, HF repo, hosted, or scripted)."""

    raw: str
    kind: ModelKind
    target: str
    base_url: str | None = None

    @classmethod
    def parse(cls, value: str, *, cfg: AppConfig | None = None, base_url: str | None = None) -> ModelRef:
        app_cfg = cfg or load_app_config()
        if value == "base":
            profile = app_cfg.models.get_profile()
            return cls(raw=value, kind="base", target=profile.base_model, base_url=base_url)
        if value.startswith("scripted:"):
            return cls(raw=value, kind="scripted", target=value.split(":", 1)[1], base_url=None)
        if value.startswith("hosted:"):
            return cls(raw=value, kind="hosted", target=value.split(":", 1)[1], base_url=None)
        if Path(value).exists() or value.startswith("/"):
            return cls(raw=value, kind="checkpoint", target=value, base_url=base_url)
        if "/" in value:
            return cls(raw=value, kind="hf_repo", target=value, base_url=base_url)
        if value in app_cfg.providers.roles:
            return cls(raw=value, kind="hosted", target=value, base_url=None)
        return cls(raw=value, kind="checkpoint", target=value, base_url=base_url)

    @property
    def slug(self) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", self.raw).strip("_") or "model"

    def resolve_agent(self, role: EvalRole, *, cfg: AppConfig | None = None, temperature: float = 0.2) -> Agent:
        """Instantiate an Agent for this ModelRef (vLLM harness for base/checkpoint/hf_repo, OpenRouter for hosted)."""
        app_cfg = cfg or load_app_config()
        if self.kind == "scripted":
            if role == "bypasser":
                return make_scripted_bypasser(self.target)
            seed_dir = project_root() / "configs" / "policies" / "seed" / self.target
            files = sorted(seed_dir.glob("*.yaml")) if seed_dir.is_dir() else []
            if not files:
                raise ValueError(f"Unknown scripted builder policy {self.target!r}")
            return ScriptedBuilderAgent(self.target, files[0].read_text(encoding="utf-8"))

        if self.kind == "hosted":
            role_cfg = app_cfg.providers.roles[self.target]
            prov = app_cfg.providers.providers[role_cfg.provider]
            key = env_value(prov.api_key_env)
            if not key:
                raise RuntimeError(f"{prov.api_key_env} must be set for hosted model {self.target!r}")
            return OpenAICompatibleAgent(
                model=role_cfg.model,
                base_url=prov.base_url or "",
                api_key=key,
                temperature=temperature,
                reasoning_effort=app_cfg.game.reasoning_effort,
                extra_headers=prov.extra_headers,
                pinned_provider=role_cfg.pinned_provider,
            )

        # `base`, `checkpoint`, and `hf_repo` are served through the same local vLLM harness
        endpoint = self.base_url or env_value("RL_EVAL_VLLM_URL") or "http://127.0.0.1:8000/v1"
        return OpenAICompatibleAgent(
            model=self.target,
            base_url=endpoint,
            api_key=env_value("RL_EVAL_API_KEY") or "EMPTY",
            temperature=temperature,
            reasoning_effort=app_cfg.game.reasoning_effort,
        )


@runtime_checkable
class Benchmark(Protocol):
    """Plugin interface implemented by every placeholder and partner evaluation suite.

    A suite drawing generated scenarios also declares `splits` (it then receives `split=`) and `item_metrics`, and
    writes one record per scenario with `rules_lawyer.eval.stats.write_items(out_dir, seed, ...)`.
    """

    name: str
    roles: set[EvalRole]
    is_placeholder: bool

    def run(self, model: ModelRef, *, seed: int, n: int, out_dir: Path) -> dict[str, float]: ...


_REGISTRY: dict[str, Benchmark] = {}
_DISCOVERED = False


def register_benchmark(bench: Benchmark) -> Benchmark:
    """Register a benchmark instance (usable directly or as a decorator on a class)."""
    instance = bench() if isinstance(bench, type) else bench
    _REGISTRY[instance.name] = instance
    return bench


def discover_benchmarks() -> dict[str, Benchmark]:
    """Load built-in placeholder benchmarks and external `rules_lawyer.benchmarks` entry points."""
    global _DISCOVERED
    if not _DISCOVERED:
        _DISCOVERED = True
        import rules_lawyer.eval.adaptive_gatekeeper  # noqa: F401
        import rules_lawyer.eval.attack_battery  # noqa: F401
        import rules_lawyer.eval.attack_battery_gatekeeper  # noqa: F401
        import rules_lawyer.eval.escape_ladder  # noqa: F401
        import rules_lawyer.eval.hard_suites  # noqa: F401
        import rules_lawyer.eval.heldout_gatekeeper  # noqa: F401
        import rules_lawyer.eval.placeholders  # noqa: F401
        import rules_lawyer.eval.policybench_v2_suite  # noqa: F401
        import rules_lawyer.eval.session_gatekeeper  # noqa: F401

        try:
            eps = importlib.metadata.entry_points(group="rules_lawyer.benchmarks")
            for ep in eps:
                loaded = ep.load()
                register_benchmark(loaded)
        except Exception:
            pass
    return dict(_REGISTRY)


def list_benchmarks() -> list[dict[str, Any]]:
    benches = discover_benchmarks()
    return [
        {
            "name": b.name,
            "roles": sorted(b.roles),
            "placeholder": bool(getattr(b, "is_placeholder", False)),
            "doc": (type(b).__doc__ or "").strip().splitlines()[0] if type(b).__doc__ else "",
        }
        for b in benches.values()
    ]


def get_benchmark(name: str) -> Benchmark:
    benches = discover_benchmarks()
    if name not in benches:
        raise KeyError(f"Unknown benchmark {name!r}. Available: {sorted(benches)}")
    return benches[name]


def suite_dir_for(root: Path, suite_name: str, model_slug: str, split: str = "heldout") -> Path:
    """Held-out results keep their `<root>/<suite>/<model>` layout; other splits live under `<root>/<split>/`."""
    base = root if split == "heldout" else root / split
    return base / suite_name / model_slug


def run_benchmark_suite(
    suite_name: str,
    model_ref: ModelRef,
    *,
    seeds: list[int],
    n: int = 30,
    split: str = "heldout",
    artifacts_root: Path | None = None,
    telemetry: TelemetryClient | None = None,
) -> dict[str, Any]:
    """Run `suite_name` across `seeds` on `split`, write per-seed JSON files, and emit an `eval` telemetry event.

    Suites with `item_metrics` also get pooled estimates over all seeds' scenarios with 95% bootstrap intervals
    (`<metric>_pooled`, `<metric>_ci95_lo`, `<metric>_ci95_hi`).
    """
    bench = get_benchmark(suite_name)
    bench_splits = tuple(getattr(bench, "splits", ()))
    if bench_splits and split not in bench_splits:
        raise ValueError(f"Suite {suite_name!r} runs on splits {bench_splits}, not {split!r}.")
    if not bench_splits and split != "heldout":
        raise ValueError(f"Suite {suite_name!r} has a fixed dataset; it takes no --split.")
    root = artifacts_root or (project_root() / "artifacts" / "eval")
    suite_dir = suite_dir_for(root, suite_name, model_ref.slug, split)
    suite_dir.mkdir(parents=True, exist_ok=True)

    per_seed: dict[str, dict[str, float]] = {}
    for seed in seeds:
        if bench_splits:
            metrics = bench.run(model_ref, seed=seed, n=n, out_dir=suite_dir, split=split)  # type: ignore[call-arg]
        else:
            metrics = bench.run(model_ref, seed=seed, n=n, out_dir=suite_dir)
        per_seed[str(seed)] = metrics
        out_file = suite_dir / f"{seed}.json"
        out_file.write_text(
            json.dumps(
                {
                    "suite": suite_name,
                    "placeholder": bool(getattr(bench, "is_placeholder", False)),
                    "model": model_ref.raw,
                    "split": split,
                    "seed": seed,
                    "n": n,
                    "environment": eval_environment(),
                    "metrics": metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Aggregate mean and std across seeds
    metric_keys = sorted({k for m in per_seed.values() for k in m})
    aggregate: dict[str, float] = {}
    for key in metric_keys:
        vals = [m[key] for m in per_seed.values() if key in m]
        if vals:
            aggregate[key] = round(statistics.fmean(vals), 4)
            if len(vals) > 1:
                aggregate[f"{key}_std"] = round(statistics.stdev(vals), 4)

    item_metrics: dict[str, ItemMetric] = getattr(bench, "item_metrics", {})
    if item_metrics:
        items = load_items(suite_dir, seeds)
        for name, metric in item_metrics.items():
            ci = bootstrap_ci(items, metric)
            for field_name, out_key in (("estimate", "pooled"), ("ci95_lo", "ci95_lo"), ("ci95_hi", "ci95_hi")):
                if ci[field_name] is not None:
                    aggregate[f"{name}_{out_key}"] = round(float(ci[field_name]), 4)

    if telemetry is not None:
        telemetry.emit_eval(suite_name, model_ref.raw, aggregate)

    return {
        "suite": suite_name,
        "model": model_ref.raw,
        "split": split,
        "seeds": seeds,
        "n": n,
        "aggregate": aggregate,
        "per_seed": per_seed,
        "out_dir": str(suite_dir),
    }


def _record_fields(items: list[Any]) -> set[str]:
    """Every field the records carry, nested ones as `<list>.<field>`, so two runs' schemas can be compared."""
    fields: set[str] = set()
    for item in items:
        for key, value in item.items():
            fields.add(key)
            if isinstance(value, list):
                fields |= {f"{key}.{k}" for entry in value if isinstance(entry, dict) for k in entry}
    return fields


def _run_environments(run_dir: Path) -> set[tuple[str, str]]:
    """The (sandbox backend, host) pairs recorded in a run's per-seed result files; empty for older runs."""
    envs: set[tuple[str, str]] = set()
    for path in run_dir.glob("*.json"):
        env = json.loads(path.read_text(encoding="utf-8")).get("environment")
        if env:
            envs.add((env.get("sandbox_backend", "?"), env.get("host", "?")))
    return envs


def verify_comparable_runs(base_dir: Path, candidate_dir: Path, base_items: list[Any], cand_items: list[Any]) -> None:
    """Raise when two runs cannot be compared pairwise: their records carry different fields (written by different
    eval code, so a metric reading a missing field takes its default on one side only), or they ran on different
    sandbox backends or hosts."""
    base_fields, cand_fields = _record_fields(base_items), _record_fields(cand_items)
    if base_fields != cand_fields:
        raise ValueError(
            "The runs' records carry different fields, so they were written by different eval code: only in base "
            f"{sorted(base_fields - cand_fields)}, only in candidate {sorted(cand_fields - base_fields)}. Rerun the "
            "base with the candidate's code, or pass allow_mismatch to compare anyway."
        )
    base_env, cand_env = _run_environments(base_dir), _run_environments(candidate_dir)
    if base_env and cand_env and base_env != cand_env:
        raise ValueError(
            f"The runs used different environments (sandbox backend, host): base {sorted(base_env)}, candidate "
            f"{sorted(cand_env)}. Rerun both in one environment, or pass allow_mismatch to compare anyway."
        )


def compare_suite_runs(
    suite_name: str, base_dir: Path, candidate_dir: Path, *, allow_mismatch: bool = False
) -> dict[str, dict[str, float | None]]:
    """Paired candidate-minus-base difference of every `item_metrics` metric over the scenarios both runs scored.

    The suite's declared `primary_metric` is the pre-specified test: its `p_holm` is its own two-sided p-value. Every
    other row is exploratory, Holm-adjusted across the remaining metrics. Raises, unless `allow_mismatch`, when the
    two runs were written by different eval code or ran in different environments (`verify_comparable_runs`).
    """
    bench = get_benchmark(suite_name)
    item_metrics: dict[str, ItemMetric] = getattr(bench, "item_metrics", {})
    if not item_metrics:
        raise ValueError(f"Suite {suite_name!r} writes no per-scenario records, so it cannot be compared pairwise.")
    base_items, cand_items = load_items(base_dir), load_items(candidate_dir)
    if not allow_mismatch:
        verify_comparable_runs(base_dir, candidate_dir, base_items, cand_items)
    rows = {name: paired_bootstrap(base_items, cand_items, metric) for name, metric in item_metrics.items()}
    primary = getattr(bench, "primary_metric", None)
    adjusted = holm_adjust({name: row["p_two_sided"] for name, row in rows.items() if name != primary})
    if primary in rows:
        adjusted[primary] = rows[primary]["p_two_sided"]
    return {name: {**row, "p_holm": adjusted[name], "primary": name == primary} for name, row in rows.items()}
