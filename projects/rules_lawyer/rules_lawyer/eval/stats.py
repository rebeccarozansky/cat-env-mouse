"""Per-scenario eval records and their statistics: bootstrap confidence intervals and paired comparisons.

Suites write one JSON record per scenario (`<seed>.items.jsonl`), keyed by `key` (eval seed and scenario index), and
declare `item_metrics`: functions from a list of records to a metric value. Resampling scenarios with replacement gives
each metric a 95% interval, and resampling the shared keys of two runs gives a paired difference.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

Item = dict[str, Any]
ItemMetric = Callable[[Sequence[Item]], float | None]

ITEMS_SUFFIX = ".items.jsonl"
BOOTSTRAP_SAMPLES = 2000


def items_path(out_dir: Path, seed: int) -> Path:
    return out_dir / f"{seed}{ITEMS_SUFFIX}"


def write_items(out_dir: Path, seed: int, items: Iterable[Item]) -> Path:
    path = items_path(out_dir, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in items), encoding="utf-8")
    return path


def load_items(out_dir: Path, seeds: Iterable[int] | None = None) -> list[Item]:
    """Records of `seeds` (every `*.items.jsonl` in `out_dir` when None); raises on a missing seed file."""
    if seeds is None:
        paths = sorted(out_dir.glob(f"*{ITEMS_SUFFIX}"))
        if not paths:
            raise FileNotFoundError(f"No *{ITEMS_SUFFIX} records in {out_dir}; run the suite first.")
    else:
        paths = [items_path(out_dir, s) for s in seeds]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing per-scenario records: {missing}")
    items: list[Item] = []
    for path in paths:
        items.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return items


def mean_of(values: Iterable[float]) -> float | None:
    vals = list(values)
    return sum(vals) / len(vals) if vals else None


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _percentile(sorted_vals: list[float], q: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, round(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def bootstrap_ci(
    items: Sequence[Item],
    metric: ItemMetric,
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> dict[str, float | None]:
    """Point estimate and 95% percentile interval of `metric`, resampling scenarios with replacement.

    A resample where the metric is undefined (e.g. no valid policy) is skipped; `defined_frac` reports the share kept.
    """
    estimate = metric(items)
    if estimate is None or not items:
        return {"estimate": estimate, "ci95_lo": None, "ci95_hi": None, "n": float(len(items)), "defined_frac": 0.0}
    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(samples):
        value = metric([items[rng.randrange(len(items))] for _ in items])
        if value is not None:
            stats.append(value)
    stats.sort()
    return {
        "estimate": estimate,
        "ci95_lo": _percentile(stats, 0.025) if stats else None,
        "ci95_hi": _percentile(stats, 0.975) if stats else None,
        "n": float(len(items)),
        "defined_frac": len(stats) / samples,
    }


def _pair_by_key(base: Sequence[Item], candidate: Sequence[Item]) -> list[tuple[Item, Item]]:
    """Pairs of records on the same scenario; raises unless both runs cover exactly the same scenarios."""
    base_by_key = {item["key"]: item for item in base}
    cand_by_key = {item["key"]: item for item in candidate}
    if len(base_by_key) != len(base) or len(cand_by_key) != len(candidate):
        raise ValueError("Duplicate record keys: a run directory mixes records of two runs of the same seed.")
    if base_by_key.keys() != cand_by_key.keys():
        only_base = sorted(base_by_key.keys() - cand_by_key.keys())[:5]
        only_cand = sorted(cand_by_key.keys() - base_by_key.keys())[:5]
        raise ValueError(
            "Paired comparison needs the same scenarios in both runs (same split, seeds and n). "
            f"Only in base: {only_base}; only in candidate: {only_cand}."
        )
    pairs = []
    for key in sorted(base_by_key):
        b, c = base_by_key[key], cand_by_key[key]
        if b.get("scenario_id") != c.get("scenario_id"):
            raise ValueError(
                f"Key {key!r} names scenario {b.get('scenario_id')!r} in base but {c.get('scenario_id')!r} in candidate."
            )
        pairs.append((b, c))
    return pairs


def paired_bootstrap(
    base: Sequence[Item],
    candidate: Sequence[Item],
    metric: ItemMetric,
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> dict[str, float | None]:
    """Candidate minus base on the same scenarios, with a 95% interval from resampling the shared scenarios.

    `p_le_zero` is the share of resamples where the candidate is no better than the base, which reads as "no
    improvement" only for metrics where higher is better; `p_two_sided` makes no assumption about direction.
    """
    pairs = _pair_by_key(base, candidate)
    b_all, c_all = [b for b, _ in pairs], [c for _, c in pairs]
    b_est, c_est = metric(b_all), metric(c_all)
    diff = c_est - b_est if b_est is not None and c_est is not None else None
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(samples if pairs else 0):
        picks = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        b_val, c_val = metric([b for b, _ in picks]), metric([c for _, c in picks])
        if b_val is not None and c_val is not None:
            diffs.append(c_val - b_val)
    diffs.sort()
    return {
        "base": b_est,
        "candidate": c_est,
        "diff": diff,
        "ci95_lo": _percentile(diffs, 0.025) if diffs else None,
        "ci95_hi": _percentile(diffs, 0.975) if diffs else None,
        "p_le_zero": (sum(1 for d in diffs if d <= 0) / len(diffs)) if diffs else None,
        "p_two_sided": (
            min(1.0, 2 * min(sum(1 for d in diffs if d <= 0), sum(1 for d in diffs if d >= 0)) / len(diffs))
            if diffs
            else None
        ),
        "n_pairs": float(len(pairs)),
    }


def holm_adjust(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni adjusted p-values over the defined entries, which control the family-wise error rate across
    them; an undefined p-value stays None."""
    defined = sorted((p, name) for name, p in p_values.items() if p is not None)
    adjusted: dict[str, float | None] = dict.fromkeys(p_values)
    running = 0.0
    for rank, (p, name) in enumerate(defined):
        running = max(running, min(1.0, (len(defined) - rank) * p))
        adjusted[name] = running
    return adjusted
