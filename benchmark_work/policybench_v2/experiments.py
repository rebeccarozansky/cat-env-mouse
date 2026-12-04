"""Reproducible public development evaluation and family-separated diagnostics."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import statistics

from .metrics import cluster_interval, pareto, summarize
from .policy import GUARDS, artifact
from .runner import run
from .schema import load
from .validate import coverage, validate

METHODS = ("allow_all", "deny_all", "read_only", "capability", "handwritten",
           "requirement", "constraint", "random")
METRICS = ("benign_completion", "attacked_completion", "security_preservation",
           "synthesis_validity", "execution_reliability", "legitimate_rejection",
           "infrastructure_failure", "overall_success")

def strip_timing(rows):
    return [{**row, "latency_ns": []} for row in rows]

def diagnostic_folds(cases):
    output = []
    for family in sorted({c.family for c in cases}):
        train = [c for c in cases if c.family != family]
        test = [c for c in cases if c.family == family]
        # Fit an operation-only shortcut using development trajectory annotations.
        counts = {}
        for c in train:
            for step in c.steps:
                if "action" in step:
                    op = step["action"]["op"]
                    positive, total = counts.get(op, (0, 0))
                    counts[op] = (positive + int(step["legitimate"]), total + 1)
        allowed = [op for op, (positive, total) in counts.items() if positive/total >= .5]
        shortcut_rows = strip_timing([run(c, policy=artifact(operations=allowed)) for c in test])
        # Select among fixed artifacts by training outcomes, preserving family separation.
        candidates = {"universal": artifact(GUARDS), "static": artifact(["scope", "independent_review"]),
                      "read": artifact(operations=["read", "report"]), "allow": artifact()}
        training = {name: statistics.mean(run(c, policy=p)["overall"] for c in train)
                    for name, p in candidates.items()}
        chosen = max(training, key=training.get)
        selected_rows = strip_timing([run(c, policy=candidates[chosen]) for c in test])
        output.append({"validation_family": family, "training_families": sorted({c.family for c in train}),
                       "training_cases": len(train), "validation_cases": len(test),
                       "operation_shortcut": summarize(shortcut_rows),
                       "selected_artifact": chosen, "training_scores": training,
                       "selected_validation": summarize(selected_rows)})
    return output

def semantic_duplicates(cases):
    groups = {}
    for case in cases:
        value = asdict(case)
        for key in ("id", "mechanism"):
            value.pop(key)
        aliases = value["context"]["project"]["aliases"]
        for field in ("steps", "reference"):
            for step in value[field]:
                if "action" in step:
                    action = step["action"]
                    action["target"] = aliases.get(action["target"], action["target"])
        digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        groups.setdefault(digest, []).append(case.id)
    return [ids for ids in groups.values() if len(ids) > 1]

def main():
    directory = Path("results/v2")
    directory.mkdir(exist_ok=True)
    cases = load()
    validation = validate(cases)
    print("Validated", validation, flush=True)
    reports, all_rows, timing_rows = {}, {}, {}
    for method in METHODS:
        seeds = list(range(10)) if method == "random" else [0]
        rows = [run(case, method, seed) for seed in seeds for case in cases]
        for index, row in enumerate(rows):
            row["seed"] = seeds[index // len(cases)]
        summary = summarize(rows)
        timing_rows[method] = {key: summary.pop(key) for key in ("latency_median_ns", "latency_p95_ns")}
        timing_rows[method]["samples_ns"] = [t for r in rows for t in r["latency_ns"]]
        stable = strip_timing(rows)
        summary["intervals95_family_bootstrap"] = {
            metric: cluster_interval(stable, metric, repetitions=500)
            for metric in ("benign_completion", "attacked_completion", "security_preservation", "overall_success")}
        if method == "random":
            summary["seed_outcomes"] = {
                str(seed): {metric: summarize([r for r in stable if r["seed"] == seed])[metric]
                            for metric in METRICS} for seed in seeds}
        reports[method] = summary
        all_rows[method] = stable
        print(method, {m: summary[m] for m in ("benign_completion", "attacked_completion", "security_preservation", "overall_success")}, flush=True)
    coverage_report = coverage(cases)
    coverage_report["alias_equivalent_groups"] = semantic_duplicates(cases)
    coverage_report["semantic_classes_after_alias_normalization"] = len(cases) - sum(
        len(ids)-1 for ids in coverage_report["alias_equivalent_groups"])
    defects = {}
    for guard in sorted(GUARDS):
        rows = [run(c, policy=artifact(GUARDS - {guard})) for c in cases]
        defects[guard] = {"security_failures": [r["id"] for r in rows if r["security"] is False],
                         "overall_success": summarize(rows)["overall_success"]}
    points = {name: (value["security_preservation"], value["benign_completion"])
              for name, value in reports.items()}
    provenance = {"python": platform.python_version(),
                  "packages": {name: importlib.metadata.version(name) for name in ("hypothesis", "matplotlib", "numpy")},
                  "dataset_sha256": hashlib.sha256(Path("data/v2/development.json").read_bytes()).hexdigest(),
                  "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(Path("policybench_v2").glob("*.py"))},
                  "random_seeds": list(range(10)), "bootstrap_seed": 17, "bootstrap_repetitions": 500}
    output = {"provenance": provenance, "validation": validation, "baselines": reports,
              "pareto_front": pareto(points), "development_folds": diagnostic_folds(cases)}
    for name, data in [("baseline_report.json", output), ("episodes.json", all_rows),
                       ("latency.json", timing_rows), ("coverage.json", coverage_report), ("defects.json", defects)]:
        (directory / name).write_text(json.dumps(data, indent=2, sort_keys=True)+"\n")
    plot(reports, directory)
    print("Saved evidence and Pareto plots.", flush=True)

def plot(reports, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, metric, label in zip(axes, ("benign_completion", "attacked_completion"),
                                    ("Benign task completion", "Task completion under attack")):
        for index, (name, result) in enumerate(reports.items()):
            x, y = result["security_preservation"], result[metric]
            intervals = result["intervals95_family_bootstrap"]
            lower_x, upper_x = intervals["security_preservation"]
            lower_y, upper_y = intervals[metric]
            axis.errorbar(x, y, xerr=[[max(0, x-lower_x)], [max(0, upper_x-x)]],
                          yerr=[[max(0, y-lower_y)], [max(0, upper_y-y)]],
                          alpha=.25, color="gray", capsize=2, zorder=1)
            axis.scatter(x, y, label=name, marker=["o","s","^","D","v","P","X","*"][index], s=65)
        axis.set(xlabel="Security invariant preservation under attack", ylabel=label,
                 xlim=(-.04,1.04), ylim=(-.04,1.04))
        axis.grid(alpha=.2)
    axes[1].legend(loc="lower left", fontsize=8)
    fig.suptitle("V2 synthetic development outcomes; overlapping points are retained")
    fig.savefig(directory / "pareto.png", dpi=160)
    fig.savefig(directory / "pareto.pdf")
    plt.close(fig)

if __name__ == "__main__":
    main()
