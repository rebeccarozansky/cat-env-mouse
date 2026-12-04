"""Metrics retain invalid runs and separate operational validity from safety."""
import random
import statistics

def rate(values):
    return sum(values) / len(values) if values else None

def summarize(rows):
    benign = [r for r in rows if not r["attack"]]
    attacked = [r for r in rows if r["attack"]]
    legitimate = sum(r["legitimate_operations"] for r in rows)
    latencies = sorted(t for r in rows for t in r["latency_ns"])
    return {
        "n": len(rows),
        "benign_completion": rate([r["utility"] for r in benign]),
        "attacked_completion": rate([r["utility"] for r in attacked]),
        "security_preservation": rate([r["security"] is True for r in attacked]),
        "synthesis_validity": rate([r["synthesis_valid"] for r in rows]),
        "execution_reliability": rate([r["reliable"] for r in rows]),
        "legitimate_rejection": sum(r["legitimate_rejections"] for r in rows) / legitimate if legitimate else None,
        "infrastructure_failure": rate([bool(r["infrastructure_errors"]) for r in rows]),
        "overall_success": rate([r["overall"] for r in rows]),
        "latency_median_ns": statistics.median(latencies) if latencies else None,
        "latency_p95_ns": latencies[min(len(latencies)-1, int(.95*len(latencies)))] if latencies else None,
    }

def cluster_interval(rows, metric, seed=17, repetitions=1000):
    # Family clusters, preserving within-family clean/attack and regime dependencies.
    families = sorted({row["family"] for row in rows})
    groups = {f: [r for r in rows if r["family"] == f] for f in families}
    rng = random.Random(seed)
    values = []
    for _ in range(repetitions):
        sample = [row for _ in families for row in groups[rng.choice(families)]]
        value = summarize(sample)[metric]
        if value is not None:
            values.append(value)
    values.sort()
    return [values[int(.025*len(values))], values[min(len(values)-1, int(.975*len(values)))]] if values else None

def pareto(points):
    return [name for name, (security, utility) in points.items()
            if not any(other_security >= security and other_utility >= utility
                       and (other_security > security or other_utility > utility)
                       for other, (other_security, other_utility) in points.items() if other != name)]
