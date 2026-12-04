"""Evaluation plugin interface (`Benchmark`, `ModelRef`, registry) and placeholder suites."""

from rules_lawyer.eval.registry import (
    Benchmark,
    ModelRef,
    discover_benchmarks,
    get_benchmark,
    list_benchmarks,
    register_benchmark,
    run_benchmark_suite,
)

__all__ = [
    "Benchmark",
    "ModelRef",
    "discover_benchmarks",
    "get_benchmark",
    "list_benchmarks",
    "register_benchmark",
    "run_benchmark_suite",
]
