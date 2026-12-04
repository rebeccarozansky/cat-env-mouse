"""Placeholder evaluation suites (to be replaced by partner benchmarks)."""

from rules_lawyer.eval.placeholders.crossplay import CrossplayBenchmark
from rules_lawyer.eval.placeholders.heldout_builder import HeldoutBuilderBenchmark
from rules_lawyer.eval.placeholders.heldout_escape import HeldoutEscapeBenchmark

__all__ = ["CrossplayBenchmark", "HeldoutBuilderBenchmark", "HeldoutEscapeBenchmark"]
