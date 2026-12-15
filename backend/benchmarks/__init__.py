"""Automated benchmark suite and quality rubric for Mark."""

from backend.benchmarks.rubric import BenchmarkRubricScorer, QualityScoreBreakdown, rubric_scorer
from backend.benchmarks.suite import BENCHMARK_TESTS, BenchmarkRunner
from backend.benchmarks.reporter import generate_comparison_reports

__all__ = [
    "BENCHMARK_TESTS",
    "BenchmarkRubricScorer",
    "BenchmarkRunner",
    "QualityScoreBreakdown",
    "generate_comparison_reports",
    "rubric_scorer",
]
