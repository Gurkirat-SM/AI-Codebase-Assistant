"""RAGBench: Automated evaluation and benchmarking subsystem for AI Codebase Assistant."""

from backend.app.eval.schemas import (
    AnswerQualityResult,
    BenchmarkConfigSnapshot,
    BenchmarkDataset,
    BenchmarkRecord,
    BenchmarkRunReport,
    CitationItem,
    CitationValidationResult,
    LatencySummary,
    QuestionEvalResult,
    RegressionComparisonReport,
    StageRetrievalMetrics,
)

__all__ = [
    "AnswerQualityResult",
    "BenchmarkConfigSnapshot",
    "BenchmarkDataset",
    "BenchmarkRecord",
    "BenchmarkRunReport",
    "CitationItem",
    "CitationValidationResult",
    "LatencySummary",
    "QuestionEvalResult",
    "RegressionComparisonReport",
    "StageRetrievalMetrics",
]
