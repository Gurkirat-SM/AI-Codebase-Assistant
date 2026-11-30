"""Pydantic schemas for RAGBench datasets, metrics, citations, and regression reports."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

BenchmarkCategory = Literal[
    "file_symbol_lookup",
    "implementation",
    "architecture",
    "execution_flow",
    "cross_file",
    "doc_vs_code",
]

DifficultyLevel = Literal["easy", "medium", "hard"]


class BenchmarkRecord(BaseModel):
    """A single golden evaluation question with ground-truth expectations."""

    question_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    category: BenchmarkCategory
    expected_files: List[str] = Field(default_factory=list)
    expected_symbols: List[str] = Field(default_factory=list)
    expected_line_ranges: Optional[Dict[str, List[int]]] = Field(
        default=None,
        description="Optional mapping of file_path -> [start_line, end_line]",
    )
    expected_evidence: List[str] = Field(
        default_factory=list,
        description="Key facts or phrases expected in a complete, grounded answer",
    )
    reference_answer: Optional[str] = None
    difficulty: DifficultyLevel = "medium"
    expect_absent: bool = Field(
        default=False,
        description="True when the correct answer is that the requested feature/info is absent",
    )


class BenchmarkDataset(BaseModel):
    """Structured benchmark dataset independent of the application under test."""

    dataset_id: str
    version: str = "1.0.0"
    repo_name: str = "AI-Codebase-Assistant"
    description: str = ""
    records: List[BenchmarkRecord] = Field(default_factory=list)


class StageRetrievalMetrics(BaseModel):
    """Retrieval quality metrics evaluated at a specific pipeline stage."""

    stage_name: str
    k: int
    recall_at_k: float = Field(ge=0.0, le=1.0)
    precision_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    file_hit_rate: float = Field(ge=0.0, le=1.0)
    symbol_hit_rate: float = Field(ge=0.0, le=1.0)
    source_code_rate: float = Field(ge=0.0, le=1.0)
    relevant_file_diversity: int = Field(ge=0)
    retrieved_files: List[str] = Field(default_factory=list)
    retrieved_symbols: List[str] = Field(default_factory=list)


class CitationItem(BaseModel):
    """A single parsed citation from a generated answer and its validation outcome."""

    raw_citation: str
    file_path: str
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    path_valid: bool = False
    line_range_valid: bool = False
    supported_by_retrieved_context: bool = False
    reason: Optional[str] = None


class CitationValidationResult(BaseModel):
    """Aggregated deterministic citation validation results for an answer."""

    total_citations: int = 0
    valid_path_count: int = 0
    valid_line_range_count: int = 0
    supported_by_context_count: int = 0
    path_validity_rate: float = 0.0
    line_range_validity_rate: float = 0.0
    context_validity_rate: float = 0.0
    invalid_citations: List[str] = Field(default_factory=list)
    citations: List[CitationItem] = Field(default_factory=list)


class AnswerQualityResult(BaseModel):
    """Answer grounding, citation, faithfulness, and completeness evaluation."""

    citation_validation: CitationValidationResult
    claim_support_rate: float = Field(ge=0.0, le=1.0)
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    unsupported_claims: List[str] = Field(default_factory=list)
    judge_method: str = "deterministic"
    judge_model: Optional[str] = None
    judge_notes: Optional[str] = None


class QuestionEvalResult(BaseModel):
    """Complete evaluation outcome for a single benchmark question."""

    question_id: str
    question: str
    category: BenchmarkCategory
    difficulty: DifficultyLevel
    passed: bool
    failure_reason: Optional[str] = None
    final_metrics: StageRetrievalMetrics
    stage_metrics: Dict[str, StageRetrievalMetrics] = Field(default_factory=dict)
    answer_quality: Optional[AnswerQualityResult] = None
    latencies: Dict[str, float] = Field(default_factory=dict)
    generated_answer: Optional[str] = None
    retrieved_ranks: Dict[str, int] = Field(
        default_factory=dict,
        description="1-based rank of each expected file in final retrieved results",
    )


class LatencySummary(BaseModel):
    """Summary statistics for a latency stage across benchmark queries."""

    mean_sec: float = 0.0
    median_sec: float = 0.0
    p95_sec: float = 0.0
    count: int = 0


class BenchmarkConfigSnapshot(BaseModel):
    """API-key-free snapshot of RAG configuration used during a benchmark run."""

    embedding_model: str
    reranker_model: str
    gemini_model: str
    enable_hybrid: bool
    enable_reranker: bool
    enable_weighting: bool
    rrf_k: int
    bm25_weight: float
    vector_weight: float
    reranker_top_n_candidates: int
    reranker_max_candidates: int
    top_k: int
    offline_mode: bool
    use_llm_judge: bool = False


class DatasetCompatibilityReport(BaseModel):
    """Compatibility check of a benchmark dataset against a target repository."""

    dataset_id: str
    dataset_repo_name: str
    target_repo_path: str
    target_repo_name: str
    total_expected_files: int = 0
    compatible_files: List[str] = Field(default_factory=list)
    missing_files: List[str] = Field(default_factory=list)
    total_expected_symbols: int = 0
    compatible_symbols: List[str] = Field(default_factory=list)
    missing_symbols: List[str] = Field(default_factory=list)
    compatibility_percentage: float = 100.0
    is_compatible: bool = True
    repo_mismatch_warning: Optional[str] = None
    errors: List[str] = Field(default_factory=list)


class BenchmarkRunReport(BaseModel):
    """Full reproducible report for a RAGBench evaluation run."""

    run_id: str
    timestamp: str
    dataset_id: str
    dataset_version: str
    repo_path: str
    repo_name: str = ""
    dataset_compatibility: Optional[DatasetCompatibilityReport] = None
    config: BenchmarkConfigSnapshot
    total_questions: int
    passed_questions: int
    failed_questions: int
    failed_requests: int = 0
    timeout_counts: int = 0
    aggregate_retrieval: Dict[str, float] = Field(default_factory=dict)
    aggregate_answer_quality: Dict[str, float] = Field(default_factory=dict)
    latency_stats: Dict[str, LatencySummary] = Field(default_factory=dict)
    results: List[QuestionEvalResult] = Field(default_factory=list)


class RegressionComparisonReport(BaseModel):
    """Comparison between a baseline run and a candidate run."""

    baseline_run_id: str
    candidate_run_id: str
    metric_deltas: Dict[str, float] = Field(default_factory=dict)
    improved_metrics: List[str] = Field(default_factory=list)
    degraded_metrics: List[str] = Field(default_factory=list)
    unchanged_metrics: List[str] = Field(default_factory=list)
    latency_deltas: Dict[str, float] = Field(default_factory=dict)
    improved_questions: List[str] = Field(default_factory=list)
    regressed_questions: List[str] = Field(default_factory=list)
    unchanged_questions: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class FailureAnalysisItem(BaseModel):
    """Detailed diagnostic breakdown for a single failed benchmark question."""

    question_id: str
    category: BenchmarkCategory
    expected_files: List[str] = Field(default_factory=list)
    expected_symbols: List[str] = Field(default_factory=list)
    retrieved_files: List[str] = Field(default_factory=list)
    retrieved_symbols: List[str] = Field(default_factory=list)
    missing_files: List[str] = Field(default_factory=list)
    missing_symbols: List[str] = Field(default_factory=list)
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    mrr: float = 0.0
    symbol_hit_rate: float = 0.0
    lost_at_stage: str = "unknown"
    probable_cause: str = "unknown"
    failure_reason: Optional[str] = None


class FailureAnalysisReport(BaseModel):
    """Aggregated failure diagnostics for a benchmark run."""

    run_id: str
    total_questions: int
    total_failed: int
    stage_loss_counts: Dict[str, int] = Field(default_factory=dict)
    cause_counts: Dict[str, int] = Field(default_factory=dict)
    items: List[FailureAnalysisItem] = Field(default_factory=list)


class ExperimentConfig(BaseModel):
    """Named configuration for a reproducible RAGBench experiment."""

    name: str
    enable_hybrid: bool = True
    enable_reranker: bool = True
    enable_weighting: bool = True
    reranker_max_candidates: int = 25
    reranker_batch_size: int = 16
    top_k: int = 5


class MultiExperimentEntry(BaseModel):
    """Single configuration entry in a multi-config comparison."""

    label: str
    run_id: str
    pass_rate: float = 0.0
    mean_recall_at_k: float = 0.0
    mean_precision_at_k: float = 0.0
    mean_mrr: float = 0.0
    mean_file_hit_rate: float = 0.0
    mean_symbol_hit_rate: float = 0.0
    mean_reranking_sec: float = 0.0
    mean_total_retrieval_sec: float = 0.0
    quality_delta_vs_baseline: float = 0.0
    latency_delta_vs_baseline: float = 0.0
    improved_questions: List[str] = Field(default_factory=list)
    regressed_questions: List[str] = Field(default_factory=list)
    tradeoff_verdict: str = "baseline"


class MultiExperimentComparisonReport(BaseModel):
    """Comparison across multiple RAG configurations against a baseline."""

    baseline_run_id: str
    entries: List[MultiExperimentEntry] = Field(default_factory=list)
    recommended_config: Optional[str] = None
    summary_note: str = ""
    warnings: List[str] = Field(default_factory=list)

