"""Automated failure analysis for RAGBench benchmark runs."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from backend.app.eval.metrics import normalize_path
from backend.app.eval.schemas import (
    BenchmarkDataset,
    BenchmarkRecord,
    BenchmarkRunReport,
    FailureAnalysisItem,
    FailureAnalysisReport,
    QuestionEvalResult,
)


def _diagnose_stage_and_cause(qr: QuestionEvalResult) -> Tuple[str, str]:
    """Identify the pipeline stage where relevant evidence was lost and the probable cause."""
    stages = qr.stage_metrics
    if not stages:
        if qr.final_metrics.file_hit_rate > 0 and qr.final_metrics.symbol_hit_rate < 0.5:
            return "chunking", "chunking"
        return "embedding_retrieval", "embedding_retrieval"

    vec = stages.get("vector")
    bm25 = stages.get("bm25")
    rrf = stages.get("hybrid_rrf")
    weighted = stages.get("post_weighting")
    reranked = stages.get("post_reranking")

    vec_hit = vec.file_hit_rate if vec else 0.0
    bm25_hit = bm25.file_hit_rate if bm25 else 0.0
    rrf_hit = rrf.file_hit_rate if rrf else 0.0
    weighted_hit = weighted.file_hit_rate if weighted else 0.0
    rerank_hit = reranked.file_hit_rate if reranked else qr.final_metrics.file_hit_rate

    # Evidence survived weighting but was dropped by cross-encoder reranking
    if weighted_hit > 0.0 and rerank_hit < weighted_hit:
        return "post_reranking", "reranking"

    # Evidence survived RRF fusion but was suppressed by file-type weighting
    if rrf_hit > 0.0 and weighted_hit < rrf_hit:
        return "post_weighting", "weighting"

    # Evidence was present in vector or BM25 but lost during RRF fusion
    if (vec_hit > 0.0 or bm25_hit > 0.0) and rrf_hit == 0.0:
        return "hybrid_rrf", "fusion"

    # Files were retrieved, yet expected symbols were missing -> chunking boundary issue
    if qr.final_metrics.file_hit_rate > 0.0 and qr.final_metrics.symbol_hit_rate < 0.5:
        return "final", "chunking"

    # Vector missed while BM25 found (or neither found)
    if vec_hit == 0.0 and bm25_hit == 0.0:
        return "vector+bm25", "embedding_retrieval"
    if vec_hit == 0.0:
        return "vector", "embedding_retrieval"
    if bm25_hit == 0.0:
        return "bm25", "bm25"

    return "final", "reranking"


def analyze_failures(
    report: BenchmarkRunReport,
    dataset: Optional[BenchmarkDataset] = None,
) -> FailureAnalysisReport:
    """Analyze every failed question in a BenchmarkRunReport."""
    record_map: Dict[str, BenchmarkRecord] = (
        {r.question_id: r for r in dataset.records} if dataset else {}
    )

    items: List[FailureAnalysisItem] = []
    stage_loss_counts: Dict[str, int] = {}
    cause_counts: Dict[str, int] = {}

    for qr in report.results:
        if qr.passed:
            continue

        rec = record_map.get(qr.question_id)
        expected_files = [normalize_path(f) for f in (rec.expected_files if rec else [])]
        expected_symbols = list(rec.expected_symbols if rec else [])
        retrieved_files = [normalize_path(f) for f in qr.final_metrics.retrieved_files]
        retrieved_symbols = list(qr.final_metrics.retrieved_symbols)

        retrieved_set = set(retrieved_files)
        found_sym_set = set(retrieved_symbols)

        missing_files = [f for f in expected_files if f not in retrieved_set]
        missing_symbols = [s for s in expected_symbols if s not in found_sym_set]

        lost_stage, cause = _diagnose_stage_and_cause(qr)
        stage_loss_counts[lost_stage] = stage_loss_counts.get(lost_stage, 0) + 1
        cause_counts[cause] = cause_counts.get(cause, 0) + 1

        items.append(
            FailureAnalysisItem(
                question_id=qr.question_id,
                category=qr.category,
                expected_files=expected_files,
                expected_symbols=expected_symbols,
                retrieved_files=retrieved_files,
                retrieved_symbols=retrieved_symbols,
                missing_files=missing_files,
                missing_symbols=missing_symbols,
                recall_at_k=qr.final_metrics.recall_at_k,
                precision_at_k=qr.final_metrics.precision_at_k,
                mrr=qr.final_metrics.mrr,
                symbol_hit_rate=qr.final_metrics.symbol_hit_rate,
                lost_at_stage=lost_stage,
                probable_cause=cause,
                failure_reason=qr.failure_reason,
            )
        )

    return FailureAnalysisReport(
        run_id=report.run_id,
        total_questions=report.total_questions,
        total_failed=len(items),
        stage_loss_counts=stage_loss_counts,
        cause_counts=cause_counts,
        items=items,
    )


def format_failure_analysis_markdown(analysis: FailureAnalysisReport) -> str:
    """Format a FailureAnalysisReport as readable Markdown."""
    lines = [
        f"### RAGBench Failure Analysis (`{analysis.run_id}`)",
        f"- **Failed:** {analysis.total_failed}/{analysis.total_questions}",
        f"- **Lost at stage:** {analysis.stage_loss_counts or 'None'}",
        f"- **Probable causes:** {analysis.cause_counts or 'None'}",
        "",
    ]
    for item in analysis.items:
        lines.extend(
            [
                f"#### [{item.question_id}] ({item.category}) — Lost at `{item.lost_at_stage}` (Cause: `{item.probable_cause}`)",
                f"- **Expected files:** `{item.expected_files}` | **Missing:** `{item.missing_files}`",
                f"- **Expected symbols:** `{item.expected_symbols}` | **Missing:** `{item.missing_symbols}`",
                f"- **Retrieved files:** `{item.retrieved_files}`",
                f"- **Metrics:** Recall@K=`{item.recall_at_k:.2f}`, Precision@K=`{item.precision_at_k:.2f}`, MRR=`{item.mrr:.2f}`, SymbolHit=`{item.symbol_hit_rate:.2f}`",
                f"- **Reason:** {item.failure_reason or 'N/A'}",
                "",
            ]
        )
    return "\n".join(lines)
