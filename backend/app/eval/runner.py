"""Isolated benchmark execution engine for RAGBench."""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import logging
import math
import statistics
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.core.config import get_settings
from backend.app.eval.dataset_loader import (
    IncompatibleDatasetError,
    check_dataset_compatibility,
)
from backend.app.eval.metrics import (
    evaluate_answer_quality_deterministic,
    evaluate_answer_quality_with_llm_judge,
    evaluate_retrieval_stage,
    normalize_path,
)
from backend.app.eval.schemas import (
    BenchmarkConfigSnapshot,
    BenchmarkDataset,
    BenchmarkRecord,
    BenchmarkRunReport,
    LatencySummary,
    QuestionEvalResult,
    StageRetrievalMetrics,
)
from backend.app.models.schemas import QueryResult
from backend.app.services.llm import GeminiService
from backend.app.services.retriever import RagService
from backend.app.services.scanner import RepoScanner

logger = logging.getLogger(__name__)

DEFAULT_RUNS_DIR = Path(".ragbench_runs")


def compute_percentile(values: List[float], p: float) -> float:
    """Compute the p-th percentile (0-100) using linear interpolation."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 4)
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return round(d0 + d1, 4)


def summarize_latencies(all_latencies: List[Dict[str, float]]) -> Dict[str, LatencySummary]:
    """Aggregate mean, median, and p95 latency per stage across queries."""
    by_stage: Dict[str, List[float]] = {}
    for row in all_latencies:
        for key, val in row.items():
            if key.endswith("_sec") and isinstance(val, (int, float)):
                by_stage.setdefault(key, []).append(float(val))

    summaries: Dict[str, LatencySummary] = {}
    for stage, vals in sorted(by_stage.items()):
        summaries[stage] = LatencySummary(
            mean_sec=round(statistics.mean(vals), 4),
            median_sec=round(statistics.median(vals), 4),
            p95_sec=compute_percentile(vals, 95.0),
            count=len(vals),
        )
    return summaries


def _build_line_count_map(repo_path: Path) -> Dict[str, int]:
    """Scan repository files to build {relative_path: line_count} for citation validation."""
    scanner = RepoScanner(repo_path=repo_path)
    summary = scanner.scan()
    return {normalize_path(f.relative_path): f.line_count for f in summary.files}


def _evaluate_pass_fail(
    record: BenchmarkRecord,
    final_metrics: StageRetrievalMetrics,
    answer_quality: Optional[Any],
    offline_mode: bool,
) -> tuple[bool, Optional[str]]:
    """Determine whether a benchmark question passed and explain failures clearly."""
    reasons: List[str] = []

    if not record.expect_absent:
        if record.expected_files and final_metrics.file_hit_rate < 1.0:
            reasons.append(
                f"Expected file(s) {record.expected_files} not retrieved (got {final_metrics.retrieved_files[:5]})"
            )
        if record.expected_symbols and final_metrics.symbol_hit_rate < 0.5:
            reasons.append(
                f"Low symbol hit rate ({final_metrics.symbol_hit_rate:.2f}) for {record.expected_symbols}"
            )

    if not offline_mode and answer_quality is not None:
        if answer_quality.citation_validation.total_citations > 0:
            if answer_quality.citation_validation.path_validity_rate < 1.0:
                reasons.append(
                    f"Invalid citation path(s): {answer_quality.citation_validation.invalid_citations}"
                )
            elif answer_quality.citation_validation.line_range_validity_rate < 1.0:
                reasons.append(
                    f"Invalid citation line range(s): {answer_quality.citation_validation.invalid_citations}"
                )
        if answer_quality.faithfulness_score < 0.5:
            reasons.append(
                f"Low faithfulness ({answer_quality.faithfulness_score:.2f}); unsupported: {answer_quality.unsupported_claims[:2]}"
            )
        if record.expect_absent and answer_quality.completeness_score < 1.0:
            reasons.append("Expected absence/insufficiency acknowledgement was missing in answer")

    if reasons:
        return False, "; ".join(reasons)
    return True, None


class RagBenchRunner:
    """Runs isolated RAGBench evaluations without mutating production configuration."""

    def __init__(
        self,
        rag_service: Optional[RagService] = None,
        gemini_service: Optional[GeminiService] = None,
        runs_dir: str | Path = DEFAULT_RUNS_DIR,
    ):
        self.rag_service = rag_service
        self.gemini_service = gemini_service
        self.runs_dir = Path(runs_dir)

    def run_benchmark(
        self,
        dataset: BenchmarkDataset,
        repo_path: str | Path,
        top_k: int = 5,
        enable_hybrid: Optional[bool] = None,
        enable_reranker: Optional[bool] = None,
        enable_weighting: Optional[bool] = None,
        rrf_k: Optional[int] = None,
        reranker_max_candidates: Optional[int] = None,
        reranker_batch_size: Optional[int] = None,
        offline_mode: bool = True,
        use_llm_judge: bool = False,
        timeout_sec: Optional[float] = None,
        save_report: bool = True,
        indexed_file_line_counts: Optional[Dict[str, int]] = None,
        allow_incompatible: bool = False,
        min_compatibility_pct: float = 50.0,
    ) -> BenchmarkRunReport:
        """Execute all benchmark records against an isolated RagService instance."""
        settings = get_settings()
        target_repo = Path(repo_path).resolve()

        compat = check_dataset_compatibility(
            dataset=dataset,
            repo_path=target_repo,
            min_compatibility_pct=min_compatibility_pct,
        )
        if not compat.is_compatible and not allow_incompatible:
            raise IncompatibleDatasetError(
                compat.repo_mismatch_warning
                or f"Dataset '{dataset.dataset_id}' is incompatible with '{target_repo.name}' ({compat.compatibility_percentage:.1f}%)."
            )

        use_hybrid = enable_hybrid if enable_hybrid is not None else settings.ENABLE_HYBRID_SEARCH
        use_reranker = enable_reranker if enable_reranker is not None else settings.ENABLE_RERANKER
        use_weighting = enable_weighting if enable_weighting is not None else settings.ENABLE_FILE_TYPE_WEIGHTING
        eff_rrf_k = rrf_k if rrf_k is not None else settings.RRF_K
        eff_rerank_cap = (
            reranker_max_candidates
            if reranker_max_candidates is not None
            else getattr(settings, "RERANKER_MAX_CANDIDATES", 25)
        )

        # Build isolated RagService if not provided, using a temporary storage directory
        rag = self.rag_service
        temp_dir_ctx = None
        if rag is None:
            temp_dir_ctx = tempfile.TemporaryDirectory(prefix="ragbench_idx_")
            rag = RagService(storage_dir=temp_dir_ctx.name)
            rag.index_repository(repo_path=str(target_repo), persist=False)
        elif rag.vector_store is None or rag.vector_store.total_chunks == 0:
            rag.index_repository(repo_path=str(target_repo), persist=False)

        line_counts = (
            indexed_file_line_counts
            if indexed_file_line_counts is not None
            else _build_line_count_map(target_repo)
        )

        gemini = None
        effective_offline = offline_mode
        if not offline_mode:
            gemini = self.gemini_service or GeminiService()
            if gemini.client is None:
                logger.warning("GEMINI_API_KEY not configured; falling back to offline retrieval evaluation.")
                effective_offline = True

        run_id = f"run_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        results: List[QuestionEvalResult] = []
        all_latencies: List[Dict[str, float]] = []
        failed_requests = 0
        timeout_counts = 0

        try:
            for record in dataset.records:
                stage_collector: Dict[str, List[QueryResult]] = {}
                t_q_start = time.perf_counter()
                try:
                    search_kwargs: Dict[str, Any] = dict(
                        query=record.question,
                        top_k=top_k,
                        enable_hybrid=use_hybrid,
                        enable_reranker=use_reranker,
                        enable_weighting=use_weighting,
                        rrf_k=eff_rrf_k,
                        reranker_max_candidates=eff_rerank_cap,
                        stage_collector=stage_collector,
                    )
                    if reranker_batch_size is not None:
                        search_kwargs["reranker_batch_size"] = reranker_batch_size
                    resp = rag.search(**search_kwargs)
                    q_latencies = dict(resp.latencies or {})

                    # Evaluate each captured stage
                    stage_metrics: Dict[str, StageRetrievalMetrics] = {}
                    for stage_name, stage_res in stage_collector.items():
                        stage_metrics[stage_name] = evaluate_retrieval_stage(
                            stage_name=stage_name,
                            results=stage_res,
                            record=record,
                            k=top_k,
                        )

                    final_metrics = evaluate_retrieval_stage(
                        stage_name="final",
                        results=resp.results,
                        record=record,
                        k=len(resp.results) or top_k,
                    )

                    # Compute 1-based rank of each expected file in final results
                    seen_rank_files: List[str] = []
                    for r in resp.results:
                        nf = normalize_path(r.chunk.file_path)
                        if nf not in seen_rank_files:
                            seen_rank_files.append(nf)
                    retrieved_ranks: Dict[str, int] = {}
                    for exp_f in record.expected_files:
                        nexp = normalize_path(exp_f)
                        if nexp in seen_rank_files:
                            retrieved_ranks[nexp] = seen_rank_files.index(nexp) + 1

                    # Answer generation & quality evaluation (when online)
                    generated_answer: Optional[str] = None
                    answer_quality = None
                    if not effective_offline and gemini is not None:
                        t_llm_start = time.perf_counter()
                        chunks = [r.chunk for r in resp.results]
                        generated_answer = gemini.generate_answer(record.question, chunks)
                        q_latencies["llm_generation_sec"] = round(time.perf_counter() - t_llm_start, 4)

                        answer_quality = evaluate_answer_quality_deterministic(
                            answer_text=generated_answer,
                            record=record,
                            retrieved_chunks=chunks,
                            indexed_file_line_counts=line_counts,
                        )
                        if use_llm_judge:
                            answer_quality = evaluate_answer_quality_with_llm_judge(
                                gemini_service=gemini,
                                question=record.question,
                                answer_text=generated_answer,
                                record=record,
                                retrieved_chunks=chunks,
                                deterministic_result=answer_quality,
                            )
                    else:
                        q_latencies["llm_generation_sec"] = 0.0

                    total_q_sec = round(time.perf_counter() - t_q_start, 4)
                    q_latencies["total_query_sec"] = total_q_sec
                    if timeout_sec is not None and total_q_sec > timeout_sec:
                        timeout_counts += 1

                    all_latencies.append(q_latencies)
                    passed, failure_reason = _evaluate_pass_fail(
                        record, final_metrics, answer_quality, effective_offline
                    )

                    results.append(
                        QuestionEvalResult(
                            question_id=record.question_id,
                            question=record.question,
                            category=record.category,
                            difficulty=record.difficulty,
                            passed=passed,
                            failure_reason=failure_reason,
                            final_metrics=final_metrics,
                            stage_metrics=stage_metrics,
                            answer_quality=answer_quality,
                            latencies=q_latencies,
                            generated_answer=generated_answer,
                            retrieved_ranks=retrieved_ranks,
                        )
                    )

                except Exception as exc:
                    failed_requests += 1
                    logger.error("RAGBench query '%s' failed: %s", record.question_id, exc)
                    empty_metrics = StageRetrievalMetrics(
                        stage_name="final",
                        k=top_k,
                        recall_at_k=0.0,
                        precision_at_k=0.0,
                        mrr=0.0,
                        file_hit_rate=0.0,
                        symbol_hit_rate=0.0,
                        source_code_rate=0.0,
                        relevant_file_diversity=0,
                    )
                    results.append(
                        QuestionEvalResult(
                            question_id=record.question_id,
                            question=record.question,
                            category=record.category,
                            difficulty=record.difficulty,
                            passed=False,
                            failure_reason=f"Execution error: {exc}",
                            final_metrics=empty_metrics,
                            latencies={"total_query_sec": round(time.perf_counter() - t_q_start, 4)},
                        )
                    )
        finally:
            if temp_dir_ctx is not None:
                temp_dir_ctx.cleanup()

        total_q = len(results)
        passed_q = sum(1 for r in results if r.passed)

        agg_retrieval: Dict[str, float] = {}
        if results:
            agg_retrieval = {
                "pass_rate": round(passed_q / total_q, 4),
                "mean_recall_at_k": round(statistics.mean(r.final_metrics.recall_at_k for r in results), 4),
                "mean_precision_at_k": round(statistics.mean(r.final_metrics.precision_at_k for r in results), 4),
                "mean_mrr": round(statistics.mean(r.final_metrics.mrr for r in results), 4),
                "mean_file_hit_rate": round(statistics.mean(r.final_metrics.file_hit_rate for r in results), 4),
                "mean_symbol_hit_rate": round(statistics.mean(r.final_metrics.symbol_hit_rate for r in results), 4),
                "mean_source_code_rate": round(statistics.mean(r.final_metrics.source_code_rate for r in results), 4),
                "mean_relevant_file_diversity": round(
                    statistics.mean(r.final_metrics.relevant_file_diversity for r in results), 4
                ),
            }

        aq_items = [r.answer_quality for r in results if r.answer_quality is not None]
        agg_aq: Dict[str, float] = {}
        if aq_items:
            agg_aq = {
                "mean_citation_path_validity": round(
                    statistics.mean(a.citation_validation.path_validity_rate for a in aq_items), 4
                ),
                "mean_citation_line_range_validity": round(
                    statistics.mean(a.citation_validation.line_range_validity_rate for a in aq_items), 4
                ),
                "mean_citation_context_validity": round(
                    statistics.mean(a.citation_validation.context_validity_rate for a in aq_items), 4
                ),
                "mean_claim_support_rate": round(statistics.mean(a.claim_support_rate for a in aq_items), 4),
                "mean_faithfulness": round(statistics.mean(a.faithfulness_score for a in aq_items), 4),
                "mean_completeness": round(statistics.mean(a.completeness_score for a in aq_items), 4),
            }

        config_snapshot = BenchmarkConfigSnapshot(
            embedding_model=settings.EMBEDDING_MODEL_NAME,
            reranker_model=settings.RERANKER_MODEL_NAME,
            gemini_model=settings.GEMINI_MODEL,
            enable_hybrid=use_hybrid,
            enable_reranker=use_reranker,
            enable_weighting=use_weighting,
            rrf_k=eff_rrf_k,
            bm25_weight=settings.BM25_WEIGHT,
            vector_weight=settings.VECTOR_WEIGHT,
            reranker_top_n_candidates=settings.RERANKER_TOP_N_CANDIDATES,
            reranker_max_candidates=eff_rerank_cap,
            top_k=top_k,
            offline_mode=effective_offline,
            use_llm_judge=use_llm_judge and not effective_offline,
        )

        report = BenchmarkRunReport(
            run_id=run_id,
            timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            repo_path=str(target_repo),
            repo_name=target_repo.name,
            dataset_compatibility=compat,
            config=config_snapshot,
            total_questions=total_q,
            passed_questions=passed_q,
            failed_questions=total_q - passed_q,
            failed_requests=failed_requests,
            timeout_counts=timeout_counts,
            aggregate_retrieval=agg_retrieval,
            aggregate_answer_quality=agg_aq,
            latency_stats=summarize_latencies(all_latencies),
            results=results,
        )

        if save_report:
            self.save_report(report)

        return report

    def save_report(self, report: BenchmarkRunReport) -> Path:
        """Persist benchmark run report as JSON without storing API keys."""
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.runs_dir / f"{report.run_id}.json"
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return out_path

    def load_report(self, run_id: str) -> BenchmarkRunReport:
        """Load a previously saved benchmark run report by run_id."""
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Benchmark run report not found: {path}")
        return BenchmarkRunReport.model_validate_json(path.read_text(encoding="utf-8"))

    def list_runs(self) -> List[str]:
        """List saved run IDs ordered newest-first."""
        if not self.runs_dir.exists():
            return []
        return sorted((p.stem for p in self.runs_dir.glob("run_*.json")), reverse=True)


def export_report_csv(report: BenchmarkRunReport) -> str:
    """Export per-question benchmark results to CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "run_id",
        "question_id",
        "category",
        "difficulty",
        "passed",
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "file_hit_rate",
        "symbol_hit_rate",
        "source_code_rate",
        "relevant_file_diversity",
        "citation_path_validity",
        "citation_context_validity",
        "faithfulness_score",
        "completeness_score",
        "total_query_sec",
        "failure_reason",
    ])
    for r in report.results:
        aq = r.answer_quality
        writer.writerow([
            report.run_id,
            r.question_id,
            r.category,
            r.difficulty,
            r.passed,
            r.final_metrics.recall_at_k,
            r.final_metrics.precision_at_k,
            r.final_metrics.mrr,
            r.final_metrics.file_hit_rate,
            r.final_metrics.symbol_hit_rate,
            r.final_metrics.source_code_rate,
            r.final_metrics.relevant_file_diversity,
            aq.citation_validation.path_validity_rate if aq else "",
            aq.citation_validation.context_validity_rate if aq else "",
            aq.faithfulness_score if aq else "",
            aq.completeness_score if aq else "",
            r.latencies.get("total_query_sec", ""),
            r.failure_reason or "",
        ])
    return buf.getvalue()
