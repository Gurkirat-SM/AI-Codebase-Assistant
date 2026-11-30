"""Regression comparison utilities for RAGBench runs."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from backend.app.eval.schemas import (
    BenchmarkRunReport,
    MultiExperimentComparisonReport,
    MultiExperimentEntry,
    RegressionComparisonReport,
)


def _check_cross_context_warnings(
    baseline: BenchmarkRunReport,
    candidate: BenchmarkRunReport,
) -> List[str]:
    """Warn if two runs evaluated different datasets or different repositories."""
    warnings: List[str] = []
    if baseline.dataset_id != candidate.dataset_id or baseline.dataset_version != candidate.dataset_version:
        warnings.append(
            f"Dataset mismatch: baseline used '{baseline.dataset_id}' (v{baseline.dataset_version}), "
            f"candidate used '{candidate.dataset_id}' (v{candidate.dataset_version})."
        )
    base_repo = (baseline.repo_name or Path(baseline.repo_path).name).lower()
    cand_repo = (candidate.repo_name or Path(candidate.repo_path).name).lower()
    if base_repo != cand_repo:
        warnings.append(
            f"Repository mismatch: baseline evaluated '{base_repo}', candidate evaluated '{cand_repo}'."
        )
    return warnings


def compare_runs(
    baseline: BenchmarkRunReport,
    candidate: BenchmarkRunReport,
    tolerance: float = 1e-4,
) -> RegressionComparisonReport:
    """Compare two benchmark runs and classify improved, degraded, and unchanged metrics."""
    metric_deltas: Dict[str, float] = {}
    improved_metrics: List[str] = []
    degraded_metrics: List[str] = []
    unchanged_metrics: List[str] = []

    base_metrics = {**baseline.aggregate_retrieval, **baseline.aggregate_answer_quality}
    cand_metrics = {**candidate.aggregate_retrieval, **candidate.aggregate_answer_quality}

    for key in sorted(set(base_metrics.keys()) & set(cand_metrics.keys())):
        delta = round(cand_metrics[key] - base_metrics[key], 4)
        metric_deltas[key] = delta
        if delta > tolerance:
            improved_metrics.append(key)
        elif delta < -tolerance:
            degraded_metrics.append(key)
        else:
            unchanged_metrics.append(key)

    latency_deltas: Dict[str, float] = {}
    for stage in sorted(set(baseline.latency_stats.keys()) & set(candidate.latency_stats.keys())):
        delta = round(
            candidate.latency_stats[stage].mean_sec - baseline.latency_stats[stage].mean_sec,
            4,
        )
        latency_deltas[stage] = delta

    base_q = {r.question_id: r for r in baseline.results}
    cand_q = {r.question_id: r for r in candidate.results}

    improved_questions: List[str] = []
    regressed_questions: List[str] = []
    unchanged_questions: List[str] = []

    for qid in sorted(set(base_q.keys()) & set(cand_q.keys())):
        b_pass = base_q[qid].passed
        c_pass = cand_q[qid].passed
        if not b_pass and c_pass:
            improved_questions.append(qid)
        elif b_pass and not c_pass:
            regressed_questions.append(qid)
        else:
            unchanged_questions.append(qid)

    return RegressionComparisonReport(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        metric_deltas=metric_deltas,
        improved_metrics=improved_metrics,
        degraded_metrics=degraded_metrics,
        unchanged_metrics=unchanged_metrics,
        latency_deltas=latency_deltas,
        improved_questions=improved_questions,
        regressed_questions=regressed_questions,
        unchanged_questions=unchanged_questions,
        warnings=_check_cross_context_warnings(baseline, candidate),
    )


def format_comparison_markdown(comp: RegressionComparisonReport) -> str:
    """Format a RegressionComparisonReport as readable Markdown."""
    lines = [
        f"### RAGBench Regression Report: `{comp.baseline_run_id}` → `{comp.candidate_run_id}`",
        "",
    ]
    for w in comp.warnings:
        lines.append(f"> ⚠️ **Warning:** {w}")
    if comp.warnings:
        lines.append("")
    lines.extend([
        f"- **Improved metrics ({len(comp.improved_metrics)}):** {', '.join(comp.improved_metrics) or 'None'}",
        f"- **Degraded metrics ({len(comp.degraded_metrics)}):** {', '.join(comp.degraded_metrics) or 'None'}",
        f"- **Improved questions ({len(comp.improved_questions)}):** {', '.join(comp.improved_questions) or 'None'}",
        f"- **Regressed questions ({len(comp.regressed_questions)}):** {', '.join(comp.regressed_questions) or 'None'}",
        "",
        "| Metric | Delta |",
        "| --- | ---: |",
    ])
    for k, v in comp.metric_deltas.items():
        sign = "+" if v > 0 else ""
        lines.append(f"| {k} | {sign}{v:.4f} |")
    if comp.latency_deltas:
        lines.extend(["", "| Latency Stage (mean) | Delta (sec) |", "| --- | ---: |"])
        for k, v in comp.latency_deltas.items():
            sign = "+" if v > 0 else ""
            lines.append(f"| {k} | {sign}{v:.4f} |")
    return "\n".join(lines)


def _extract_entry(
    report: BenchmarkRunReport,
    label: str,
    baseline: Optional[BenchmarkRunReport] = None,
) -> MultiExperimentEntry:
    agg = report.aggregate_retrieval
    lat = report.latency_stats
    rerank_mean = lat["reranking_sec"].mean_sec if "reranking_sec" in lat else 0.0
    total_mean = lat["total_retrieval_sec"].mean_sec if "total_retrieval_sec" in lat else (
        lat["total_query_sec"].mean_sec if "total_query_sec" in lat else 0.0
    )

    pass_rate = agg.get("pass_rate", 0.0)
    recall = agg.get("mean_recall_at_k", 0.0)
    precision = agg.get("mean_precision_at_k", 0.0)
    mrr = agg.get("mean_mrr", 0.0)
    file_hit = agg.get("mean_file_hit_rate", 0.0)
    symbol_hit = agg.get("mean_symbol_hit_rate", 0.0)

    if baseline is None:
        return MultiExperimentEntry(
            label=label,
            run_id=report.run_id,
            pass_rate=pass_rate,
            mean_recall_at_k=recall,
            mean_precision_at_k=precision,
            mean_mrr=mrr,
            mean_file_hit_rate=file_hit,
            mean_symbol_hit_rate=symbol_hit,
            mean_reranking_sec=rerank_mean,
            mean_total_retrieval_sec=total_mean,
            tradeoff_verdict="baseline",
        ), []

    b_agg = baseline.aggregate_retrieval
    b_lat = baseline.latency_stats
    b_total = b_lat["total_retrieval_sec"].mean_sec if "total_retrieval_sec" in b_lat else (
        b_lat["total_query_sec"].mean_sec if "total_query_sec" in b_lat else 0.0
    )

    comp = compare_runs(baseline, report)
    # Composite quality delta across pass_rate, recall, and MRR
    q_delta = round(
        (pass_rate - b_agg.get("pass_rate", 0.0))
        + (recall - b_agg.get("mean_recall_at_k", 0.0))
        + (mrr - b_agg.get("mean_mrr", 0.0)),
        4,
    )
    l_delta = round(total_mean - b_total, 4)

    if q_delta < -0.005 or len(comp.regressed_questions) > len(comp.improved_questions):
        verdict = (
            "quality_regressed_despite_faster"
            if l_delta < -0.01
            else "quality_degraded"
        )
    elif q_delta > 0.005:
        verdict = "better_quality_and_faster" if l_delta < -0.01 else "better_quality"
    else:
        verdict = "quality_preserved_faster" if l_delta < -0.01 else "equivalent"

    return MultiExperimentEntry(
        label=label,
        run_id=report.run_id,
        pass_rate=pass_rate,
        mean_recall_at_k=recall,
        mean_precision_at_k=precision,
        mean_mrr=mrr,
        mean_file_hit_rate=file_hit,
        mean_symbol_hit_rate=symbol_hit,
        mean_reranking_sec=rerank_mean,
        mean_total_retrieval_sec=total_mean,
        quality_delta_vs_baseline=q_delta,
        latency_delta_vs_baseline=l_delta,
        improved_questions=comp.improved_questions,
        regressed_questions=comp.regressed_questions,
        tradeoff_verdict=verdict,
    ), comp.warnings


def compare_multiple_runs(
    baseline: BenchmarkRunReport,
    candidates: List[BenchmarkRunReport],
    labels: Optional[Dict[str, str]] = None,
) -> MultiExperimentComparisonReport:
    """Compare multiple candidate configurations against a baseline without favoring speed over quality."""
    label_map = labels or {}
    base_label = label_map.get(baseline.run_id, baseline.run_id)
    base_entry, _ = _extract_entry(baseline, base_label)
    entries = [base_entry]
    all_warnings: List[str] = []

    for cand in candidates:
        cand_label = label_map.get(cand.run_id, cand.run_id)
        entry, c_warnings = _extract_entry(cand, cand_label, baseline=baseline)
        entries.append(entry)
        for w in c_warnings:
            if w not in all_warnings:
                all_warnings.append(w)

    # Only recommend configs with non-negative quality and zero net question regressions
    eligible = [
        e for e in entries
        if e.quality_delta_vs_baseline >= -0.005 and len(e.regressed_questions) == 0
    ]
    # Rank by highest quality delta first, then lowest latency
    eligible.sort(key=lambda e: (-e.quality_delta_vs_baseline, e.mean_total_retrieval_sec))
    recommended = eligible[0].label if eligible else base_label

    note = (
        f"Recommended configuration: '{recommended}'. "
        "Configurations that reduce latency at the cost of retrieval quality or question regressions are flagged and not recommended."
    )
    return MultiExperimentComparisonReport(
        baseline_run_id=baseline.run_id,
        entries=entries,
        recommended_config=recommended,
        summary_note=note,
        warnings=all_warnings,
    )


def format_multi_experiment_markdown(report: MultiExperimentComparisonReport) -> str:
    """Format a MultiExperimentComparisonReport as a Markdown table."""
    lines = [
        f"### RAGBench Multi-Config Comparison (Baseline: `{report.baseline_run_id}`)",
        "",
    ]
    for w in report.warnings:
        lines.append(f"> ⚠️ **Warning:** {w}")
    if report.warnings:
        lines.append("")
    lines.extend([
        "| Config | Pass Rate | Recall@K | Precision@K | MRR | File Hit | Symbol Hit | Rerank (s) | Total (s) | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for e in report.entries:
        lines.append(
            f"| {e.label} | {e.pass_rate:.2%} | {e.mean_recall_at_k:.4f} | {e.mean_precision_at_k:.4f} | "
            f"{e.mean_mrr:.4f} | {e.mean_file_hit_rate:.4f} | {e.mean_symbol_hit_rate:.4f} | "
            f"{e.mean_reranking_sec:.3f} | {e.mean_total_retrieval_sec:.3f} | {e.tradeoff_verdict} |"
        )
    lines.extend(["", f"**Summary:** {report.summary_note}"])
    return "\n".join(lines)
