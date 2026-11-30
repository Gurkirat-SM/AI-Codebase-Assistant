"""Regression comparison utilities for RAGBench runs."""
from __future__ import annotations

from typing import Dict, List

from backend.app.eval.schemas import BenchmarkRunReport, RegressionComparisonReport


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
    )


def format_comparison_markdown(comp: RegressionComparisonReport) -> str:
    """Format a RegressionComparisonReport as readable Markdown."""
    lines = [
        f"### RAGBench Regression Report: `{comp.baseline_run_id}` → `{comp.candidate_run_id}`",
        "",
        f"- **Improved metrics ({len(comp.improved_metrics)}):** {', '.join(comp.improved_metrics) or 'None'}",
        f"- **Degraded metrics ({len(comp.degraded_metrics)}):** {', '.join(comp.degraded_metrics) or 'None'}",
        f"- **Improved questions ({len(comp.improved_questions)}):** {', '.join(comp.improved_questions) or 'None'}",
        f"- **Regressed questions ({len(comp.regressed_questions)}):** {', '.join(comp.regressed_questions) or 'None'}",
        "",
        "| Metric | Delta |",
        "| --- | ---: |",
    ]
    for k, v in comp.metric_deltas.items():
        sign = "+" if v > 0 else ""
        lines.append(f"| {k} | {sign}{v:.4f} |")
    if comp.latency_deltas:
        lines.extend(["", "| Latency Stage (mean) | Delta (sec) |", "| --- | ---: |"])
        for k, v in comp.latency_deltas.items():
            sign = "+" if v > 0 else ""
            lines.append(f"| {k} | {sign}{v:.4f} |")
    return "\n".join(lines)
