"""Command-line interface for RAGBench evaluation and regression comparison."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from backend.app.eval.dataset_loader import load_dataset, validate_dataset_against_repo
from backend.app.eval.experiments import run_reranker_experiments
from backend.app.eval.failure_analysis import analyze_failures, format_failure_analysis_markdown
from backend.app.eval.regression import (
    compare_multiple_runs,
    compare_runs,
    format_comparison_markdown,
    format_multi_experiment_markdown,
)
from backend.app.eval.runner import DEFAULT_RUNS_DIR, RagBenchRunner, export_report_csv

DEFAULT_DATASET = Path("backend/app/eval/datasets/self_repo_benchmark.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbench", description="RAGBench Automated Evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a benchmark dataset against a repository")
    p_val.add_argument("--repo", default=".", help="Path to target repository")
    p_val.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to benchmark JSON")

    p_run = sub.add_parser("run", help="Run a RAGBench evaluation")
    p_run.add_argument("--repo", default=".", help="Path to target repository")
    p_run.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to benchmark JSON")
    p_run.add_argument("--top-k", type=int, default=5, help="Base top-k retrieval count")
    p_run.add_argument("--offline", action="store_true", help="Skip Gemini generation (retrieval only)")
    p_run.add_argument("--no-hybrid", action="store_true", help="Disable BM25 hybrid retrieval")
    p_run.add_argument("--no-reranker", action="store_true", help="Disable cross-encoder reranking")
    p_run.add_argument("--no-weighting", action="store_true", help="Disable file-type weighting")
    p_run.add_argument("--rrf-k", type=int, default=None, help="Override RRF_K constant")
    p_run.add_argument("--reranker-cap", type=int, default=None, help="Override reranker candidate cap")
    p_run.add_argument("--llm-judge", action="store_true", help="Enable supplementary LLM-as-a-judge")
    p_run.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory for run reports")
    p_run.add_argument("--csv-out", default=None, help="Optional CSV export path")
    p_run.add_argument("--allow-incompatible", action="store_true", help="Override dataset-repository compatibility check")

    p_cmp = sub.add_parser("compare", help="Compare two saved benchmark runs")
    p_cmp.add_argument("--baseline", required=True, help="Baseline run_id")
    p_cmp.add_argument("--candidate", required=True, help="Candidate run_id")
    p_cmp.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory for run reports")

    p_list = sub.add_parser("list", help="List saved benchmark runs")
    p_list.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory for run reports")

    p_ana = sub.add_parser("analyze", help="Run automated failure analysis on a saved benchmark run")
    p_ana.add_argument("--run-id", required=True, help="Run ID to analyze")
    p_ana.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to benchmark JSON")
    p_ana.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory for run reports")

    p_exp = sub.add_parser("experiments", help="Run reproducible reranker experiments and compare trade-offs")
    p_exp.add_argument("--repo", default=".", help="Path to target repository")
    p_exp.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to benchmark JSON")
    p_exp.add_argument("--offline", action="store_true", help="Skip Gemini generation (retrieval only)")
    p_exp.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory for run reports")
    p_exp.add_argument("--allow-incompatible", action="store_true", help="Override dataset-repository compatibility check")

    args = parser.parse_args(argv)

    if args.command == "validate":
        ds = load_dataset(args.dataset)
        ok, errs = validate_dataset_against_repo(ds, args.repo)
        if ok:
            print(f"Dataset '{ds.dataset_id}' ({len(ds.records)} records) is VALID against {args.repo}.")
            return 0
        print("Dataset validation FAILED:")
        for err in errs:
            print(f"  - {err}")
        return 1

    if args.command == "run":
        ds = load_dataset(args.dataset)
        runner = RagBenchRunner(runs_dir=args.runs_dir)
        report = runner.run_benchmark(
            dataset=ds,
            repo_path=args.repo,
            top_k=args.top_k,
            enable_hybrid=not args.no_hybrid,
            enable_reranker=not args.no_reranker,
            enable_weighting=not args.no_weighting,
            rrf_k=args.rrf_k,
            reranker_max_candidates=args.reranker_cap,
            offline_mode=args.offline,
            use_llm_judge=args.llm_judge,
            allow_incompatible=args.allow_incompatible,
        )
        print(f"Run ID: {report.run_id}")
        print(f"Passed: {report.passed_questions}/{report.total_questions}")
        for k, v in report.aggregate_retrieval.items():
            print(f"  {k}: {v}")
        for k, v in report.aggregate_answer_quality.items():
            print(f"  {k}: {v}")
        if args.csv_out:
            Path(args.csv_out).write_text(export_report_csv(report), encoding="utf-8")
            print(f"Exported CSV to {args.csv_out}")
        return 0

    if args.command == "compare":
        runner = RagBenchRunner(runs_dir=args.runs_dir)
        base = runner.load_report(args.baseline)
        cand = runner.load_report(args.candidate)
        comp = compare_runs(base, cand)
        print(format_comparison_markdown(comp))
        return 0

    if args.command == "list":
        runner = RagBenchRunner(runs_dir=args.runs_dir)
        runs = runner.list_runs()
        if not runs:
            print("No saved RAGBench runs found.")
        else:
            for r in runs:
                print(r)
        return 0

    if args.command == "analyze":
        runner = RagBenchRunner(runs_dir=args.runs_dir)
        report = runner.load_report(args.run_id)
        ds = load_dataset(args.dataset) if Path(args.dataset).exists() else None
        analysis = analyze_failures(report, dataset=ds)
        print(format_failure_analysis_markdown(analysis))
        return 0

    if args.command == "experiments":
        ds = load_dataset(args.dataset)
        _, comp = run_reranker_experiments(
            dataset=ds,
            repo_path=args.repo,
            runs_dir=args.runs_dir,
            offline_mode=args.offline or True,
            allow_incompatible=args.allow_incompatible,
        )
        print(format_multi_experiment_markdown(comp))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
