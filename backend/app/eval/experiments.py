"""Reproducible reranker experiment runner for RAGBench."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.app.eval.regression import compare_multiple_runs
from backend.app.eval.runner import DEFAULT_RUNS_DIR, RagBenchRunner
from backend.app.eval.schemas import (
    BenchmarkDataset,
    BenchmarkRunReport,
    ExperimentConfig,
    MultiExperimentComparisonReport,
)
from backend.app.services.retriever import RagService


def default_reranker_experiments(top_k: int = 5) -> List[ExperimentConfig]:
    """Return the standard set of reproducible reranker experiments."""
    return [
        ExperimentConfig(
            name="baseline_reranker_cap25_bs16",
            enable_reranker=True,
            reranker_max_candidates=25,
            reranker_batch_size=16,
            top_k=top_k,
        ),
        ExperimentConfig(
            name="no_reranker",
            enable_reranker=False,
            reranker_max_candidates=25,
            reranker_batch_size=16,
            top_k=top_k,
        ),
        ExperimentConfig(
            name="reranker_cap15_bs16",
            enable_reranker=True,
            reranker_max_candidates=15,
            reranker_batch_size=16,
            top_k=top_k,
        ),
        ExperimentConfig(
            name="reranker_cap10_bs16",
            enable_reranker=True,
            reranker_max_candidates=10,
            reranker_batch_size=16,
            top_k=top_k,
        ),
        ExperimentConfig(
            name="reranker_cap25_bs32",
            enable_reranker=True,
            reranker_max_candidates=25,
            reranker_batch_size=32,
            top_k=top_k,
        ),
    ]


def run_reranker_experiments(
    dataset: BenchmarkDataset,
    repo_path: str | Path,
    experiments: Optional[List[ExperimentConfig]] = None,
    rag_service: Optional[RagService] = None,
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
    offline_mode: bool = True,
    save_reports: bool = True,
    allow_incompatible: bool = False,
) -> Tuple[List[BenchmarkRunReport], MultiExperimentComparisonReport]:
    """Execute a reproducible matrix of reranker experiments on a single shared index."""
    configs = experiments or default_reranker_experiments()
    target_repo = Path(repo_path).resolve()

    from backend.app.eval.dataset_loader import IncompatibleDatasetError, check_dataset_compatibility
    compat = check_dataset_compatibility(dataset, target_repo)
    if not compat.is_compatible and not allow_incompatible:
        raise IncompatibleDatasetError(
            compat.repo_mismatch_warning
            or f"Dataset '{dataset.dataset_id}' is incompatible with '{target_repo.name}'."
        )

    temp_dir_ctx = None
    rag = rag_service
    if rag is None:
        temp_dir_ctx = tempfile.TemporaryDirectory(prefix="ragbench_exp_")
        rag = RagService(storage_dir=temp_dir_ctx.name)
        rag.index_repository(repo_path=str(target_repo), persist=False)
    elif rag.vector_store is None or rag.vector_store.total_chunks == 0:
        rag.index_repository(repo_path=str(target_repo), persist=False)

    runner = RagBenchRunner(rag_service=rag, runs_dir=runs_dir)
    reports: List[BenchmarkRunReport] = []
    labels: Dict[str, str] = {}

    try:
        for cfg in configs:
            # Clear reranker cache between configs so each experiment is measured cleanly
            if hasattr(rag.reranker, "clear_cache"):
                rag.reranker.clear_cache()

            report = runner.run_benchmark(
                dataset=dataset,
                repo_path=target_repo,
                top_k=cfg.top_k,
                enable_hybrid=cfg.enable_hybrid,
                enable_reranker=cfg.enable_reranker,
                enable_weighting=cfg.enable_weighting,
                reranker_max_candidates=cfg.reranker_max_candidates,
                reranker_batch_size=cfg.reranker_batch_size,
                offline_mode=offline_mode,
                save_report=save_reports,
                allow_incompatible=allow_incompatible,
            )
            reports.append(report)
            labels[report.run_id] = cfg.name
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()

    comparison = compare_multiple_runs(
        baseline=reports[0],
        candidates=reports[1:],
        labels=labels,
    )
    return reports, comparison
