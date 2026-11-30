"""Comprehensive tests for the RAGBench automated evaluation framework."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from backend.app.eval.cli import main as cli_main
from backend.app.eval.dataset_loader import load_dataset, validate_dataset_against_repo
from backend.app.eval.metrics import (
    compute_file_hit_rate,
    compute_mrr,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_source_code_rate,
    compute_symbol_hit_rate,
    evaluate_answer_quality_deterministic,
    evaluate_answer_quality_with_llm_judge,
    validate_citations,
)
from backend.app.eval.regression import compare_runs, format_comparison_markdown
from backend.app.eval.runner import RagBenchRunner, export_report_csv, summarize_latencies
from backend.app.eval.schemas import BenchmarkDataset, BenchmarkRecord
from backend.app.models.schemas import CodeChunk, QueryResult


def _chunk(path: str, start: int, end: int, content: str, lang: str = "Python") -> CodeChunk:
    return CodeChunk(
        chunk_id=f"{path}:{start}-{end}",
        file_path=path,
        start_line=start,
        end_line=end,
        content=content,
        language=lang,
        line_count=end - start + 1,
        chunk_index=0,
    )


# ---------------------------------------------------------------------------
# 1. Retrieval Metrics
# ---------------------------------------------------------------------------

def test_recall_precision_mrr_and_hit_rates():
    retrieved = ["README.md", "backend/app/services/scanner.py", "backend/app/services/chunker.py"]
    expected = ["backend/app/services/scanner.py", "backend/app/services/retriever.py"]

    assert compute_recall_at_k(retrieved, expected, k=3) == 0.5
    assert compute_precision_at_k(retrieved, expected, k=3) == round(1 / 3, 4)
    assert compute_mrr(retrieved, expected) == 0.5  # first relevant file is at rank 2
    assert compute_file_hit_rate(retrieved, expected) == 1.0
    assert compute_file_hit_rate(["other.py"], expected) == 0.0
    assert compute_mrr(["other.py"], expected) == 0.0
    assert compute_source_code_rate(retrieved) == round(2 / 3, 4)


def test_symbol_hit_rate():
    chunks = [
        _chunk("a.py", 1, 10, "class RepoScanner:\n    def scan(self): pass"),
    ]
    rate, found = compute_symbol_hit_rate(chunks, ["RepoScanner", "scan", "MissingClass"])
    assert rate == round(2 / 3, 4)
    assert found == ["RepoScanner", "scan"]


# ---------------------------------------------------------------------------
# 2. Citation Validation & Answer Quality
# ---------------------------------------------------------------------------

def test_citation_validation_valid_invalid_paths_lines_and_context():
    chunks = [
        _chunk("backend/app/services/scanner.py", 10, 30, "class RepoScanner:\n    def scan(self): pass"),
    ]
    indexed_lines = {"backend/app/services/scanner.py": 100}

    answer = (
        "Confirmed in `backend/app/services/scanner.py:12-20`, "
        "ghost file `backend/app/services/ghost.py:1-5`, "
        "bad lines `backend/app/services/scanner.py:90-150`, "
        "and unretrieved lines `backend/app/services/scanner.py:50-60`."
    )
    res = validate_citations(answer, chunks, indexed_lines)
    assert res.total_citations == 4
    assert res.valid_path_count == 3
    assert res.valid_line_range_count == 2
    assert res.supported_by_context_count == 1
    assert res.path_validity_rate == 0.75
    assert res.line_range_validity_rate == 0.5
    assert res.context_validity_rate == 0.25
    assert "backend/app/services/ghost.py:1-5" in res.invalid_citations
    assert "backend/app/services/scanner.py:90-150" in res.invalid_citations
    assert "backend/app/services/scanner.py:50-60" in res.invalid_citations


def test_answer_quality_faithfulness_and_missing_evidence():
    chunks = [
        _chunk("backend/app/main.py", 1, 20, "def create_app():\n    return FastAPI()"),
    ]
    indexed_lines = {"backend/app/main.py": 40}

    # Ungrounded claim citing a nonexistent symbol `JwtAuthMiddleware`
    rec = BenchmarkRecord(
        question_id="T1",
        question="How is auth handled?",
        category="doc_vs_code",
        expected_files=["backend/app/main.py"],
        expected_symbols=["create_app"],
        expected_evidence=["insufficient"],
        expect_absent=True,
    )
    unfaithful = "Authentication uses `JwtAuthMiddleware` in `backend/app/main.py:1-10`."
    aq_bad = evaluate_answer_quality_deterministic(unfaithful, rec, chunks, indexed_lines)
    assert len(aq_bad.unsupported_claims) >= 1
    assert aq_bad.claim_support_rate < 1.0
    assert aq_bad.completeness_score == 0.0  # did not acknowledge absence

    faithful_absent = (
        "The provided codebase context is insufficient: no authentication middleware "
        "is present in `backend/app/main.py:1-20`."
    )
    aq_good = evaluate_answer_quality_deterministic(faithful_absent, rec, chunks, indexed_lines)
    assert aq_good.completeness_score == 1.0
    assert aq_good.faithfulness_score >= 0.9


def test_llm_judge_graceful_fallback_when_unavailable():
    chunks = [_chunk("a.py", 1, 5, "def foo(): pass")]
    rec = BenchmarkRecord(
        question_id="T2",
        question="What does foo do?",
        category="implementation",
        expected_files=["a.py"],
        expected_symbols=["foo"],
    )
    det = evaluate_answer_quality_deterministic("`foo` is in `a.py:1-5`.", rec, chunks, {"a.py": 10})
    mock_gemini = MagicMock()
    mock_gemini.client = None
    out = evaluate_answer_quality_with_llm_judge(mock_gemini, rec.question, "answer", rec, chunks, det)
    assert out.judge_method == "deterministic"
    assert out.faithfulness_score == det.faithfulness_score


# ---------------------------------------------------------------------------
# 3. Stage Timings, Offline Evaluation & Regression Comparison
# ---------------------------------------------------------------------------

def test_latency_summary_mean_median_p95():
    rows = [
        {"vector_retrieval_sec": 0.1, "total_query_sec": 0.5},
        {"vector_retrieval_sec": 0.2, "total_query_sec": 0.6},
        {"vector_retrieval_sec": 0.3, "total_query_sec": 0.7},
        {"vector_retrieval_sec": 0.4, "total_query_sec": 1.0},
    ]
    summary = summarize_latencies(rows)
    assert summary["vector_retrieval_sec"].mean_sec == 0.25
    assert summary["vector_retrieval_sec"].median_sec == 0.25
    assert summary["total_query_sec"].p95_sec >= 0.7
    assert summary["total_query_sec"].count == 4


def test_offline_runner_stage_collection_and_no_api_key_stored(tmp_path):
    from backend.app.services.bm25 import BM25Index
    from backend.app.services.retriever import RagService

    c1 = _chunk("backend/app/services/scanner.py", 1, 15, "class RepoScanner:\n    def scan(self): pass")
    c2 = _chunk("README.md", 1, 10, "# Scanner\nDocs only", lang="Markdown")

    mock_embedder = MagicMock()
    mock_embedder.dimension = 384
    mock_embedder.model_name = "mock-mini"
    mock_embedder.embed_query.return_value = [0.0] * 384

    bm25 = BM25Index()
    bm25.add_chunks([c1, c2])

    service = RagService(embedder=mock_embedder, bm25_index=bm25, storage_dir=tmp_path / "idx")
    service.vector_store = MagicMock()
    service.vector_store.total_chunks = 2
    service.vector_store.search.return_value = [
        QueryResult(chunk=c2, score=0.75),
        QueryResult(chunk=c1, score=0.70),
    ]

    ds = BenchmarkDataset(
        dataset_id="unit-ds",
        version="1.0.0",
        records=[
            BenchmarkRecord(
                question_id="U1",
                question="Where is RepoScanner implemented?",
                category="implementation",
                expected_files=["backend/app/services/scanner.py"],
                expected_symbols=["RepoScanner"],
            )
        ],
    )

    # Even when offline_mode=False, missing API key must gracefully fall back to offline
    mock_gemini = MagicMock()
    mock_gemini.client = None

    runner = RagBenchRunner(rag_service=service, gemini_service=mock_gemini, runs_dir=tmp_path / "runs")
    report = runner.run_benchmark(
        dataset=ds,
        repo_path=".",
        top_k=2,
        enable_reranker=False,
        offline_mode=False,
        indexed_file_line_counts={"backend/app/services/scanner.py": 50, "README.md": 20},
    )

    assert report.config.offline_mode is True
    assert report.total_questions == 1
    assert report.passed_questions == 1
    assert "vector" in report.results[0].stage_metrics
    assert "bm25" in report.results[0].stage_metrics
    assert "hybrid_rrf" in report.results[0].stage_metrics
    assert "post_weighting" in report.results[0].stage_metrics
    assert "embedding_sec" in report.results[0].latencies
    assert "weighting_sec" in report.results[0].latencies
    assert "total_query_sec" in report.results[0].latencies

    # Ensure no API key appears in persisted report JSON
    saved_json = (tmp_path / "runs" / f"{report.run_id}.json").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY" not in saved_json
    csv_out = export_report_csv(report)
    assert "U1" in csv_out


def test_regression_comparison(tmp_path):
    from backend.app.services.bm25 import BM25Index
    from backend.app.services.retriever import RagService

    c1 = _chunk("backend/app/services/scanner.py", 1, 15, "class RepoScanner:\n    def scan(self): pass")
    mock_embedder = MagicMock()
    mock_embedder.dimension = 384
    mock_embedder.model_name = "mock-mini"
    mock_embedder.embed_query.return_value = [0.0] * 384

    bm25 = BM25Index()
    bm25.add_chunks([c1])

    service = RagService(embedder=mock_embedder, bm25_index=bm25, storage_dir=tmp_path / "idx")
    service.vector_store = MagicMock()
    service.vector_store.total_chunks = 1
    service.vector_store.search.return_value = []  # force vector miss

    ds = BenchmarkDataset(
        dataset_id="reg-ds",
        records=[
            BenchmarkRecord(
                question_id="R1",
                question="Where is RepoScanner?",
                category="file_symbol_lookup",
                expected_files=["backend/app/services/scanner.py"],
                expected_symbols=["RepoScanner"],
            )
        ],
    )
    runner = RagBenchRunner(rag_service=service, runs_dir=tmp_path / "runs")
    base = runner.run_benchmark(
        dataset=ds, repo_path=".", enable_hybrid=False, enable_reranker=False, offline_mode=True,
        indexed_file_line_counts={"backend/app/services/scanner.py": 50},
    )
    cand = runner.run_benchmark(
        dataset=ds, repo_path=".", enable_hybrid=True, enable_reranker=False, offline_mode=True,
        indexed_file_line_counts={"backend/app/services/scanner.py": 50},
    )

    comp = compare_runs(base, cand)
    assert "mean_recall_at_k" in comp.improved_metrics
    assert "R1" in comp.improved_questions
    md = format_comparison_markdown(comp)
    assert "RAGBench Regression Report" in md


# ---------------------------------------------------------------------------
# 4. Golden Dataset Validation & CLI
# ---------------------------------------------------------------------------

def test_golden_dataset_valid_against_repo():
    ds = load_dataset(Path("backend/app/eval/datasets/self_repo_benchmark.json"))
    assert len(ds.records) == 30
    ok, errs = validate_dataset_against_repo(ds, Path("."))
    assert ok, f"Dataset validation errors: {errs}"


def test_dataset_validation_catches_invalid_file_and_symbol():
    bad_ds = BenchmarkDataset(
        dataset_id="bad",
        records=[
            BenchmarkRecord(
                question_id="B1",
                question="Missing file",
                category="file_symbol_lookup",
                expected_files=["nonexistent/file.py"],
                expected_symbols=["GhostSymbol"],
            )
        ],
    )
    ok, errs = validate_dataset_against_repo(bad_ds, Path("."))
    assert not ok
    assert any("nonexistent/file.py" in e for e in errs)


def test_cli_validate_command():
    exit_code = cli_main(["validate", "--repo", ".", "--dataset", "backend/app/eval/datasets/self_repo_benchmark.json"])
    assert exit_code == 0


# ---------------------------------------------------------------------------
# 5. Phase 2: Failure Analysis, Reranker Optimization & Multi-Config Comparison
# ---------------------------------------------------------------------------

def test_failure_analysis_identifies_stage_and_missing_evidence():
    from backend.app.eval.failure_analysis import analyze_failures, format_failure_analysis_markdown
    from backend.app.eval.schemas import (
        BenchmarkConfigSnapshot,
        BenchmarkRunReport,
        QuestionEvalResult,
        StageRetrievalMetrics,
    )

    def _stage(name: str, fhit: float, shit: float = 0.0) -> StageRetrievalMetrics:
        return StageRetrievalMetrics(
            stage_name=name,
            k=5,
            recall_at_k=fhit,
            precision_at_k=fhit,
            mrr=fhit,
            file_hit_rate=fhit,
            symbol_hit_rate=shit,
            source_code_rate=1.0,
            relevant_file_diversity=int(fhit),
            retrieved_files=["other.py"] if fhit == 0 else ["backend/app/core/config.py"],
            retrieved_symbols=[],
        )

    qr = QuestionEvalResult(
        question_id="Q13",
        question="How is configuration managed?",
        category="architecture",
        difficulty="easy",
        passed=False,
        failure_reason="Expected file(s) ['backend/app/core/config.py'] not retrieved",
        final_metrics=_stage("final", 0.0, 0.0),
        stage_metrics={
            "vector": _stage("vector", 1.0),
            "bm25": _stage("bm25", 0.0),
            "hybrid_rrf": _stage("hybrid_rrf", 1.0),
            "post_weighting": _stage("post_weighting", 1.0),
            "post_reranking": _stage("post_reranking", 0.0),
        },
    )
    report = BenchmarkRunReport(
        run_id="run_test_fa",
        timestamp="2026-11-30T00:00:00Z",
        dataset_id="ds",
        dataset_version="1.0.0",
        repo_path=".",
        config=BenchmarkConfigSnapshot(
            embedding_model="e", reranker_model="r", gemini_model="g",
            enable_hybrid=True, enable_reranker=True, enable_weighting=True,
            rrf_k=60, bm25_weight=0.5, vector_weight=0.5,
            reranker_top_n_candidates=20, reranker_max_candidates=25,
            top_k=5, offline_mode=True,
        ),
        total_questions=1,
        passed_questions=0,
        failed_questions=1,
        results=[qr],
    )
    ds = BenchmarkDataset(
        dataset_id="ds",
        records=[
            BenchmarkRecord(
                question_id="Q13",
                question="How is configuration managed?",
                category="architecture",
                expected_files=["backend/app/core/config.py"],
                expected_symbols=["Settings", "get_settings"],
            )
        ],
    )
    fa = analyze_failures(report, dataset=ds)
    assert fa.total_failed == 1
    assert fa.items[0].lost_at_stage == "post_reranking"
    assert fa.items[0].probable_cause == "reranking"
    assert fa.items[0].missing_files == ["backend/app/core/config.py"]
    assert fa.items[0].missing_symbols == ["Settings", "get_settings"]
    assert "post_reranking" in format_failure_analysis_markdown(fa)

    # Graceful handling when dataset is omitted (incomplete benchmark metadata)
    fa_no_ds = analyze_failures(report, dataset=None)
    assert fa_no_ds.total_failed == 1
    assert fa_no_ds.items[0].lost_at_stage == "post_reranking"


def test_reranker_batch_inference_dedup_and_caching():
    from backend.app.services.reranker import CodeReranker

    reranker = CodeReranker(enabled=True, batch_size=2, device="cpu", enable_cache=True)
    mock_model = MagicMock()
    mock_model.predict.return_value = [1.5, -0.5]
    reranker._model = mock_model

    c1 = _chunk("a.py", 1, 10, "def alpha(): pass")
    c2 = _chunk("b.py", 1, 10, "def beta(): pass")
    # Include duplicate c1 to verify deduplication before scoring
    cands = [
        QueryResult(chunk=c1, score=0.5),
        QueryResult(chunk=c2, score=0.4),
        QueryResult(chunk=c1, score=0.5),
    ]

    res1 = reranker.rerank("alpha", cands, top_k=2, batch_size=2)
    assert len(res1) == 2
    assert res1[0].chunk.file_path == "a.py"
    mock_model.predict.assert_called_once()
    assert mock_model.predict.call_args.kwargs.get("batch_size") == 2
    assert len(mock_model.predict.call_args.args[0]) == 2  # deduped from 3 to 2
    assert reranker.cache_stats["misses"] == 2

    # Second call with same query/config/content must hit cache and skip model.predict
    res2 = reranker.rerank("alpha", cands, top_k=2, batch_size=2)
    assert len(res2) == 2
    assert mock_model.predict.call_count == 1
    assert reranker.cache_stats["hits"] == 2

    # Changing batch_size invalidates cache key for reproducibility
    reranker.rerank("alpha", cands, top_k=2, batch_size=4)
    assert mock_model.predict.call_count == 2

    # Changing chunk content invalidates cache key via content hash
    c1_modified = _chunk("a.py", 1, 10, "def alpha_v2(): pass")
    reranker.rerank("alpha", [QueryResult(chunk=c1_modified, score=0.5), QueryResult(chunk=c2, score=0.4)], top_k=2, batch_size=2)
    assert mock_model.predict.call_count == 3

    reranker.clear_cache()
    assert reranker.cache_stats["size"] == 0


def test_multi_config_comparison_never_prefers_speed_over_quality():
    from backend.app.eval.regression import compare_multiple_runs, format_multi_experiment_markdown
    from backend.app.eval.schemas import (
        BenchmarkConfigSnapshot,
        BenchmarkRunReport,
        LatencySummary,
        QuestionEvalResult,
        StageRetrievalMetrics,
    )

    def _make_report(run_id: str, passed: bool, recall: float, mrr: float, total_sec: float) -> BenchmarkRunReport:
        m = StageRetrievalMetrics(
            stage_name="final", k=5, recall_at_k=recall, precision_at_k=recall,
            mrr=mrr, file_hit_rate=1.0 if passed else 0.0, symbol_hit_rate=1.0 if passed else 0.0,
            source_code_rate=1.0, relevant_file_diversity=1 if passed else 0,
        )
        return BenchmarkRunReport(
            run_id=run_id,
            timestamp="2026-11-30T00:00:00Z",
            dataset_id="ds",
            dataset_version="1.0.0",
            repo_path=".",
            config=BenchmarkConfigSnapshot(
                embedding_model="e", reranker_model="r", gemini_model="g",
                enable_hybrid=True, enable_reranker=True, enable_weighting=True,
                rrf_k=60, bm25_weight=0.5, vector_weight=0.5,
                reranker_top_n_candidates=20, reranker_max_candidates=25,
                top_k=5, offline_mode=True,
            ),
            total_questions=1,
            passed_questions=1 if passed else 0,
            failed_questions=0 if passed else 1,
            aggregate_retrieval={
                "pass_rate": 1.0 if passed else 0.0,
                "mean_recall_at_k": recall,
                "mean_precision_at_k": recall,
                "mean_mrr": mrr,
                "mean_file_hit_rate": 1.0 if passed else 0.0,
                "mean_symbol_hit_rate": 1.0 if passed else 0.0,
            },
            latency_stats={
                "reranking_sec": LatencySummary(mean_sec=total_sec, median_sec=total_sec, p95_sec=total_sec, count=1),
                "total_retrieval_sec": LatencySummary(mean_sec=total_sec, median_sec=total_sec, p95_sec=total_sec, count=1),
            },
            results=[
                QuestionEvalResult(
                    question_id="Q1", question="q", category="implementation", difficulty="easy",
                    passed=passed, final_metrics=m,
                )
            ],
        )

    baseline = _make_report("base", passed=True, recall=1.0, mrr=1.0, total_sec=3.0)
    fast_but_worse = _make_report("fast_bad", passed=False, recall=0.0, mrr=0.0, total_sec=0.1)
    fast_same_quality = _make_report("fast_good", passed=True, recall=1.0, mrr=1.0, total_sec=1.5)

    comp = compare_multiple_runs(
        baseline=baseline,
        candidates=[fast_but_worse, fast_same_quality],
        labels={"base": "baseline", "fast_bad": "no_reranker", "fast_good": "cap15"},
    )
    verdicts = {e.label: e.tradeoff_verdict for e in comp.entries}
    assert verdicts["no_reranker"] == "quality_regressed_despite_faster"
    assert verdicts["cap15"] == "quality_preserved_faster"
    assert comp.recommended_config == "cap15"
    assert "cap15" in format_multi_experiment_markdown(comp)


# ---------------------------------------------------------------------------
# 6. Repository-Aware Dataset Compatibility & Cross-Repo Comparisons
# ---------------------------------------------------------------------------

def test_self_repo_dataset_compatibility():
    from backend.app.eval.dataset_loader import check_dataset_compatibility

    ds = load_dataset(Path("backend/app/eval/datasets/self_repo_benchmark.json"))
    compat = check_dataset_compatibility(ds, Path("."))
    assert compat.is_compatible is True
    assert compat.compatibility_percentage == 100.0
    assert compat.missing_files == []
    assert compat.missing_symbols == []
    assert compat.repo_mismatch_warning is None


def test_external_repo_dataset_compatibility_and_save(tmp_path):
    from backend.app.eval.dataset_loader import (
        check_dataset_compatibility,
        discover_datasets,
        save_dataset,
    )

    ext_repo = tmp_path / "HandGestureRecognition-main"
    ext_repo.mkdir()
    (ext_repo / "gesture_predictor.py").write_text(
        "class GesturePredictor:\n    def predict(self, landmarks):\n        return 'thumbs_up'\n",
        encoding="utf-8",
    )
    (ext_repo / "app.py").write_text(
        "from gesture_predictor import GesturePredictor\ndef main(): pass\n",
        encoding="utf-8",
    )

    ext_ds = BenchmarkDataset(
        dataset_id="hand-gesture-v1",
        repo_name="HandGestureRecognition-main",
        records=[
            BenchmarkRecord(
                question_id="HG1",
                question="Where is GesturePredictor defined?",
                category="file_symbol_lookup",
                expected_files=["gesture_predictor.py"],
                expected_symbols=["GesturePredictor", "predict"],
            ),
            BenchmarkRecord(
                question_id="HG2",
                question="What is the entry point?",
                category="architecture",
                expected_files=["app.py"],
                expected_symbols=["main"],
            ),
        ],
    )
    compat = check_dataset_compatibility(ext_ds, ext_repo)
    assert compat.is_compatible is True
    assert compat.compatibility_percentage == 100.0
    assert compat.target_repo_name == "HandGestureRecognition-main"
    assert compat.missing_files == []
    assert compat.missing_symbols == []

    saved = save_dataset(ext_ds, tmp_path / "datasets" / "hand_gesture.json")
    assert saved in discover_datasets(tmp_path / "datasets")


def test_incompatible_dataset_rejected_by_runner(tmp_path):
    import pytest
    from backend.app.eval.dataset_loader import IncompatibleDatasetError, check_dataset_compatibility

    ext_repo = tmp_path / "HandGestureRecognition-main"
    ext_repo.mkdir()
    (ext_repo / "main.py").write_text("def run(): pass\n", encoding="utf-8")

    self_ds = load_dataset(Path("backend/app/eval/datasets/self_repo_benchmark.json"))
    compat = check_dataset_compatibility(self_ds, ext_repo)
    assert compat.is_compatible is False
    assert compat.compatibility_percentage < 50.0
    assert len(compat.missing_files) > 0
    assert len(compat.missing_symbols) > 0
    assert compat.repo_mismatch_warning is not None
    assert "HandGestureRecognition-main" in compat.repo_mismatch_warning

    mock_rag = MagicMock()
    mock_rag.vector_store.total_chunks = 1
    runner = RagBenchRunner(rag_service=mock_rag, runs_dir=tmp_path / "runs")
    with pytest.raises(IncompatibleDatasetError):
        runner.run_benchmark(dataset=self_ds, repo_path=ext_repo, offline_mode=True)


def test_historical_comparison_warns_on_different_repos_and_datasets():
    from backend.app.eval.schemas import (
        BenchmarkConfigSnapshot,
        BenchmarkRunReport,
        StageRetrievalMetrics,
    )

    def _rep(run_id: str, ds_id: str, repo_name: str) -> BenchmarkRunReport:
        m = StageRetrievalMetrics(
            stage_name="final", k=5, recall_at_k=1.0, precision_at_k=1.0,
            mrr=1.0, file_hit_rate=1.0, symbol_hit_rate=1.0,
            source_code_rate=1.0, relevant_file_diversity=1,
        )
        return BenchmarkRunReport(
            run_id=run_id,
            timestamp="2026-11-30T00:00:00Z",
            dataset_id=ds_id,
            dataset_version="1.0.0",
            repo_path=f"/repos/{repo_name}",
            repo_name=repo_name,
            config=BenchmarkConfigSnapshot(
                embedding_model="e", reranker_model="r", gemini_model="g",
                enable_hybrid=True, enable_reranker=True, enable_weighting=True,
                rrf_k=60, bm25_weight=0.5, vector_weight=0.5,
                reranker_top_n_candidates=20, reranker_max_candidates=25,
                top_k=5, offline_mode=True,
            ),
            total_questions=1,
            passed_questions=1,
            failed_questions=0,
            aggregate_retrieval={"pass_rate": 1.0, "mean_recall_at_k": 1.0, "mean_mrr": 1.0},
            results=[],
        )

    r1 = _rep("run_1", "self-repo-golden-v1", "codebase_assistant")
    r2 = _rep("run_2", "hand-gesture-v1", "HandGestureRecognition-main")

    comp = compare_runs(r1, r2)
    assert len(comp.warnings) == 2
    assert any("Dataset mismatch" in w for w in comp.warnings)
    assert any("Repository mismatch" in w for w in comp.warnings)
    md = format_comparison_markdown(comp)
    assert "Warning:" in md


