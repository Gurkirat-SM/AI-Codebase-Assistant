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
