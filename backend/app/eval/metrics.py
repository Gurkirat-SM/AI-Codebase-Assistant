"""Deterministic retrieval, citation, and answer-quality metrics for RAGBench."""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from backend.app.eval.schemas import (
    AnswerQualityResult,
    BenchmarkRecord,
    CitationItem,
    CitationValidationResult,
    StageRetrievalMetrics,
)
from backend.app.models.schemas import CodeChunk, QueryResult
from backend.app.services.weighting import classify_file_type

logger = logging.getLogger(__name__)

# Matches citations such as:
#   `backend/app/services/scanner.py:45-62`
#   backend/app/services/scanner.py:45
#   (backend/app/services/scanner.py:10-20)
_CITATION_PATTERN = re.compile(
    r"(?:`|\[|\(|^|\s)"
    r"([A-Za-z0-9_.\-/\\]+\.(?:py|js|ts|tsx|jsx|md|txt|rst|yaml|yml|toml|json|ini|cfg|html|css|sh))"
    r":(\d+)(?:\s*[-–]\s*(\d+))?"
    r"(?:`|\]|\)|$|\s|,|\.|;)"
)

# Standalone file paths without line numbers mentioned in prose
_FILE_REF_PATTERN = re.compile(
    r"\b([A-Za-z0-9_.\-/\\]+\.(?:py|js|ts|tsx|jsx|md|txt|rst|yaml|yml|toml|json|ini|cfg))\b"
)

_ABSENT_INDICATORS = (
    "insufficient",
    "not found",
    "not implemented",
    "no ",
    "absent",
    "missing",
    "does not exist",
    "not present",
    "unavailable",
    "cannot verify",
    "not verified",
)


def normalize_path(path: str) -> str:
    """Normalize path separators to forward slashes and strip leading ./."""
    norm = path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Phase 3: Retrieval Metrics
# ---------------------------------------------------------------------------

def compute_recall_at_k(
    retrieved_files: Sequence[str],
    expected_files: Sequence[str],
    k: Optional[int] = None,
) -> float:
    """Recall@K = |unique(retrieved[:k]) ∩ expected| / |expected|."""
    expected = {normalize_path(f) for f in expected_files if f}
    if not expected:
        return 1.0
    unique_retrieved = _dedupe_preserve_order(normalize_path(f) for f in retrieved_files)
    if k is not None and k > 0:
        unique_retrieved = unique_retrieved[:k]
    hits = expected.intersection(unique_retrieved)
    return round(len(hits) / len(expected), 4)


def compute_precision_at_k(
    retrieved_files: Sequence[str],
    expected_files: Sequence[str],
    k: Optional[int] = None,
) -> float:
    """Precision@K = |unique(retrieved[:k]) ∩ expected| / |unique(retrieved[:k])|."""
    expected = {normalize_path(f) for f in expected_files if f}
    unique_retrieved = _dedupe_preserve_order(normalize_path(f) for f in retrieved_files)
    if k is not None and k > 0:
        unique_retrieved = unique_retrieved[:k]
    if not unique_retrieved:
        return 0.0 if expected else 1.0
    if not expected:
        return 0.0
    hits = expected.intersection(unique_retrieved)
    return round(len(hits) / len(unique_retrieved), 4)


def compute_mrr(
    retrieved_files: Sequence[str],
    expected_files: Sequence[str],
) -> float:
    """MRR = 1 / rank_of_first_relevant_file (0.0 if none retrieved)."""
    expected = {normalize_path(f) for f in expected_files if f}
    if not expected:
        return 1.0
    unique_retrieved = _dedupe_preserve_order(normalize_path(f) for f in retrieved_files)
    for rank, fpath in enumerate(unique_retrieved, start=1):
        if fpath in expected:
            return round(1.0 / rank, 4)
    return 0.0


def compute_file_hit_rate(
    retrieved_files: Sequence[str],
    expected_files: Sequence[str],
) -> float:
    """Binary hit (1.0 if at least one expected file was retrieved, else 0.0)."""
    expected = {normalize_path(f) for f in expected_files if f}
    if not expected:
        return 1.0
    retrieved_set = {normalize_path(f) for f in retrieved_files}
    return 1.0 if expected.intersection(retrieved_set) else 0.0


def compute_symbol_hit_rate(
    retrieved_chunks: Sequence[CodeChunk],
    expected_symbols: Sequence[str],
) -> Tuple[float, List[str]]:
    """Fraction of expected symbols present in the retrieved chunk contents."""
    symbols = [s for s in expected_symbols if s]
    if not symbols:
        return 1.0, []
    combined = "\n".join(c.content for c in retrieved_chunks)
    found: List[str] = []
    for sym in symbols:
        if re.search(rf"\b{re.escape(sym)}\b", combined):
            found.append(sym)
    return round(len(found) / len(symbols), 4), found


def compute_source_code_rate(retrieved_files: Sequence[str]) -> float:
    """Fraction of retrieved chunks belonging to source-code files."""
    if not retrieved_files:
        return 0.0
    code_count = sum(1 for f in retrieved_files if classify_file_type(f) == "code")
    return round(code_count / len(retrieved_files), 4)


def compute_relevant_file_diversity(
    retrieved_files: Sequence[str],
    expected_files: Sequence[str],
) -> int:
    """Number of distinct expected files present in the retrieved results."""
    expected = {normalize_path(f) for f in expected_files if f}
    retrieved_set = {normalize_path(f) for f in retrieved_files}
    return len(expected.intersection(retrieved_set))


def evaluate_retrieval_stage(
    stage_name: str,
    results: Sequence[QueryResult],
    record: BenchmarkRecord,
    k: Optional[int] = None,
) -> StageRetrievalMetrics:
    """Compute all retrieval metrics for a single pipeline stage."""
    chunks = [r.chunk for r in results]
    raw_files = [normalize_path(c.file_path) for c in chunks]
    unique_files = _dedupe_preserve_order(raw_files)
    eval_k = k if k is not None else max(len(unique_files), 1)

    symbol_rate, found_symbols = compute_symbol_hit_rate(chunks, record.expected_symbols)
    return StageRetrievalMetrics(
        stage_name=stage_name,
        k=eval_k,
        recall_at_k=compute_recall_at_k(raw_files, record.expected_files, k=eval_k),
        precision_at_k=compute_precision_at_k(raw_files, record.expected_files, k=eval_k),
        mrr=compute_mrr(raw_files, record.expected_files),
        file_hit_rate=compute_file_hit_rate(raw_files, record.expected_files),
        symbol_hit_rate=symbol_rate,
        source_code_rate=compute_source_code_rate(raw_files),
        relevant_file_diversity=compute_relevant_file_diversity(raw_files, record.expected_files),
        retrieved_files=unique_files,
        retrieved_symbols=found_symbols,
    )


# ---------------------------------------------------------------------------
# Phase 4: Citation & Answer Quality Evaluation
# ---------------------------------------------------------------------------

def extract_citations(answer_text: str) -> List[CitationItem]:
    """Parse file:line or file:start-end citations from generated answer text."""
    if not answer_text:
        return []
    seen = set()
    items: List[CitationItem] = []
    for match in _CITATION_PATTERN.finditer(answer_text):
        fpath = normalize_path(match.group(1))
        start = int(match.group(2))
        end = int(match.group(3)) if match.group(3) else start
        raw = f"{fpath}:{start}-{end}" if match.group(3) else f"{fpath}:{start}"
        if raw in seen:
            continue
        seen.add(raw)
        items.append(
            CitationItem(
                raw_citation=raw,
                file_path=fpath,
                start_line=start,
                end_line=end,
            )
        )
    return items


def validate_citations(
    answer_text: str,
    retrieved_chunks: Sequence[CodeChunk],
    indexed_file_line_counts: Dict[str, int],
) -> CitationValidationResult:
    """Deterministically verify cited file paths, line ranges, and overlap with retrieved context."""
    citations = extract_citations(answer_text)
    if not citations:
        return CitationValidationResult()

    norm_line_counts = {normalize_path(k): v for k, v in indexed_file_line_counts.items()}
    chunks_by_file: Dict[str, List[CodeChunk]] = {}
    for chunk in retrieved_chunks:
        chunks_by_file.setdefault(normalize_path(chunk.file_path), []).append(chunk)

    valid_path_count = 0
    valid_line_range_count = 0
    supported_count = 0
    invalid_citations: List[str] = []

    for item in citations:
        fpath = item.file_path
        start = item.start_line or 0
        end = item.end_line or 0

        # 1. Path validity against indexed repository
        if fpath in norm_line_counts:
            item.path_valid = True
            valid_path_count += 1
        else:
            item.path_valid = False
            item.reason = f"File '{fpath}' not found in indexed repository."
            invalid_citations.append(item.raw_citation)
            continue

        # 2. Line-range validity against actual file line count
        total_lines = norm_line_counts[fpath]
        if 1 <= start <= end <= total_lines:
            item.line_range_valid = True
            valid_line_range_count += 1
        else:
            item.line_range_valid = False
            item.reason = (
                f"Line range {start}-{end} out of bounds for '{fpath}' (1-{total_lines})."
            )
            invalid_citations.append(item.raw_citation)
            continue

        # 3. Retrieved-context overlap check
        file_chunks = chunks_by_file.get(fpath, [])
        overlaps = any(
            not (end < c.start_line or start > c.end_line)
            for c in file_chunks
        )
        if overlaps:
            item.supported_by_retrieved_context = True
            supported_count += 1
        else:
            item.supported_by_retrieved_context = False
            item.reason = f"Cited lines {start}-{end} of '{fpath}' were not in retrieved chunks."
            invalid_citations.append(item.raw_citation)

    total = len(citations)
    return CitationValidationResult(
        total_citations=total,
        valid_path_count=valid_path_count,
        valid_line_range_count=valid_line_range_count,
        supported_by_context_count=supported_count,
        path_validity_rate=round(valid_path_count / total, 4),
        line_range_validity_rate=round(valid_line_range_count / total, 4),
        context_validity_rate=round(supported_count / total, 4),
        invalid_citations=invalid_citations,
        citations=citations,
    )


def evaluate_answer_quality_deterministic(
    answer_text: str,
    record: BenchmarkRecord,
    retrieved_chunks: Sequence[CodeChunk],
    indexed_file_line_counts: Dict[str, int],
) -> AnswerQualityResult:
    """Evaluate citation accuracy, claim support, faithfulness, and completeness deterministically."""
    citation_val = validate_citations(answer_text, retrieved_chunks, indexed_file_line_counts)
    answer_lower = (answer_text or "").lower()
    retrieved_text = "\n".join(c.content for c in retrieved_chunks)
    retrieved_text_lower = retrieved_text.lower()
    retrieved_files = {normalize_path(c.file_path) for c in retrieved_chunks}

    # Completeness score
    if record.expect_absent:
        has_absence_ack = any(ind in answer_lower for ind in _ABSENT_INDICATORS)
        completeness = 1.0 if has_absence_ack else 0.0
    else:
        targets = list(record.expected_evidence) or list(record.expected_symbols)
        if not targets:
            completeness = 1.0 if answer_text.strip() else 0.0
        else:
            covered = sum(1 for t in targets if t.lower() in answer_lower)
            completeness = round(covered / len(targets), 4)

    # Claim-to-evidence support & unsupported claim detection
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", answer_text or "")
        if len(s.strip()) > 15
    ]
    technical_claims = []
    unsupported_claims: List[str] = []

    for sent in sentences:
        # Identify sentences making specific code claims (file paths or CamelCase/snake_case symbols)
        file_refs = [normalize_path(m) for m in _FILE_REF_PATTERN.findall(sent)]
        code_idents = re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,})`", sent)
        if not file_refs and not code_idents:
            continue
        technical_claims.append(sent)

        files_ok = all(
            (f in retrieved_files or f in indexed_file_line_counts)
            for f in file_refs
        )
        # Every backticked identifier in the sentence should appear in retrieved context or be a known file
        idents_ok = all(
            (
                ident.lower() in retrieved_text_lower
                or normalize_path(ident) in retrieved_files
                or any(ident.lower() in rf for rf in retrieved_files)
            )
            for ident in code_idents
        )
        if not (files_ok and idents_ok):
            unsupported_claims.append(sent[:180])

    if technical_claims:
        claim_support_rate = round(
            (len(technical_claims) - len(unsupported_claims)) / len(technical_claims), 4
        )
    else:
        claim_support_rate = 1.0 if answer_text.strip() else 0.0

    # Faithfulness combines claim support and citation context validity
    if citation_val.total_citations > 0:
        faithfulness = round(
            0.5 * citation_val.context_validity_rate + 0.5 * claim_support_rate, 4
        )
    else:
        faithfulness = claim_support_rate

    return AnswerQualityResult(
        citation_validation=citation_val,
        claim_support_rate=claim_support_rate,
        faithfulness_score=faithfulness,
        completeness_score=completeness,
        unsupported_claims=unsupported_claims,
        judge_method="deterministic",
        judge_model=None,
    )


_LLM_JUDGE_PROMPT_TEMPLATE = """You are an impartial code-RAG evaluator.
Given the Question, Retrieved Context, Expected Evidence, and Generated Answer, score ONLY based on what is verifiable in the Retrieved Context.

Question: {question}
Expected Evidence: {expected_evidence}

Retrieved Context:
{context}

Generated Answer:
{answer}

Return strict JSON with keys:
- "faithfulness_score": float between 0.0 and 1.0
- "completeness_score": float between 0.0 and 1.0
- "unsupported_claims": list of strings (claims not supported by Retrieved Context)
- "notes": brief string explanation
"""


def evaluate_answer_quality_with_llm_judge(
    gemini_service,
    question: str,
    answer_text: str,
    record: BenchmarkRecord,
    retrieved_chunks: Sequence[CodeChunk],
    deterministic_result: AnswerQualityResult,
) -> AnswerQualityResult:
    """Supplementary LLM-as-a-judge evaluation; never overrides deterministic citation checks."""
    if gemini_service is None or getattr(gemini_service, "client", None) is None:
        return deterministic_result

    context_snippet = "\n\n".join(
        f"[{c.file_path}:{c.start_line}-{c.end_line}]\n{c.content}"
        for c in retrieved_chunks[:8]
    )[:12000]

    prompt = _LLM_JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        expected_evidence=", ".join(record.expected_evidence or record.expected_symbols),
        context=context_snippet,
        answer=answer_text[:4000],
    )

    try:
        response = gemini_service.client.models.generate_content(
            model=gemini_service.model_name,
            contents=prompt,
        )
        raw = (response.text or "").strip()
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            return deterministic_result
        parsed = json.loads(json_match.group(0))
        llm_faith = max(0.0, min(1.0, float(parsed.get("faithfulness_score", deterministic_result.faithfulness_score))))
        llm_comp = max(0.0, min(1.0, float(parsed.get("completeness_score", deterministic_result.completeness_score))))

        # Blend with deterministic ground-truth checks (deterministic citation validity stays authoritative)
        blended_faith = round(0.6 * deterministic_result.faithfulness_score + 0.4 * llm_faith, 4)
        blended_comp = round(0.5 * deterministic_result.completeness_score + 0.5 * llm_comp, 4)
        extra_unsupported = [str(x) for x in parsed.get("unsupported_claims", [])][:5]

        return AnswerQualityResult(
            citation_validation=deterministic_result.citation_validation,
            claim_support_rate=deterministic_result.claim_support_rate,
            faithfulness_score=blended_faith,
            completeness_score=blended_comp,
            unsupported_claims=_dedupe_preserve_order(
                list(deterministic_result.unsupported_claims) + extra_unsupported
            ),
            judge_method="llm+deterministic",
            judge_model=gemini_service.model_name,
            judge_notes=str(parsed.get("notes", ""))[:300],
        )
    except Exception as exc:
        logger.warning("Supplementary LLM judge failed; keeping deterministic scores: %s", exc)
        return deterministic_result
