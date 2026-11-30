"""Dataset loading and repository ground-truth validation for RAGBench."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from backend.app.eval.metrics import normalize_path
from backend.app.eval.schemas import BenchmarkDataset


def load_dataset(dataset_path: str | Path) -> BenchmarkDataset:
    """Load and validate a RAGBench JSON dataset file."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return BenchmarkDataset.model_validate(data)


def validate_dataset_against_repo(
    dataset: BenchmarkDataset,
    repo_path: str | Path,
) -> Tuple[bool, List[str]]:
    """Verify that every expected file path, line range, and symbol exists in repo_path.

    Returns:
        (is_valid, list_of_error_messages)
    """
    root = Path(repo_path).resolve()
    errors: List[str] = []
    seen_ids = set()

    for rec in dataset.records:
        if rec.question_id in seen_ids:
            errors.append(f"Duplicate question_id: {rec.question_id}")
        seen_ids.add(rec.question_id)

        if not rec.expect_absent and not rec.expected_files and not rec.expected_symbols:
            errors.append(
                f"{rec.question_id}: non-absent record must specify expected_files or expected_symbols"
            )

        file_contents: Dict[str, str] = {}
        for fpath in rec.expected_files:
            norm = normalize_path(fpath)
            full_path = root / norm
            if not full_path.is_file():
                errors.append(f"{rec.question_id}: expected file not found: {norm}")
                continue
            content = full_path.read_text(encoding="utf-8", errors="replace")
            file_contents[norm] = content

        if rec.expected_line_ranges:
            for fpath, rng in rec.expected_line_ranges.items():
                norm = normalize_path(fpath)
                full_path = root / norm
                if not full_path.is_file():
                    errors.append(f"{rec.question_id}: line-range file not found: {norm}")
                    continue
                if len(rng) != 2 or rng[0] < 1 or rng[1] < rng[0]:
                    errors.append(f"{rec.question_id}: invalid line range {rng} for {norm}")
                    continue
                lines = full_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if rng[1] > len(lines):
                    errors.append(
                        f"{rec.question_id}: end line {rng[1]} exceeds {norm} length ({len(lines)})"
                    )

        if rec.expected_symbols and file_contents:
            combined = "\n".join(file_contents.values())
            for sym in rec.expected_symbols:
                if not re.search(rf"\b{re.escape(sym)}\b", combined):
                    errors.append(
                        f"{rec.question_id}: expected symbol '{sym}' not found in {list(file_contents.keys())}"
                    )

    return len(errors) == 0, errors
