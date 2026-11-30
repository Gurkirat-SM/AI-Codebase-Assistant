"""Dataset loading, discovery, and repository-aware compatibility validation for RAGBench."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from backend.app.eval.metrics import normalize_path
from backend.app.eval.schemas import BenchmarkDataset, DatasetCompatibilityReport

DEFAULT_DATASETS_DIR = Path("backend/app/eval/datasets")


class IncompatibleDatasetError(ValueError):
    """Raised when a benchmark dataset is incompatible with the target repository."""


def load_dataset(dataset_path: str | Path) -> BenchmarkDataset:
    """Load and validate a RAGBench JSON dataset file."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return BenchmarkDataset.model_validate(data)


def save_dataset(dataset: BenchmarkDataset, out_path: str | Path) -> Path:
    """Persist a validated BenchmarkDataset to JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
    return path


def discover_datasets(datasets_dir: str | Path = DEFAULT_DATASETS_DIR) -> List[Path]:
    """Discover all benchmark JSON files in datasets_dir, sorted by filename."""
    d = Path(datasets_dir)
    if not d.exists():
        return []
    return sorted(p for p in d.glob("*.json") if p.is_file())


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


def check_dataset_compatibility(
    dataset: BenchmarkDataset,
    repo_path: str | Path,
    min_compatibility_pct: float = 50.0,
) -> DatasetCompatibilityReport:
    """Check file and symbol compatibility of a benchmark dataset against a target repository."""
    root = Path(repo_path).resolve()
    target_repo_name = root.name

    all_expected_files: List[str] = []
    seen_files = set()
    all_expected_symbols: List[str] = []
    seen_symbols = set()

    compatible_files: List[str] = []
    missing_files: List[str] = []
    compatible_symbols: List[str] = []
    missing_symbols: List[str] = []

    file_content_cache: Dict[str, str] = {}

    for rec in dataset.records:
        rec_contents: List[str] = []
        for fpath in rec.expected_files:
            norm = normalize_path(fpath)
            if norm not in seen_files:
                seen_files.add(norm)
                all_expected_files.append(norm)
                full_path = root / norm
                if full_path.is_file():
                    compatible_files.append(norm)
                    file_content_cache[norm] = full_path.read_text(encoding="utf-8", errors="replace")
                else:
                    missing_files.append(norm)
            if norm in file_content_cache:
                rec_contents.append(file_content_cache[norm])

        combined_rec = "\n".join(rec_contents)
        for sym in rec.expected_symbols:
            if sym in seen_symbols:
                continue
            seen_symbols.add(sym)
            all_expected_symbols.append(sym)
            if combined_rec and re.search(rf"\b{re.escape(sym)}\b", combined_rec):
                compatible_symbols.append(sym)
            else:
                missing_symbols.append(sym)

    total_checks = len(all_expected_files) + len(all_expected_symbols)
    passed_checks = len(compatible_files) + len(compatible_symbols)
    compat_pct = round((passed_checks / total_checks) * 100.0, 2) if total_checks > 0 else 100.0

    is_compatible = compat_pct >= min_compatibility_pct
    _, errors = validate_dataset_against_repo(dataset, root)

    ds_norm = re.sub(r"[^a-z0-9]", "", (dataset.repo_name or "").lower())
    target_norm = re.sub(r"[^a-z0-9]", "", target_repo_name.lower())
    names_match = bool(ds_norm and target_norm and (ds_norm in target_norm or target_norm in ds_norm))

    repo_mismatch_warning = None
    if not is_compatible:
        repo_mismatch_warning = (
            f"Dataset '{dataset.dataset_id}' (designed for '{dataset.repo_name}') is incompatible with "
            f"target repository '{target_repo_name}' ({compat_pct:.1f}% compatibility; "
            f"{len(missing_files)}/{len(all_expected_files)} files missing, "
            f"{len(missing_symbols)}/{len(all_expected_symbols)} symbols missing)."
        )
    elif (missing_files or missing_symbols) and not names_match:
        repo_mismatch_warning = (
            f"Dataset '{dataset.dataset_id}' targets '{dataset.repo_name}' while selected repository is "
            f"'{target_repo_name}' ({compat_pct:.1f}% compatibility)."
        )

    return DatasetCompatibilityReport(
        dataset_id=dataset.dataset_id,
        dataset_repo_name=dataset.repo_name,
        target_repo_path=str(root),
        target_repo_name=target_repo_name,
        total_expected_files=len(all_expected_files),
        compatible_files=compatible_files,
        missing_files=missing_files,
        total_expected_symbols=len(all_expected_symbols),
        compatible_symbols=compatible_symbols,
        missing_symbols=missing_symbols,
        compatibility_percentage=compat_pct,
        is_compatible=is_compatible,
        repo_mismatch_warning=repo_mismatch_warning,
        errors=errors,
    )
