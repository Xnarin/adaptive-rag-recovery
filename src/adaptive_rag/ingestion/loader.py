"""LegalBench-RAG-mini corpus and benchmark loader."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SubDataset = Literal["privacy_qa", "contractnli", "cuad", "maud"]
VALID_SUB_DATASETS: tuple[SubDataset, ...] = ("privacy_qa", "contractnli", "cuad", "maud")


@dataclass(frozen=True)
class DocumentRecord:
    """Normalized corpus document ready for database ingestion."""

    file_path: str
    sub_dataset: SubDataset
    doc_title: str
    content_sha256: str
    raw_content: str

    @property
    def char_length(self) -> int:
        return len(self.raw_content)


def normalize_doc_title(file_path: str, raw_content: str = "") -> str:
    """Derive a clean searchable title from the relative corpus file path and opening lines.

    Used purely for public document catalog matching (`pg_trgm`) and contextual headers.
    """
    stem = Path(file_path).stem
    cleaned = re.sub(r"[_\-]+", " ", stem)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    first_heading = ""
    for line in raw_content.splitlines()[:8]:
        candidate = re.sub(r"\s+", " ", line).strip()
        if 8 <= len(candidate) <= 120 and not candidate.lower().startswith("exhibit"):
            first_heading = candidate
            break

    if first_heading and first_heading.lower() not in cleaned.lower():
        return f"{cleaned} — {first_heading}"[:200]
    return cleaned[:200] or file_path


def infer_sub_dataset(file_path: str) -> SubDataset:
    """Infer one of the four LegalBench-RAG sub-datasets from a relative corpus path."""
    lowered = file_path.replace("\\", "/").lower()
    for ds in VALID_SUB_DATASETS:
        if lowered.startswith(f"{ds}/") or f"/{ds}/" in lowered:
            return ds
    raise ValueError(f"Cannot infer LegalBench-RAG sub_dataset from path: {file_path!r}")


def load_corpus_documents(
    corpus_dir: Path,
    allowed_file_paths: set[str] | None = None,
) -> list[DocumentRecord]:
    """Load UTF-8 `.txt` corpus documents from `corpus_dir` in deterministic sorted order."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    docs: list[DocumentRecord] = []
    for path in sorted(corpus_dir.rglob("*.txt")):
        rel = path.relative_to(corpus_dir).as_posix()
        if allowed_file_paths is not None and rel not in allowed_file_paths:
            continue
        raw_content = path.read_text(encoding="utf-8")
        sha = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()
        sub_dataset = infer_sub_dataset(rel)
        docs.append(
            DocumentRecord(
                file_path=rel,
                sub_dataset=sub_dataset,
                doc_title=normalize_doc_title(rel, raw_content),
                content_sha256=sha,
                raw_content=raw_content,
            )
        )
    return docs


def extract_referenced_file_paths(benchmarks_dir: Path) -> set[str]:
    """Read `benchmarks/*.json` and collect all referenced corpus `file_path` entries."""
    referenced: set[str] = set()
    for json_path in sorted(benchmarks_dir.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        tests = payload.get("tests", payload if isinstance(payload, list) else [])
        for case in tests:
            for snippet in case.get("snippets", []):
                fp = snippet.get("file_path")
                if isinstance(fp, str) and fp:
                    referenced.add(fp.replace("\\", "/"))
    return referenced
