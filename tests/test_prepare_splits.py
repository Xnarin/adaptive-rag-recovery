"""Tests for deterministic document-level stratified dev/eval split generation."""

from __future__ import annotations

import json
from pathlib import Path

from adaptive_rag.ingestion.loader import SubDataset
from eval.prepare_splits import DEV_DOC_COUNTS, assign_document_splits, prepare_splits


def test_assign_document_splits_is_deterministic_disjoint_and_stratified() -> None:
    docs_by_ds: dict[SubDataset, list[str]] = {
        "privacy_qa": [f"privacy_qa/doc_{i}.txt" for i in range(7)],
        "contractnli": [f"contractnli/doc_{i}.txt" for i in range(18)],
        "cuad": [f"cuad/doc_{i}.txt" for i in range(29)],
        "maud": [f"maud/doc_{i}.txt" for i in range(18)],
    }
    dev1, eval1 = assign_document_splits(docs_by_ds, seed=20260116)
    dev2, eval2 = assign_document_splits(docs_by_ds, seed=20260116)

    assert dev1 == dev2
    assert eval1 == eval2
    assert len(dev1) == 29
    assert len(eval1) == 43
    assert set(dev1).isdisjoint(set(eval1))

    for ds, expected_dev in DEV_DOC_COUNTS.items():
        actual_dev = sum(1 for fp in dev1 if fp.startswith(f"{ds}/"))
        assert actual_dev == expected_dev


def test_prepare_splits_writes_manifest_and_txt_files(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    corpus_dir = data_dir / "corpus"
    bench_dir = data_dir / "benchmarks"
    (corpus_dir / "cuad").mkdir(parents=True)
    (corpus_dir / "maud").mkdir(parents=True)
    bench_dir.mkdir(parents=True)

    (corpus_dir / "cuad" / "a.txt").write_text("Contract A content clause.", encoding="utf-8")
    (corpus_dir / "cuad" / "b.txt").write_text("Contract B content clause.", encoding="utf-8")
    (corpus_dir / "maud" / "c.txt").write_text("Merger C content clause.", encoding="utf-8")
    (corpus_dir / "maud" / "d.txt").write_text("Merger D content clause.", encoding="utf-8")

    bench = {
        "tests": [
            {"query": "q1", "snippets": [{"file_path": "cuad/a.txt", "span": [0, 10]}]},
            {"query": "q2", "snippets": [{"file_path": "cuad/b.txt", "span": [0, 10]}]},
            {"query": "q3", "snippets": [{"file_path": "maud/c.txt", "span": [0, 10]}]},
            {"query": "q4", "snippets": [{"file_path": "maud/d.txt", "span": [0, 10]}]},
        ]
    }
    (bench_dir / "sample.json").write_text(json.dumps(bench), encoding="utf-8")

    splits_dir = tmp_path / "splits"
    manifest = prepare_splits(
        data_dir=data_dir,
        splits_dir=splits_dir,
        seed=42,
        require_mini_counts=False,
    )
    assert manifest["total_documents"] == 4
    assert manifest["dev_doc_count"] + manifest["eval_doc_count"] == 4
    assert manifest["query_counts"]["mixed_doc_queries"] == 0
    assert (splits_dir / "dev_docs.txt").exists()
    assert (splits_dir / "eval_docs.txt").exists()
    assert (splits_dir / "manifest.json").exists()
