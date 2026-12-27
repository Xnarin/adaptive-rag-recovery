"""Deterministic document-level stratified dev/eval split generator for LegalBench-RAG-mini.

Produces:
- `splits/dev_docs.txt`  (29 documents: PrivacyQA 3, ContractNLI 7, CUAD 12, MAUD 7)
- `splits/eval_docs.txt` (43 documents: PrivacyQA 4, ContractNLI 11, CUAD 17, MAUD 11)
- `splits/manifest.json` (72-doc SHA-256 checksums, query counts, and split assignments)

Note: While queries are strictly separated into `dev` and `eval`, all 72 documents stay indexed
in PostgreSQL during both phases so retrieval distractor difficulty remains invariant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from adaptive_rag.ingestion.loader import (
    VALID_SUB_DATASETS,
    SubDataset,
    extract_referenced_file_paths,
    load_corpus_documents,
)

# Exact target dev document counts per sub-dataset (29 dev / 43 eval = 72 total).
DEV_DOC_COUNTS: dict[SubDataset, int] = {
    "privacy_qa": 3,
    "contractnli": 7,
    "cuad": 12,
    "maud": 7,
}


def assign_document_splits(
    docs_by_dataset: dict[SubDataset, list[str]],
    *,
    seed: int = 20260116,
    dev_counts: dict[SubDataset, int] = DEV_DOC_COUNTS,
) -> tuple[list[str], list[str]]:
    """Deterministically partition document paths into disjoint stratified `dev` and `eval` sets."""
    rng = random.Random(seed)
    dev_docs: list[str] = []
    eval_docs: list[str] = []

    for ds in VALID_SUB_DATASETS:
        paths = sorted(docs_by_dataset.get(ds, []))
        if not paths:
            continue
        shuffled = list(paths)
        rng.shuffle(shuffled)
        target = dev_counts.get(ds, max(1, round(len(shuffled) * 0.4)))
        if target >= len(shuffled):
            target = max(1, len(shuffled) - 1)
        dev_docs.extend(shuffled[:target])
        eval_docs.extend(shuffled[target:])

    return sorted(dev_docs), sorted(eval_docs)


def prepare_splits(
    *,
    data_dir: Path,
    splits_dir: Path,
    seed: int = 20260116,
    require_mini_counts: bool = True,
) -> dict[str, Any]:
    """Read `data_dir/{corpus,benchmarks}` and generate deterministic split artifacts."""
    corpus_dir = data_dir / "corpus"
    benchmarks_dir = data_dir / "benchmarks"
    if not corpus_dir.exists() or not benchmarks_dir.exists():
        raise FileNotFoundError(
            f"Expected `corpus/` and `benchmarks/` inside {data_dir}. "
            "Download LegalBench-RAG-mini (e.g., HF mirror `awinml/legalbench-rag`) first."
        )

    referenced_paths = extract_referenced_file_paths(benchmarks_dir)
    docs = load_corpus_documents(corpus_dir, allowed_file_paths=referenced_paths)

    if require_mini_counts and len(docs) != 72:
        raise ValueError(
            f"Expected 72 LegalBench-RAG-mini documents, found {len(docs)}. "
            "Pass --no-strict-counts only for custom subsets."
        )

    docs_by_ds: dict[SubDataset, list[str]] = defaultdict(list)
    for d in docs:
        docs_by_ds[d.sub_dataset].append(d.file_path)

    dev_docs, eval_docs = assign_document_splits(docs_by_ds, seed=seed)
    dev_set = set(dev_docs)
    eval_set = set(eval_docs)
    assert not (dev_set & eval_set), "Dev and eval document sets must be disjoint"

    query_counts = {"dev": 0, "eval": 0, "mixed_doc_queries": 0, "total": 0}
    for json_path in sorted(benchmarks_dir.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        tests = payload.get("tests", payload if isinstance(payload, list) else [])
        for case in tests:
            fps = {
                str(s["file_path"]).replace("\\", "/")
                for s in case.get("snippets", [])
                if s.get("file_path")
            }
            query_counts["total"] += 1
            if fps and fps.issubset(dev_set):
                query_counts["dev"] += 1
            elif fps and fps.issubset(eval_set):
                query_counts["eval"] += 1
            else:
                query_counts["mixed_doc_queries"] += 1

    if require_mini_counts and query_counts["total"] != 776:
        raise ValueError(
            f"Expected 776 LegalBench-RAG-mini queries, found {query_counts['total']}."
        )

    manifest: dict[str, Any] = {
        "dataset": "LegalBench-RAG-mini",
        "seed": seed,
        "total_documents": len(docs),
        "total_chars": sum(d.char_length for d in docs),
        "dev_doc_count": len(dev_docs),
        "eval_doc_count": len(eval_docs),
        "query_counts": query_counts,
        "sub_dataset_doc_counts": {
            ds: {
                "total": len(docs_by_ds[ds]),
                "dev": sum(1 for fp in docs_by_ds[ds] if fp in dev_set),
                "eval": sum(1 for fp in docs_by_ds[ds] if fp in eval_set),
            }
            for ds in VALID_SUB_DATASETS
        },
        "documents": [
            {
                "file_path": d.file_path,
                "sub_dataset": d.sub_dataset,
                "doc_title": d.doc_title,
                "char_length": d.char_length,
                "content_sha256": d.content_sha256,
                "split": "dev" if d.file_path in dev_set else "eval",
            }
            for d in docs
        ],
    }

    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "dev_docs.txt").write_text("\n".join(dev_docs) + "\n", encoding="utf-8")
    (splits_dir / "eval_docs.txt").write_text("\n".join(eval_docs) + "\n", encoding="utf-8")
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    (splits_dir / "manifest.json").write_bytes(manifest_bytes)
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare deterministic dev/eval splits for LegalBench-RAG-mini."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/legalbench_rag_mini"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--seed", type=int, default=20260116)
    parser.add_argument("--no-strict-counts", action="store_true")
    args = parser.parse_args()

    manifest = prepare_splits(
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
        seed=args.seed,
        require_mini_counts=not args.no_strict_counts,
    )
    print(
        f"Prepared splits in {args.splits_dir}: "
        f"{manifest['dev_doc_count']} dev docs / {manifest['eval_doc_count']} eval docs, "
        f"queries={manifest['query_counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
