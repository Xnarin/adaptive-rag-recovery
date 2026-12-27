"""Reproducible downloader for official `LegalBench-RAG-mini` (72 docs, 776 queries).

Reproduces the exact deterministic mini-subset selection from
`zeroentropy-ai/legalbenchrag/legalbenchrag/benchmark.py`:
  - `MAX_TESTS_PER_BENCHMARK = 194` per sub-dataset (`194 x 4 = 776` queries)
  - `SORT_BY_DOCUMENT = True` using `random.seed(test["snippets"][0]["file_path"]); random.random()`
  - Downloads ONLY the 72 referenced corpus `.txt` files from the byte-exact HuggingFace mirror
    `awinml/legalbench-rag` and verifies SHA-256 against upstream `SHA256SUMS`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

HF_DATASET_BASE = "https://huggingface.co/datasets/awinml/legalbench-rag/resolve/main"
BENCHMARKS: tuple[str, ...] = ("privacy_qa", "contractnli", "cuad", "maud")
MAX_TESTS_PER_BENCHMARK = 194


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fetch_bytes(client: httpx.Client, rel_path: str) -> bytes:
    encoded = "/".join(quote(part, safe="") for part in rel_path.split("/"))
    url = f"{HF_DATASET_BASE}/{encoded}"
    resp = client.get(url, follow_redirects=True, timeout=60.0)
    resp.raise_for_status()
    return resp.content


def _parse_sha256sums(raw_text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            digest, rel_path = parts
            mapping[rel_path.lstrip("./")] = digest.lower()
    return mapping


def select_official_mini_tests(
    tests: list[dict[str, Any]],
    *,
    max_tests: int = MAX_TESTS_PER_BENCHMARK,
) -> list[dict[str, Any]]:
    """Apply the exact deterministic `SORT_BY_DOCUMENT` mini slicing from LegalBench-RAG."""
    if len(tests) <= max_tests:
        return list(tests)

    def _sort_key(test: dict[str, Any]) -> float:
        random.seed(str(test["snippets"][0]["file_path"]))
        return random.random()

    ordered = sorted(tests, key=_sort_key)
    return ordered[:max_tests]


def download_legalbench_rag_mini(
    output_dir: Path,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Download and verify LegalBench-RAG-mini benchmarks (776 queries) and corpus (72 docs)."""
    bench_dir = output_dir / "benchmarks"
    corpus_dir = output_dir / "corpus"
    bench_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client() as client:
        checksums: dict[str, str] = {}
        if verify_sha256:
            sums_bytes = _fetch_bytes(client, "SHA256SUMS")
            checksums = _parse_sha256sums(sums_bytes.decode("utf-8"))

        referenced_paths: set[str] = set()
        query_counts: dict[str, int] = {}

        for name in BENCHMARKS:
            rel_bench = f"benchmarks/{name}.json"
            raw_bytes = _fetch_bytes(client, rel_bench)
            if verify_sha256 and rel_bench in checksums:
                actual = _sha256_bytes(raw_bytes)
                if actual != checksums[rel_bench]:
                    raise ValueError(
                        f"SHA-256 mismatch for {rel_bench}: expected {checksums[rel_bench]}, got {actual}"
                    )

            payload = json.loads(raw_bytes.decode("utf-8"))
            mini_tests = select_official_mini_tests(payload["tests"])
            for case in mini_tests:
                case["tags"] = [name]
                for snip in case.get("snippets", []):
                    referenced_paths.add(str(snip["file_path"]).replace("\\", "/"))

            query_counts[name] = len(mini_tests)
            mini_payload = {"tests": mini_tests}
            (bench_dir / f"{name}.json").write_text(
                json.dumps(mini_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        total_chars = 0
        for rel_doc in sorted(referenced_paths):
            target = corpus_dir / rel_doc
            target.parent.mkdir(parents=True, exist_ok=True)
            rel_remote = f"corpus/{rel_doc}"

            if target.exists():
                doc_bytes = target.read_bytes()
            else:
                doc_bytes = _fetch_bytes(client, rel_remote)
                target.write_bytes(doc_bytes)

            if verify_sha256 and rel_remote in checksums:
                actual = _sha256_bytes(doc_bytes)
                if actual != checksums[rel_remote]:
                    raise ValueError(
                        f"SHA-256 mismatch for {rel_remote}: expected {checksums[rel_remote]}, got {actual}"
                    )
            # LegalBench-RAG gold character spans use Python universal-newline (`\n`) indexing.
            total_chars += len(target.read_text(encoding="utf-8"))

    return {
        "output_dir": str(output_dir),
        "documents": len(referenced_paths),
        "total_chars": total_chars,
        "queries": sum(query_counts.values()),
        "queries_by_benchmark": query_counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download official LegalBench-RAG-mini (72 docs, 776 queries)."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/legalbench_rag_mini"))
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args()

    summary = download_legalbench_rag_mini(
        args.output_dir,
        verify_sha256=not args.skip_sha256,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
