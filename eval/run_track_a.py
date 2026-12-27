"""Track A (Retrieval Failure Decomposition) & Track A-E (Scoped Embedder Ablation) runner.

Enforces Hard Invariants 3 & 4:
- All 72 corpus documents remain indexed in PostgreSQL during both `dev` and `eval`.
- Queries are strictly filtered to `dev` (29 docs) or `eval` (43 docs) via `splits/manifest.json`.
- `--split eval` is hard-blocked by `eval/guard.py` unless `splits/frozen.sha256` matches and
  `--allow-eval` is passed explicitly.
- Every Arm is evaluated under identical character budgets (`B = 2000, 4000, 8000`) using
  Interval-Union span metrics + Stage 1/2 decomposition + document-clustered bootstrap 95% CI.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_rag.config import Settings
from adaptive_rag.db import DBPool, apply_schema, create_pool
from adaptive_rag.ingestion.chunker import IndexProfile
from adaptive_rag.ingestion.embedder import (
    Embedder,
    GeminiAPIEmbedder,
    HashMockEmbedder,
    ParquetCacheEmbedder,
    SentenceTransformerEmbedder,
)
from adaptive_rag.ingestion.indexer import index_documents
from adaptive_rag.ingestion.loader import (
    extract_referenced_file_paths,
    load_corpus_documents,
)
from adaptive_rag.retrieval.assembler import CharSpan, PackableChunk, pack_chunks_to_budget
from adaptive_rag.retrieval.reranker import HashMockReranker, ParquetCacheReranker, Reranker
from adaptive_rag.retrieval.search import SearchHit, SearchMode, search_chunks
from adaptive_rag.runtime import StageDiagnostics
from eval.guard import SplitName, require_eval_clearance
from eval.metrics import (
    SpanScore,
    cluster_bootstrap_ci,
    decompose_stage_metrics,
    span_recall_precision,
)
from eval.spec import EvaluatorSpec

BUDGETS: tuple[int, ...] = (2000, 4000, 8000)

_CROSS_REF_RE = re.compile(
    r"\b(?:subject to|pursuant to|as defined in|except as (?:set forth|provided) in|"
    r"in accordance with|refer(?:red)? to in)\s+(?:Section|Article|Clause|Schedule|Exhibit)\s+[0-9A-Za-z.]+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BenchmarkQuery:
    """Single LegalBench-RAG ground-truth evaluation query."""

    query_id: str
    sub_dataset: str
    query: str
    gold_spans: tuple[CharSpan, ...]
    doc_cluster_id: str


@dataclass(frozen=True)
class TrackAArmSpec:
    """Specification of one single-factor Track A arm."""

    arm_id: str
    profile: IndexProfile
    search_mode: SearchMode
    embedder_id: str
    rerank_top_k: int | None = None
    rerank_use_header: bool = False


def load_split_docs(splits_dir: Path, split: SplitName) -> set[str]:
    """Read `splits/dev_docs.txt` or `splits/eval_docs.txt`."""
    path = splits_dir / f"{split}_docs.txt"
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}. Run eval/prepare_splits.py first.")
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def load_benchmark_queries(
    benchmarks_dir: Path,
    allowed_docs: set[str],
) -> list[BenchmarkQuery]:
    """Load queries whose gold spans belong entirely to `allowed_docs`."""
    queries: list[BenchmarkQuery] = []
    for json_path in sorted(benchmarks_dir.glob("*.json")):
        sub_dataset = json_path.stem
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        tests = payload.get("tests", payload if isinstance(payload, list) else [])
        for idx, case in enumerate(tests):
            spans = [
                CharSpan(
                    file_path=str(s["file_path"]).replace("\\", "/"),
                    start_char=int(s["span"][0]),
                    end_char=int(s["span"][1]),
                )
                for s in case.get("snippets", [])
            ]
            if not spans:
                continue
            doc_set = {sp.file_path for sp in spans}
            if not doc_set.issubset(allowed_docs):
                continue
            queries.append(
                BenchmarkQuery(
                    query_id=f"{sub_dataset}:{idx:04d}",
                    sub_dataset=sub_dataset,
                    query=str(case["query"]),
                    gold_spans=tuple(spans),
                    doc_cluster_id=sorted(doc_set)[0],
                )
            )
    return queries


def _format_rerank_doc(hit: SearchHit, *, use_header: bool) -> str:
    if not use_header:
        return hit.raw_text
    header = f"[Document: {hit.doc_title}"
    if hit.section_path:
        header += f" | Section: {hit.section_path}"
    header += "]\n"
    return header + hit.raw_text


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _build_embedder(
    embedder_id: str,
    *,
    cache_dir: Path,
    settings: Settings,
    allow_live_fallback: bool,
) -> Embedder:
    if embedder_id == "mock-hash":
        return HashMockEmbedder(embedder_id="mock-hash", dim=settings.embedding_dim)

    fallback: Embedder | None = None
    if allow_live_fallback:
        if embedder_id == "qwen3-0.6b":
            fallback = SentenceTransformerEmbedder(
                "Qwen/Qwen3-Embedding-0.6B",
                embedder_id="qwen3-0.6b",
                dim=settings.embedding_dim,
            )
        elif embedder_id == "bge-m3":
            fallback = SentenceTransformerEmbedder(
                "BAAI/bge-m3",
                embedder_id="bge-m3",
                dim=settings.embedding_dim,
            )
        elif embedder_id == "gemini-001":
            if not settings.gemini_api_key:
                raise ValueError("GEMINI_API_KEY is required for live gemini-001 fallback.")
            fallback = GeminiAPIEmbedder(
                api_key=settings.gemini_api_key,
                model=settings.gemini_embedding_model,
                embedder_id="gemini-001",
                dim=settings.embedding_dim,
            )
        else:
            raise ValueError(f"Unsupported embedder_id: {embedder_id!r}")

    return ParquetCacheEmbedder(
        cache_dir / f"{embedder_id}.parquet",
        embedder_id=embedder_id,
        dim=settings.embedding_dim,
        fallback=fallback,
        persist_misses=allow_live_fallback,
    )


def _build_reranker(
    reranker_id: str,
    *,
    cache_dir: Path,
) -> Reranker:
    if reranker_id == "mock-reranker":
        return HashMockReranker(reranker_id="mock-reranker")
    return ParquetCacheReranker(
        cache_dir / f"{reranker_id}.parquet",
        reranker_id=reranker_id,
        fallback=None,
    )


def default_track_a_arms(
    primary_embedder_id: str,
    *,
    include_rerank: bool = True,
    compare_embedders: list[str] | None = None,
) -> list[TrackAArmSpec]:
    """Construct the standard Track A arms (`A0~A4b`) plus optional scoped `A-E` embedder arms."""
    arms = [
        TrackAArmSpec(
            "A0_naive500_dense", IndexProfile.NAIVE_500, SearchMode.DENSE, primary_embedder_id
        ),
        TrackAArmSpec(
            "A1_naive500_hdr_dense",
            IndexProfile.NAIVE_500_HDR,
            SearchMode.DENSE,
            primary_embedder_id,
        ),
        TrackAArmSpec(
            "A2_struct_hdr_dense", IndexProfile.STRUCT_HDR, SearchMode.DENSE, primary_embedder_id
        ),
        TrackAArmSpec(
            "A3_struct_hdr_hybrid",
            IndexProfile.STRUCT_HDR,
            SearchMode.HYBRID_RRF,
            primary_embedder_id,
        ),
    ]
    if include_rerank:
        arms.extend(
            [
                TrackAArmSpec(
                    "A4a_naive500_rerank_raw",
                    IndexProfile.NAIVE_500,
                    SearchMode.DENSE,
                    primary_embedder_id,
                    rerank_top_k=50,
                    rerank_use_header=False,
                ),
                TrackAArmSpec(
                    "A4b_struct_hdr_rerank_enriched",
                    IndexProfile.STRUCT_HDR,
                    SearchMode.HYBRID_RRF,
                    primary_embedder_id,
                    rerank_top_k=20,
                    rerank_use_header=True,
                ),
            ]
        )

    for emb_id in compare_embedders or []:
        if emb_id == primary_embedder_id:
            continue
        arms.append(
            TrackAArmSpec(
                f"AE_struct_hdr_dense_{emb_id}",
                IndexProfile.STRUCT_HDR,
                SearchMode.DENSE,
                emb_id,
            )
        )
        arms.append(
            TrackAArmSpec(
                f"AE_struct_hdr_hybrid_{emb_id}",
                IndexProfile.STRUCT_HDR,
                SearchMode.HYBRID_RRF,
                emb_id,
            )
        )
    return arms


async def evaluate_arm(
    pool: DBPool,
    queries: list[BenchmarkQuery],
    *,
    arm: TrackAArmSpec,
    embedder: Embedder,
    reranker: Reranker | None = None,
    budgets: tuple[int, ...] = BUDGETS,
    ef_search: int = 100,
    rrf_k: int = 60,
    export_candidates_out: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Evaluate a single Track A arm across all character budgets and failure-mode buckets."""
    query_vecs = embedder.embed([q.query for q in queries], input_type="query")
    scores_by_budget: dict[int, list[SpanScore]] = {b: [] for b in budgets}
    by_dataset_4000: dict[str, list[SpanScore]] = defaultdict(list)

    # Failure diagnostics & LightRAG-style Stage Diagnostics (Ch.10) at primary budget (4,000 chars)
    doc_miss_count = 0
    partial_span_count = 0
    cross_ref_in_failed_hits = 0
    truncation_in_failed_hits = 0
    failed_with_doc_hit = 0
    raw_candidate_recalls: list[float] = []
    pre_rerank_recalls_4k: list[float] = []
    dropped_by_budget_counts: list[int] = []

    fetch_k = arm.rerank_top_k or 40

    for q, q_vec in zip(queries, query_vecs, strict=True):
        diag = StageDiagnostics()
        hits = await search_chunks(
            pool,
            query_text=q.query,
            query_embedding=q_vec,
            profile=arm.profile,
            embedder_id=arm.embedder_id,
            mode=arm.search_mode,
            top_k=fetch_k,
            candidate_k=max(50, fetch_k),
            rrf_k=rrf_k,
            ef_search=ef_search,
        )
        diag.log_stage("raw_candidates", [h.chunk_id for h in hits])

        pre_rerank_packables = [h.to_packable() for h in hits]
        gold_list = list(q.gold_spans)
        raw_spans = [CharSpan(h.file_path, h.start_char, h.end_char) for h in hits]
        raw_candidate_recalls.append(span_recall_precision(raw_spans, gold_list).recall)
        pre_rerank_packed_4k = pack_chunks_to_budget(pre_rerank_packables, char_budget=4000)
        pre_rerank_recalls_4k.append(
            span_recall_precision(list(pre_rerank_packed_4k.spans), gold_list).recall
        )

        packables: list[PackableChunk]
        if arm.rerank_top_k is not None:
            doc_texts = [_format_rerank_doc(h, use_header=arm.rerank_use_header) for h in hits]
            if export_candidates_out is not None:
                for doc_text in doc_texts:
                    export_candidates_out.append(
                        {"arm_id": arm.arm_id, "query": q.query, "document": doc_text}
                    )
            if reranker is None:
                raise ValueError(f"Arm {arm.arm_id} requires a reranker.")
            rr_scores = reranker.score(q.query, doc_texts)
            packables = [
                PackableChunk(
                    chunk_id=h.chunk_id,
                    document_id=h.document_id,
                    file_path=h.file_path,
                    doc_title=h.doc_title,
                    chunk_index=h.chunk_index,
                    section_path=h.section_path,
                    start_char=h.start_char,
                    end_char=h.end_char,
                    raw_text=h.raw_text,
                    score=float(sc),
                )
                for h, sc in zip(hits, rr_scores, strict=True)
            ]
            reranked_order = sorted(
                packables, key=lambda c: (-c.score, c.document_id, c.chunk_index)
            )
            diag.log_stage("after_rerank", [c.chunk_id for c in reranked_order])
        else:
            packables = pre_rerank_packables

        for b in budgets:
            packed = pack_chunks_to_budget(packables, char_budget=b)
            score = span_recall_precision(list(packed.spans), gold_list)
            scores_by_budget[b].append(score)

            if b == 4000:
                diag.log_stage("after_budget_4000", [c.chunk_id for c in packed.chunks])
                dropped_by_budget_counts.append(
                    len(diag.dropped_between("raw_candidates", "after_budget_4000"))
                )
                by_dataset_4000[q.sub_dataset].append(score)
                if not score.doc_hit:
                    doc_miss_count += 1
                elif score.recall < 0.80:
                    partial_span_count += 1
                    failed_with_doc_hit += 1
                    joined = "\n".join(c.raw_text for c in packed.chunks)
                    if _CROSS_REF_RE.search(joined):
                        cross_ref_in_failed_hits += 1
                    if packed.chunks and not packed.chunks[0].raw_text.rstrip().endswith(
                        (".", ";", '"', ")")
                    ):
                        truncation_in_failed_hits += 1

    budget_metrics: dict[str, dict[str, float]] = {
        str(b): decompose_stage_metrics(scores_by_budget[b]) for b in budgets
    }
    recalls_4k = [s.recall for s in scores_by_budget[4000]]
    clusters = [q.doc_cluster_id for q in queries]
    ci_4k = cluster_bootstrap_ci(recalls_4k, clusters, n_resamples=1000, seed=42)
    mean_raw_recall = float(np.mean(raw_candidate_recalls))
    mean_pre_rerank_4k = float(np.mean(pre_rerank_recalls_4k))
    mean_final_4k = float(np.mean(recalls_4k))

    return {
        "arm_id": arm.arm_id,
        "profile": arm.profile.value,
        "search_mode": arm.search_mode.value,
        "embedder_id": arm.embedder_id,
        "rerank_top_k": arm.rerank_top_k,
        "n_queries": len(queries),
        "metrics_by_budget": budget_metrics,
        "stage_survival_at_4000": {
            "mean_recall_in_raw_candidates": mean_raw_recall,
            "mean_pre_rerank_recall_4000": mean_pre_rerank_4k,
            "mean_final_recall_4000": mean_final_4k,
            "rerank_delta_recall_4000": mean_final_4k - mean_pre_rerank_4k,
            "budget_truncation_drop_4000": mean_raw_recall - mean_final_4k,
            "mean_chunks_dropped_by_4000_cap": float(np.mean(dropped_by_budget_counts)),
        },
        "recall_at_4000_cluster_ci95": {
            "mean": ci_4k.mean,
            "ci_low": ci_4k.ci_low,
            "ci_high": ci_4k.ci_high,
            "n_clusters": ci_4k.n_clusters,
        },
        "by_sub_dataset_at_4000": {
            ds: decompose_stage_metrics(ds_scores)
            for ds, ds_scores in sorted(by_dataset_4000.items())
        },
        "failure_taxonomy_at_4000": {
            "stage1_doc_miss_rate": doc_miss_count / len(queries),
            "stage2_incomplete_span_rate": partial_span_count / len(queries),
            "cross_ref_cue_share_in_stage2_failures": (
                cross_ref_in_failed_hits / failed_with_doc_hit if failed_with_doc_hit else 0.0
            ),
            "truncation_cue_share_in_stage2_failures": (
                truncation_in_failed_hits / failed_with_doc_hit if failed_with_doc_hit else 0.0
            ),
            "n_stage1_doc_miss": doc_miss_count,
            "n_stage2_incomplete": partial_span_count,
        },
        "per_query_recall_4000": [round(float(x), 6) for x in np.asarray(recalls_4k)],
    }


async def run_track_a(
    *,
    split: SplitName,
    allow_eval: bool,
    primary_embedder_id: str,
    compare_embedders: list[str],
    reranker_id: str,
    include_rerank: bool,
    allow_live_fallback: bool,
    export_rerank_candidates: Path | None,
    output_path: Path,
) -> dict[str, Any]:
    """Execute Track A + optional Track A-E end-to-end against PostgreSQL + pgvector."""
    repo_root = Path(__file__).resolve().parents[1]
    frozen_digest = require_eval_clearance(split, allow_eval=allow_eval, repo_root=repo_root)

    settings = Settings()
    await apply_schema(settings.database_url)
    pool = create_pool(settings.database_url, min_size=2, max_size=8)
    await pool.open(wait=True)

    try:
        # Invariant 3: ALWAYS index all 72 documents so distractor difficulty stays constant.
        ref_paths = extract_referenced_file_paths(settings.data_dir / "benchmarks")
        all_docs = load_corpus_documents(settings.data_dir / "corpus", allowed_file_paths=ref_paths)
        allowed_docs = load_split_docs(settings.splits_dir, split)
        queries = load_benchmark_queries(settings.data_dir / "benchmarks", allowed_docs)
        if not queries:
            raise ValueError(f"No queries found for split={split!r}")

        arms = default_track_a_arms(
            primary_embedder_id,
            include_rerank=include_rerank,
            compare_embedders=compare_embedders,
        )

        # Build embedders & index required (profile, embedder_id) combinations idempotently.
        embedders: dict[str, Embedder] = {}
        needed_pairs: set[tuple[IndexProfile, str]] = {(a.profile, a.embedder_id) for a in arms}
        for emb_id in sorted({e for _, e in needed_pairs}):
            embedders[emb_id] = _build_embedder(
                emb_id,
                cache_dir=settings.cache_dir,
                settings=settings,
                allow_live_fallback=allow_live_fallback,
            )

        for profile, emb_id in sorted(needed_pairs, key=lambda p: (p[0].value, p[1])):
            await index_documents(pool, all_docs, profile=profile, embedder=embedders[emb_id])

        reranker = (
            _build_reranker(reranker_id, cache_dir=settings.cache_dir) if include_rerank else None
        )
        exported_pairs: list[dict[str, str]] | None = [] if export_rerank_candidates else None

        arm_results: list[dict[str, Any]] = []
        for arm in arms:
            if export_rerank_candidates is not None and arm.rerank_top_k is not None:
                # Export candidate pairs without requiring cached reranker scores yet.
                await _export_candidates_for_arm(
                    pool,
                    queries,
                    arm=arm,
                    embedder=embedders[arm.embedder_id],
                    ef_search=settings.hnsw_ef_search,
                    rrf_k=settings.rrf_k,
                    out_list=exported_pairs if exported_pairs is not None else [],
                )
                continue

            res = await evaluate_arm(
                pool,
                queries,
                arm=arm,
                embedder=embedders[arm.embedder_id],
                reranker=reranker if arm.rerank_top_k is not None else None,
                ef_search=settings.hnsw_ef_search,
                rrf_k=settings.rrf_k,
            )
            arm_results.append(res)

        if export_rerank_candidates is not None and exported_pairs is not None:
            export_rerank_candidates.parent.mkdir(parents=True, exist_ok=True)
            # Deduplicate exact (query, document) pairs for minimal Colab GPU runtime.
            seen: set[tuple[str, str]] = set()
            with export_rerank_candidates.open("w", encoding="utf-8") as fh:
                for row in exported_pairs:
                    key = (row["query"], row["document"])
                    if key in seen:
                        continue
                    seen.add(key)
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        git_sha = _git_sha(repo_root)
        spec = EvaluatorSpec(
            track="Track A + Track A-E",
            impl_version="1.0.0",
            split=split,
            git_sha=git_sha,
            primary_model=primary_embedder_id,
            threshold=0.80,
            frozen_digest=frozen_digest,
        )
        report: dict[str, Any] = {
            "track": "Track A + Track A-E",
            "git_sha": git_sha,
            "split": split,
            "frozen_digest": frozen_digest,
            "evaluator_spec": spec.to_dict(),
            "total_indexed_documents": len(all_docs),
            "n_queries": len(queries),
            "primary_embedder_id": primary_embedder_id,
            "compare_embedders": compare_embedders,
            "arms": arm_results,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
    finally:
        await pool.close()


async def _export_candidates_for_arm(
    pool: DBPool,
    queries: list[BenchmarkQuery],
    *,
    arm: TrackAArmSpec,
    embedder: Embedder,
    ef_search: int,
    rrf_k: int,
    out_list: list[dict[str, str]],
) -> None:
    assert arm.rerank_top_k is not None
    query_vecs = embedder.embed([q.query for q in queries], input_type="query")
    for q, q_vec in zip(queries, query_vecs, strict=True):
        hits = await search_chunks(
            pool,
            query_text=q.query,
            query_embedding=q_vec,
            profile=arm.profile,
            embedder_id=arm.embedder_id,
            mode=arm.search_mode,
            top_k=arm.rerank_top_k,
            candidate_k=max(50, arm.rerank_top_k),
            rrf_k=rrf_k,
            ef_search=ef_search,
        )
        for h in hits:
            out_list.append(
                {
                    "arm_id": arm.arm_id,
                    "query": q.query,
                    "document": _format_rerank_doc(h, use_header=arm.rerank_use_header),
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Track A retrieval decomposition & Track A-E embedder ablation."
    )
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    parser.add_argument("--allow-eval", action="store_true")
    parser.add_argument("--embedder", default="qwen3-0.6b")
    parser.add_argument(
        "--compare-embedders",
        default="",
        help="Comma-separated extra embedders for scoped Track A-E (e.g. bge-m3,gemini-001).",
    )
    parser.add_argument("--reranker", default="qwen3-reranker-0.6b")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--allow-live-fallback", action="store_true")
    parser.add_argument(
        "--export-rerank-candidates",
        type=Path,
        default=None,
        help="Export exact (query, document) pairs for A4a/A4b to JSONL for Colab GPU scoring.",
    )
    parser.add_argument("--output", type=Path, default=Path("results/track_a_dev.json"))
    args = parser.parse_args()

    extra = [s.strip() for s in args.compare_embedders.split(",") if s.strip()]
    report = asyncio.run(
        run_track_a(
            split=args.split,
            allow_eval=args.allow_eval,
            primary_embedder_id=args.embedder,
            compare_embedders=extra,
            reranker_id=args.reranker,
            include_rerank=not args.no_rerank,
            allow_live_fallback=args.allow_live_fallback,
            export_rerank_candidates=args.export_rerank_candidates,
            output_path=args.output,
        )
    )
    print(f"Saved Track A report to {args.output} ({len(report['arms'])} arms, split={args.split})")
    for arm in report["arms"]:
        m4k = arm["metrics_by_budget"]["4000"]
        print(
            f"  {arm['arm_id']:32s} | R@4k={m4k['mean_recall']:.4f} "
            f"| DocHit={m4k['stage1_doc_hit_rate']:.4f} "
            f"| CondR={m4k['stage2_conditional_recall']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
