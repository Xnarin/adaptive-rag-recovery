"""Track B Evaluation Harness: Recovery Decision Policies (`B0 / B1 / B2 / B3a / B3b` + `B4 Oracle`) & Abstention.

Enforces Hard Invariants 2, 3, 4, 5, and 6:
- `B4 (Oracle)` lives strictly here in `eval/` and NEVER enters `src/adaptive_rag/agent/`.
- `--split eval` is hard-blocked by `eval/guard.py` until `splits/frozen.sha256` matches and
  `--allow-eval` is passed explicitly.
- All arms share the identical Track A `dev` winner retriever (`struct_hdr + Dense`, default `bge-m3`)
  and identical final `4,000`-char context budget (`pack_chunks_to_budget`).
- Reports primary `ΔRecall@4000`, threshold sensitivity `Recovery/Regression Rate@τ` (`τ ∈ {0.5, 0.8, 1.0}`),
  3-tier cost, Abstention F1, Citation Validity & Gold-Span Overlap, `NOT_EVALUATED` coverage,
  document-clustered bootstrap 95% CI, and exports an arm-blind JSONL sheet for manual 40-case review.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_rag.agent.generator import (
    AnthropicGeneratorClient,
    GeneratorLLMClient,
    MockGeneratorClient,
)
from adaptive_rag.agent.ontology import expand_query_with_ontology, strip_contract_prefix
from adaptive_rag.agent.pipeline import (
    PipelineConfig,
    encode_query,
    execute_recovery_tool,
    run_recovery_pipeline,
)
from adaptive_rag.agent.policy import (
    AnthropicRouterClient,
    B0NoRetryPolicy,
    B1AlwaysRetryPolicy,
    B2RulePolicy,
    B3aLLMTriggerPolicy,
    B3bLLMFullPolicy,
    MockRouterClient,
    RecoveryPolicy,
    RouterLLMClient,
    RulePolicyConfig,
)
from adaptive_rag.agent.state import ActionType
from adaptive_rag.config import Settings
from adaptive_rag.db import DBPool, apply_schema, create_pool
from adaptive_rag.ingestion.chunker import IndexProfile
from adaptive_rag.ingestion.embedder import (
    Embedder,
    HashMockEmbedder,
    ParquetCacheEmbedder,
    SentenceTransformerEmbedder,
)
from adaptive_rag.retrieval.assembler import CharSpan, pack_chunks_to_budget
from adaptive_rag.retrieval.search import SearchMode, match_catalog_documents, search_chunks
from adaptive_rag.runtime import CostLedger, RetryBudget
from eval.guard import SplitName, require_eval_clearance
from eval.metrics import (
    RecoveryQueryResult,
    abstention_prf1,
    cluster_bootstrap_ci,
    compute_track_b_summary,
    span_recall_precision,
)
from eval.run_track_a import BenchmarkQuery, load_benchmark_queries, load_split_docs
from eval.spec import EvalStatus, EvaluatorSpec, summarize_eval_coverage


@dataclass(frozen=True)
class UnanswerableQuery:
    """Single manually verified unanswerable test case (`U1` / `U2` / `U3`)."""

    query_id: str
    category: str  # U1 | U2 | U3
    query: str
    target_file_path: str | None = None


def load_unanswerable_queries(path: Path) -> list[UnanswerableQuery]:
    if not path.exists():
        return []
    rows: list[UnanswerableQuery] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        rows.append(
            UnanswerableQuery(
                query_id=str(obj["query_id"]),
                category=str(obj.get("category", "U1")),
                query=str(obj["query"]),
                target_file_path=obj.get("target_file_path"),
            )
        )
    return rows


def stratified_sample_queries(
    queries: list[BenchmarkQuery],
    *,
    per_dataset: int = 30,
    seed: int = 20260116,
) -> list[BenchmarkQuery]:
    """Deterministically sample up to `per_dataset` queries from each of the 4 sub-datasets."""
    by_ds: dict[str, list[BenchmarkQuery]] = defaultdict(list)
    for q in queries:
        by_ds[q.sub_dataset].append(q)

    rng = random.Random(seed)
    sampled: list[BenchmarkQuery] = []
    for ds in sorted(by_ds):
        pool = list(by_ds[ds])
        rng.shuffle(pool)
        sampled.extend(pool[:per_dataset])
    return sampled


def _git_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _citation_gold_span_overlap(
    citations_chunk_ids: list[int],
    packed_chunks_by_id: dict[int, tuple[str, int, int]],
    gold_spans: list[CharSpan],
) -> float:
    """Deterministic overlap between cited chunk spans and gold character spans."""
    cited_spans = [
        CharSpan(fp, s, e)
        for cid in citations_chunk_ids
        if cid in packed_chunks_by_id
        for fp, s, e in [packed_chunks_by_id[cid]]
    ]
    if not cited_spans:
        return 0.0
    return span_recall_precision(cited_spans, gold_spans).recall


async def evaluate_b4_oracle(
    pool: DBPool,
    queries: list[BenchmarkQuery],
    *,
    embedder: Embedder,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Evaluate `B4 (Oracle)` — evaluation-only upper bound within the defined 3-tool action space.

    For each query, evaluates Pass 1 (`ANSWER`) plus all 3 recovery tools (`FILTER_DOCUMENT`,
    `EXPAND_NEIGHBORS`, `REWRITE_QUERY`) under the exact same `4,000`-char budget and selects
    the single action achieving the highest `Recall@4000` (breaking ties in favor of no-retry).
    """
    recovery_rows: list[RecoveryQueryResult] = []
    oracle_action_counts: Counter[str] = Counter()
    pass1_recalls: list[float] = []
    final_recalls: list[float] = []
    clusters: list[str] = []

    for q in queries:
        gold_list = list(q.gold_spans)
        q_vec, _, _ = await encode_query(embedder, q.query)
        p1_hits = await search_chunks(
            pool,
            query_text=q.query,
            query_embedding=q_vec,
            profile=config.index_profile,
            embedder_id=embedder.embedder_id,
            mode=config.pass1_search_mode,
            top_k=config.pass1_top_k,
            candidate_k=max(50, config.pass1_top_k),
            rrf_k=config.rrf_k,
            exact_scan=config.exact_scan,
            ef_search=config.ef_search,
        )
        catalog = await match_catalog_documents(pool, q.query, top_k=3)
        p1_packed = pack_chunks_to_budget(
            [h.to_packable() for h in p1_hits], char_budget=config.final_char_budget
        )
        p1_recall = span_recall_precision(list(p1_packed.spans), gold_list).recall

        best_action = ActionType.ANSWER
        best_recall = p1_recall

        _, stripped_q = strip_contract_prefix(q.query)
        expanded_q, _ = expand_query_with_ontology(q.query)
        tool_specs: list[tuple[ActionType, tuple[int, ...], str | None]] = [
            (
                ActionType.FILTER_DOCUMENT,
                tuple(m.document_id for m in catalog[:2]),
                stripped_q,
            ),
            (ActionType.EXPAND_NEIGHBORS, (), None),
            (
                ActionType.REWRITE_QUERY,
                (catalog[0].document_id,) if catalog and catalog[0].trgm_similarity >= 0.25 else (),
                expanded_q,
            ),
        ]

        for act, target_ids, rw_q in tool_specs:
            _, _, cand_packed = await execute_recovery_tool(
                pool,
                query=q.query,
                action=act,
                pass1_hits=p1_hits,
                catalog_matches=catalog,
                embedder=embedder,
                config=config,
                target_document_ids=target_ids,
                rewritten_query=rw_q,
            )
            r_val = span_recall_precision(list(cand_packed.spans), gold_list).recall
            if r_val > best_recall + 1e-9:
                best_recall = r_val
                best_action = act

        oracle_action_counts[best_action.value] += 1
        pass1_recalls.append(p1_recall)
        final_recalls.append(best_recall)
        clusters.append(q.doc_cluster_id)
        recovery_rows.append(
            RecoveryQueryResult(
                query_id=q.query_id,
                doc_cluster_id=q.doc_cluster_id,
                pass1_recall=p1_recall,
                final_recall=best_recall,
                retried=(best_action != ActionType.ANSWER),
                cost_usd=0.0,
            )
        )

    summary = compute_track_b_summary(recovery_rows)
    ci_final = cluster_bootstrap_ci(final_recalls, clusters, n_resamples=1000, seed=42)
    ci_delta = cluster_bootstrap_ci(
        [f - p for f, p in zip(final_recalls, pass1_recalls, strict=True)],
        clusters,
        n_resamples=1000,
        seed=42,
    )
    return {
        "arm_id": "B4_oracle_action_ceiling",
        "oracle_action_distribution": dict(oracle_action_counts),
        "summary": asdict(summary),
        "final_recall_4000_cluster_ci95": asdict(ci_final),
        "delta_recall_4000_cluster_ci95": asdict(ci_delta),
        "per_query_final_recall": [round(x, 6) for x in final_recalls],
    }


async def evaluate_policy_arm(
    pool: DBPool,
    answerable_queries: list[BenchmarkQuery],
    unanswerable_queries: list[UnanswerableQuery],
    *,
    policy: RecoveryPolicy,
    embedder: Embedder,
    generator: GeneratorLLMClient | None,
    config: PipelineConfig,
    ledger: CostLedger,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one Track B policy arm (`B0 / B1 / B2 / B3a / B3b`) across answerable + unanswerable sets."""
    recovery_rows: list[RecoveryQueryResult] = []
    action_counts: Counter[str] = Counter()
    latencies_ms: list[float] = []
    eval_statuses: list[EvalStatus] = []
    citation_valid_flags: list[bool] = []
    citation_gold_overlaps: list[float] = []
    fail_closed_count = 0
    is_unans_labels: list[bool] = []
    pred_abstain_labels: list[bool] = []
    blind_records: list[dict[str, Any]] = []
    pass1_recalls: list[float] = []
    final_recalls: list[float] = []
    clusters: list[str] = []

    for q in answerable_queries:
        gold_list = list(q.gold_spans)
        try:
            res = await run_recovery_pipeline(
                pool,
                query=q.query,
                embedder=embedder,
                policy=policy,
                generator=generator,
                config=config,
                ledger=ledger,
            )
        except Exception:
            eval_statuses.append(EvalStatus.NOT_EVALUATED)
            continue

        p1_r = span_recall_precision(list(res.pass1_packed.spans), gold_list).recall
        fin_r = span_recall_precision(list(res.final_packed.spans), gold_list).recall
        eval_statuses.append(EvalStatus.PASS if fin_r >= 0.80 else EvalStatus.FAIL)
        action_counts[res.pass1_decision.action.value] += 1
        latencies_ms.append(res.total_latency_ms)
        pass1_recalls.append(p1_r)
        final_recalls.append(fin_r)
        clusters.append(q.doc_cluster_id)

        predicted_abstain = (
            res.verified_answer.decision == ActionType.ABSTAIN
            if res.verified_answer is not None
            else res.final_decision.action == ActionType.ABSTAIN
        )
        is_unans_labels.append(False)
        pred_abstain_labels.append(predicted_abstain)

        if res.verified_answer is not None:
            citation_valid_flags.append(res.verified_answer.citation_validity)
            if res.verified_answer.fail_closed_triggered:
                fail_closed_count += 1
            chunk_span_map = {
                c.chunk_id: (c.file_path, c.start_char, c.end_char) for c in res.final_packed.chunks
            }
            if res.verified_answer.decision == ActionType.ANSWER:
                ov = _citation_gold_span_overlap(
                    [c.chunk_id for c in res.verified_answer.citations],
                    chunk_span_map,
                    gold_list,
                )
                citation_gold_overlaps.append(ov)
            blind_records.append(
                {
                    "query_id": q.query_id,
                    "arm_id": policy.name,
                    "query": q.query,
                    "decision": res.verified_answer.decision.value,
                    "answer": res.verified_answer.answer,
                    "citations": [
                        {"chunk_id": c.chunk_id, "quote": c.quote}
                        for c in res.verified_answer.citations
                    ],
                    "cost_usd": res.cost_usd,
                }
            )

        recovery_rows.append(
            RecoveryQueryResult(
                query_id=q.query_id,
                doc_cluster_id=q.doc_cluster_id,
                pass1_recall=p1_r,
                final_recall=fin_r,
                retried=res.retried,
                cost_usd=res.cost_usd,
            )
        )

    # Evaluate unanswerable queries for Abstention Precision / Recall / F1
    for uq in unanswerable_queries:
        try:
            res = await run_recovery_pipeline(
                pool,
                query=uq.query,
                embedder=embedder,
                policy=policy,
                generator=generator,
                config=config,
                ledger=ledger,
            )
        except Exception:
            eval_statuses.append(EvalStatus.NOT_EVALUATED)
            continue
        latencies_ms.append(res.total_latency_ms)
        predicted_abstain = (
            res.verified_answer.decision == ActionType.ABSTAIN
            if res.verified_answer is not None
            else res.final_decision.action == ActionType.ABSTAIN
        )
        is_unans_labels.append(True)
        pred_abstain_labels.append(predicted_abstain)

    summary = compute_track_b_summary(recovery_rows)
    coverage = summarize_eval_coverage(eval_statuses)
    ci_final = cluster_bootstrap_ci(final_recalls, clusters, n_resamples=1000, seed=42)
    ci_delta = cluster_bootstrap_ci(
        [f - p for f, p in zip(final_recalls, pass1_recalls, strict=True)],
        clusters,
        n_resamples=1000,
        seed=42,
    )
    abst_metrics = (
        asdict(abstention_prf1(is_unans_labels, pred_abstain_labels))
        if unanswerable_queries
        else None
    )

    arm_report: dict[str, Any] = {
        "arm_id": policy.name,
        "action_distribution_pass1": dict(action_counts),
        "summary": asdict(summary),
        "final_recall_4000_cluster_ci95": asdict(ci_final),
        "delta_recall_4000_cluster_ci95": asdict(ci_delta),
        "latency_ms": {
            "p50": float(np.quantile(latencies_ms, 0.50)) if latencies_ms else 0.0,
            "p95": float(np.quantile(latencies_ms, 0.95)) if latencies_ms else 0.0,
            "mean": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        },
        "abstention_metrics": abst_metrics,
        "citation_metrics": {
            "citation_validity_rate": (
                float(np.mean(citation_valid_flags)) if citation_valid_flags else None
            ),
            "fail_closed_triggered_count": fail_closed_count,
            "mean_citation_gold_span_overlap": (
                float(np.mean(citation_gold_overlaps)) if citation_gold_overlaps else None
            ),
        },
        "coverage": asdict(coverage),
        "per_query_final_recall": [round(x, 6) for x in final_recalls],
    }
    return arm_report, blind_records


def export_arm_blind_review_sheet(
    all_blind_records: list[dict[str, Any]],
    *,
    output_path: Path,
    sample_queries: int = 40,
    seed: int = 20260116,
) -> tuple[Path, Path]:
    """Export an arm-blind manual review JSONL (`Claim Support`) + separate key file.

    Assigns randomized blind labels (`Arm_A`, `Arm_B`, ...) per query so the human reviewer
    cannot tell which policy generated which answer during manual `Claim Support` grading.
    """
    by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_blind_records:
        by_qid[rec["query_id"]].append(rec)

    rng = random.Random(seed)
    qids = sorted(by_qid)
    rng.shuffle(qids)
    chosen = qids[:sample_queries]

    key_path = output_path.with_suffix(".key.json")
    blind_rows: list[str] = []
    key_map: dict[str, dict[str, str]] = {}

    for qid in chosen:
        entries = list(by_qid[qid])
        rng.shuffle(entries)
        q_key: dict[str, str] = {}
        blind_answers: list[dict[str, Any]] = []
        for idx, entry in enumerate(entries):
            label = f"Option_{chr(ord('A') + idx)}"
            q_key[label] = str(entry["arm_id"])
            blind_answers.append(
                {
                    "blind_label": label,
                    "decision": entry["decision"],
                    "answer": entry["answer"],
                    "citations": entry["citations"],
                    "manual_claim_supported": None,
                }
            )
        key_map[qid] = q_key
        blind_rows.append(
            json.dumps(
                {
                    "query_id": qid,
                    "query": entries[0]["query"],
                    "options": blind_answers,
                },
                ensure_ascii=False,
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(blind_rows) + ("\n" if blind_rows else ""), encoding="utf-8")
    key_path.write_text(json.dumps(key_map, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path, key_path


def _make_embedder(embedder_id: str, settings: Settings, allow_live_fallback: bool) -> Embedder:
    if embedder_id == "mock-hash":
        return HashMockEmbedder(embedder_id="mock-hash", dim=settings.embedding_dim)
    fallback: Embedder | None = None
    if allow_live_fallback:
        model_map = {
            "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",
            "bge-m3": "BAAI/bge-m3",
        }
        if embedder_id not in model_map:
            raise ValueError(f"Unsupported embedder for Track B: {embedder_id!r}")
        fallback = SentenceTransformerEmbedder(
            model_map[embedder_id],
            embedder_id=embedder_id,
            dim=settings.embedding_dim,
            use_fp16_on_cuda=True,
        )
    return ParquetCacheEmbedder(
        settings.cache_dir / f"{embedder_id}.parquet",
        embedder_id=embedder_id,
        dim=settings.embedding_dim,
        fallback=fallback,
        persist_misses=allow_live_fallback,
    )


async def run_track_b(
    *,
    split: SplitName,
    allow_eval: bool,
    embedder_id: str,
    per_dataset: int,
    retrieval_only: bool,
    use_mock_llm: bool,
    allow_live_embed_fallback: bool,
    unanswerable_path: Path | None,
    budget_usd: float,
    output_path: Path,
    blind_review_path: Path | None,
) -> dict[str, Any]:
    """Execute Track B (`B0 / B1 / B2 / B3a / B3b` + `B4 Oracle`) and persist structured JSON."""
    repo_root = Path(__file__).resolve().parents[1]
    frozen_digest = require_eval_clearance(split, allow_eval=allow_eval, repo_root=repo_root)

    settings = Settings()
    await apply_schema(settings.database_url)
    pool = create_pool(settings.database_url, min_size=2, max_size=8)
    await pool.open(wait=True)

    try:
        allowed_docs = load_split_docs(settings.splits_dir, split)
        all_split_queries = load_benchmark_queries(settings.data_dir / "benchmarks", allowed_docs)
        queries = stratified_sample_queries(all_split_queries, per_dataset=per_dataset)
        unans = load_unanswerable_queries(unanswerable_path) if unanswerable_path else []

        embedder = _make_embedder(embedder_id, settings, allow_live_embed_fallback)
        cfg = PipelineConfig(
            index_profile=IndexProfile.STRUCT_HDR,
            pass1_search_mode=SearchMode.DENSE,
            final_char_budget=settings.final_char_budget,
            expand_candidate_budget=settings.expand_candidate_budget,
            ef_search=settings.hnsw_ef_search,
            rrf_k=settings.rrf_k,
            run_generation=not retrieval_only,
        )

        ledger = CostLedger(budget_usd=budget_usd)
        retry_budget = RetryBudget()
        rule_cfg = RulePolicyConfig()

        router_client: RouterLLMClient | None = None
        generator: GeneratorLLMClient | None = None
        if not retrieval_only:
            if use_mock_llm:
                router_client = MockRouterClient()
                generator = MockGeneratorClient(mode="valid")
            else:
                if not settings.anthropic_api_key:
                    raise ValueError(
                        "ANTHROPIC_API_KEY is required when running Track B with live LLM. "
                        "Pass --retrieval-only or --use-mock-llm for $0 runs."
                    )
                router_client = AnthropicRouterClient(
                    api_key=settings.anthropic_api_key,
                    model=settings.anthropic_model,
                    ledger=ledger,
                    retry_budget=retry_budget,
                )
                generator = AnthropicGeneratorClient(
                    api_key=settings.anthropic_api_key,
                    model=settings.anthropic_model,
                    ledger=ledger,
                    retry_budget=retry_budget,
                )

        policies: list[RecoveryPolicy] = [
            B0NoRetryPolicy(rule_cfg),
            B1AlwaysRetryPolicy(rule_cfg),
            B2RulePolicy(rule_cfg),
        ]
        if router_client is not None:
            policies.extend(
                [
                    B3aLLMTriggerPolicy(router_client, rule_cfg),
                    B3bLLMFullPolicy(router_client),
                ]
            )

        arm_reports: list[dict[str, Any]] = []
        all_blind: list[dict[str, Any]] = []
        for pol in policies:
            rep, blind = await evaluate_policy_arm(
                pool,
                queries,
                unans,
                policy=pol,
                embedder=embedder,
                generator=generator,
                config=cfg,
                ledger=ledger,
            )
            arm_reports.append(rep)
            all_blind.extend(blind)

        oracle_report = await evaluate_b4_oracle(pool, queries, embedder=embedder, config=cfg)

        if blind_review_path is not None and all_blind:
            export_arm_blind_review_sheet(all_blind, output_path=blind_review_path)

        git_sha = _git_sha(repo_root)
        spec = EvaluatorSpec(
            track="Track B (Recovery Decision & Abstention)",
            impl_version="1.0.0",
            split=split,
            git_sha=git_sha,
            primary_model=f"{embedder_id}+{generator.model_id if generator else 'retrieval-only'}",
            threshold=0.80,
            frozen_digest=frozen_digest,
        )
        report: dict[str, Any] = {
            "track": "Track B",
            "git_sha": git_sha,
            "split": split,
            "frozen_digest": frozen_digest,
            "evaluator_spec": spec.to_dict(),
            "embedder_id": embedder_id,
            "n_answerable_queries": len(queries),
            "n_unanswerable_queries": len(unans),
            "retrieval_only": retrieval_only,
            "total_cost_usd": ledger.total_usd,
            "step_costs_usd": ledger.step_costs_usd,
            "retry_amplification_factor": retry_budget.amplification_factor,
            "arms": arm_reports,
            "b4_oracle": oracle_report,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
    finally:
        await pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Track B recovery policy evaluation (B0-B4 Oracle)."
    )
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    parser.add_argument("--allow-eval", action="store_true")
    parser.add_argument("--embedder", default="bge-m3")
    parser.add_argument("--per-dataset", type=int, default=30)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--use-mock-llm", action="store_true")
    parser.add_argument("--allow-live-embed-fallback", action="store_true")
    parser.add_argument("--unanswerable-path", type=Path, default=None)
    parser.add_argument("--budget-usd", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=Path("results/track_b_dev.json"))
    parser.add_argument("--export-blind-review", type=Path, default=None)
    args = parser.parse_args()

    report = asyncio.run(
        run_track_b(
            split=args.split,
            allow_eval=args.allow_eval,
            embedder_id=args.embedder,
            per_dataset=args.per_dataset,
            retrieval_only=args.retrieval_only,
            use_mock_llm=args.use_mock_llm,
            allow_live_embed_fallback=args.allow_live_embed_fallback,
            unanswerable_path=args.unanswerable_path,
            budget_usd=args.budget_usd,
            output_path=args.output,
            blind_review_path=args.export_blind_review,
        )
    )
    print(
        f"Saved Track B report to {args.output} (split={args.split}, cost=${report['total_cost_usd']:.4f})"
    )
    for arm in report["arms"]:
        s = arm["summary"]
        print(
            f"  {arm['arm_id']:28s} | Pass1={s['mean_pass1_recall']:.4f} -> Final={s['mean_final_recall']:.4f} "
            f"(Δ={s['mean_delta_recall']:+.4f}) | Retry={s['retry_rate']:.1%} | RegCont={s['continuous_regression_rate']:.1%}"
        )
    o = report["b4_oracle"]["summary"]
    print(
        f"  {'B4_oracle_action_ceiling':28s} | Pass1={o['mean_pass1_recall']:.4f} -> Final={o['mean_final_recall']:.4f} "
        f"(Δ={o['mean_delta_recall']:+.4f}) | Actions={report['b4_oracle']['oracle_action_distribution']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
