"""Interval-Union span metrics, Recovery/Regression sensitivity, 3-tier cost, and cluster CI.

Implements every statistical & metric safeguard from docs/DESIGN.md:
- Fixes the official LegalBench-RAG overlapping-span double-counting bug (`Recall > 1.0`)
  via per-file interval union (`merge_intervals`), while retaining `naive_buggy_span_recall`
  for counterexample testing.
- Stage 1 (`Doc Hit@B`) vs Stage 2 (`Conditional Span Recall@B`).
- Track B continuous primary metric (`ΔRecall@4000`) + thresholded `Recovery Rate@τ` &
  `Regression Rate@τ` sensitivity across `τ ∈ {0.50, 0.80, 1.00}` + continuous regression rate.
- 3-tier cost reporting (`Cost per Query`, `Cost per Successful Retrieval`, `Cost per Correct Answer`).
- Document-clustered bootstrap 95% CI & two-sided paired cluster permutation test (`alpha = 0.05`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from adaptive_rag.retrieval.assembler import CharSpan, merge_intervals

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.50, 0.80, 1.00)


@dataclass(frozen=True)
class SpanScore:
    """Character-level Interval-Union retrieval metrics for one query."""

    recall: float
    precision: float
    doc_hit: bool
    overlap_chars: int
    gold_chars: int
    retrieved_chars: int


@dataclass(frozen=True)
class RecoveryQueryResult:
    """Per-query Pass-1 vs Final retrieval & cost trace for Track B evaluation."""

    query_id: str
    doc_cluster_id: str
    pass1_recall: float
    final_recall: float
    retried: bool
    cost_usd: float
    manual_correct: bool | None = None


@dataclass(frozen=True)
class ThresholdRecoveryMetrics:
    """Recovery & regression metrics at a specific success threshold `τ`."""

    threshold: float
    n_pass1_fail: int
    n_pass1_pass: int
    recovery_rate: float | None
    regression_rate: float | None
    unnecessary_retry_rate: float | None
    cost_per_successful_retrieval: float | None


@dataclass(frozen=True)
class TrackBSummary:
    """Complete Track B summary across continuous, threshold-sensitivity, and 3-tier cost axes."""

    n_queries: int
    mean_pass1_recall: float
    mean_final_recall: float
    mean_delta_recall: float
    continuous_regression_rate: float
    retry_rate: float
    cost_per_query: float
    cost_per_correct_answer_manual: float | None
    n_manual_reviewed: int
    by_threshold: tuple[ThresholdRecoveryMetrics, ...]


@dataclass(frozen=True)
class AbstentionMetrics:
    """Deterministic Precision / Recall / F1 for unanswerable query detection."""

    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class BootstrapCI:
    """Document-clustered bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    n_clusters: int
    n_resamples: int


def _group_and_merge(spans: list[CharSpan]) -> dict[str, list[tuple[int, int]]]:
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for sp in spans:
        grouped[sp.file_path].append((sp.start_char, sp.end_char))
    return {fp: merge_intervals(ivs) for fp, ivs in grouped.items()}


def _intervals_length(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in intervals)


def _intervals_overlap(
    left: list[tuple[int, int]],
    right: list[tuple[int, int]],
) -> int:
    """Exact total overlapping character count between two sorted disjoint interval lists."""
    i = 0
    j = 0
    overlap = 0
    while i < len(left) and j < len(right):
        s1, e1 = left[i]
        s2, e2 = right[j]
        lo = max(s1, s2)
        hi = min(e1, e2)
        if hi > lo:
            overlap += hi - lo
        if e1 <= e2:
            i += 1
        else:
            j += 1
    return overlap


def span_recall_precision(
    retrieved: list[CharSpan],
    gold: list[CharSpan],
) -> SpanScore:
    """Compute exact character-level Interval-Union Recall, Precision, and Stage-1 Doc Hit.

    Guarantees `0.0 <= recall <= 1.0` and `0.0 <= precision <= 1.0` even when retrieved
    or gold spans overlap heavily.
    """
    merged_ret = _group_and_merge(retrieved)
    merged_gold = _group_and_merge(gold)

    gold_chars = sum(_intervals_length(ivs) for ivs in merged_gold.values())
    ret_chars = sum(_intervals_length(ivs) for ivs in merged_ret.values())
    if gold_chars == 0:
        raise ValueError("Gold spans must contain at least one character.")

    overlap = 0
    for fp, gold_ivs in merged_gold.items():
        ret_ivs = merged_ret.get(fp)
        if ret_ivs:
            overlap += _intervals_overlap(ret_ivs, gold_ivs)

    doc_hit = bool(set(merged_ret.keys()) & set(merged_gold.keys()))
    recall = overlap / gold_chars
    precision = (overlap / ret_chars) if ret_chars > 0 else 0.0
    return SpanScore(
        recall=recall,
        precision=precision,
        doc_hit=doc_hit,
        overlap_chars=overlap,
        gold_chars=gold_chars,
        retrieved_chars=ret_chars,
    )


def naive_buggy_span_recall(
    retrieved: list[CharSpan],
    gold: list[CharSpan],
) -> float:
    """Reproduce the unmerged pairwise-sum bug from LegalBench-RAG (`run_benchmark.py`).

    When overlapping retrieved chunks both intersect the same gold span, summing pairwise
    overlaps without interval union double-counts shared characters and yields `Recall > 1.0`.
    Retained solely for `tests/test_metrics_union.py` counterexample verification.
    """
    gold_total = sum(g.length for g in gold)
    if gold_total == 0:
        raise ValueError("Gold spans must contain at least one character.")
    overlap_sum = 0
    for r in retrieved:
        for g in gold:
            if r.file_path == g.file_path:
                lo = max(r.start_char, g.start_char)
                hi = min(r.end_char, g.end_char)
                if hi > lo:
                    overlap_sum += hi - lo
    return overlap_sum / gold_total


def decompose_stage_metrics(scores: list[SpanScore]) -> dict[str, float]:
    """Decompose overall Recall into Stage 1 (`Doc Hit`) and Stage 2 (`Conditional Span Recall`)."""
    if not scores:
        raise ValueError("Cannot decompose empty score list.")
    mean_recall = float(np.mean([s.recall for s in scores]))
    mean_precision = float(np.mean([s.precision for s in scores]))
    doc_hit_rate = float(np.mean([1.0 if s.doc_hit else 0.0 for s in scores]))
    hit_scores = [s.recall for s in scores if s.doc_hit]
    cond_recall = float(np.mean(hit_scores)) if hit_scores else 0.0
    return {
        "mean_recall": mean_recall,
        "mean_precision": mean_precision,
        "stage1_doc_hit_rate": doc_hit_rate,
        "stage2_conditional_recall": cond_recall,
    }


def compute_track_b_summary(
    results: list[RecoveryQueryResult],
    *,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> TrackBSummary:
    """Compute Track B primary (`ΔRecall@4000`), threshold sensitivity, and 3-tier cost metrics."""
    if not results:
        raise ValueError("Track B results list must be non-empty.")

    n = len(results)
    mean_p1 = float(np.mean([r.pass1_recall for r in results]))
    mean_final = float(np.mean([r.final_recall for r in results]))
    mean_delta = float(np.mean([r.final_recall - r.pass1_recall for r in results]))
    cont_reg = float(
        np.mean([1.0 if r.final_recall < r.pass1_recall - 1e-12 else 0.0 for r in results])
    )
    retry_rate = float(np.mean([1.0 if r.retried else 0.0 for r in results]))
    total_cost = float(sum(r.cost_usd for r in results))
    cost_per_query = total_cost / n

    manual_rows = [r for r in results if r.manual_correct is not None]
    manual_correct_count = sum(1 for r in manual_rows if r.manual_correct)
    manual_cost = sum(r.cost_usd for r in manual_rows)
    cost_per_correct_manual = (
        (manual_cost / manual_correct_count) if manual_correct_count > 0 else None
    )

    by_threshold: list[ThresholdRecoveryMetrics] = []
    for tau in thresholds:
        p1_fail = [r for r in results if r.pass1_recall < tau - 1e-12]
        p1_pass = [r for r in results if r.pass1_recall >= tau - 1e-12]
        final_pass = [r for r in results if r.final_recall >= tau - 1e-12]

        rec_rate = (
            sum(1 for r in p1_fail if r.final_recall >= tau - 1e-12) / len(p1_fail)
            if p1_fail
            else None
        )
        reg_rate = (
            sum(1 for r in p1_pass if r.final_recall < tau - 1e-12) / len(p1_pass)
            if p1_pass
            else None
        )
        unnec_retry = sum(1 for r in p1_pass if r.retried) / len(p1_pass) if p1_pass else None
        cost_per_succ = (total_cost / len(final_pass)) if final_pass else None
        by_threshold.append(
            ThresholdRecoveryMetrics(
                threshold=tau,
                n_pass1_fail=len(p1_fail),
                n_pass1_pass=len(p1_pass),
                recovery_rate=rec_rate,
                regression_rate=reg_rate,
                unnecessary_retry_rate=unnec_retry,
                cost_per_successful_retrieval=cost_per_succ,
            )
        )

    return TrackBSummary(
        n_queries=n,
        mean_pass1_recall=mean_p1,
        mean_final_recall=mean_final,
        mean_delta_recall=mean_delta,
        continuous_regression_rate=cont_reg,
        retry_rate=retry_rate,
        cost_per_query=cost_per_query,
        cost_per_correct_answer_manual=cost_per_correct_manual,
        n_manual_reviewed=len(manual_rows),
        by_threshold=tuple(by_threshold),
    )


def abstention_prf1(
    is_unanswerable: list[bool],
    predicted_abstain: list[bool],
) -> AbstentionMetrics:
    """Compute Precision, Recall, and F1 treating `unanswerable -> ABSTAIN` as the positive class."""
    if len(is_unanswerable) != len(predicted_abstain) or not is_unanswerable:
        raise ValueError("Inputs must be non-empty lists of identical length.")
    tp = sum(1 for y, p in zip(is_unanswerable, predicted_abstain, strict=True) if y and p)
    fp = sum(1 for y, p in zip(is_unanswerable, predicted_abstain, strict=True) if (not y) and p)
    fn = sum(1 for y, p in zip(is_unanswerable, predicted_abstain, strict=True) if y and (not p))
    tn = sum(
        1 for y, p in zip(is_unanswerable, predicted_abstain, strict=True) if (not y) and (not p)
    )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return AbstentionMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def cluster_bootstrap_ci(
    values: list[float],
    cluster_ids: list[str],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Document-clustered percentile bootstrap confidence interval accounting for intra-doc correlation."""
    if len(values) != len(cluster_ids) or not values:
        raise ValueError("values and cluster_ids must be non-empty and equal length.")

    clusters: dict[str, list[float]] = defaultdict(list)
    for val, cid in zip(values, cluster_ids, strict=True):
        clusters[cid].append(float(val))

    cluster_arrays = [np.asarray(v, dtype=np.float64) for _, v in sorted(clusters.items())]
    n_clusters = len(cluster_arrays)
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        total_sum = sum(float(cluster_arrays[idx].sum()) for idx in chosen)
        total_cnt = sum(int(cluster_arrays[idx].size) for idx in chosen)
        boot_means[b] = total_sum / total_cnt

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return BootstrapCI(
        mean=float(np.mean(values)),
        ci_low=lo,
        ci_high=hi,
        n_clusters=n_clusters,
        n_resamples=n_resamples,
    )


def paired_cluster_permutation_test(
    values_a: list[float],
    values_b: list[float],
    cluster_ids: list[str],
    *,
    n_permutations: int = 5000,
    seed: int = 42,
) -> tuple[float, float]:
    """Two-sided paired cluster sign-flip permutation test on `(values_b - values_a)`.

    Returns `(observed_mean_diff, p_value)`.
    """
    if not (len(values_a) == len(values_b) == len(cluster_ids)) or not values_a:
        raise ValueError("All inputs must be non-empty and equal length.")

    cluster_diffs: dict[str, list[float]] = defaultdict(list)
    for a, b, cid in zip(values_a, values_b, cluster_ids, strict=True):
        cluster_diffs[cid].append(float(b) - float(a))

    sums = np.asarray([sum(v) for _, v in sorted(cluster_diffs.items())], dtype=np.float64)
    total_n = float(len(values_a))
    observed = float(sums.sum() / total_n)

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, sums.size))
    perm_means = (signs @ sums) / total_n
    extreme = int(np.sum(np.abs(perm_means) >= abs(observed) - 1e-12))
    p_value = (extreme + 1.0) / (n_permutations + 1.0)
    return observed, float(p_value)
