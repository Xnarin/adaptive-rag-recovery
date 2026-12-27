"""Tests for Interval-Union span metrics, official bug counterexample, Track B recovery, and Cluster CI."""

from __future__ import annotations

import pytest

from adaptive_rag.retrieval.assembler import CharSpan
from eval.metrics import (
    RecoveryQueryResult,
    abstention_prf1,
    cluster_bootstrap_ci,
    compute_track_b_summary,
    decompose_stage_metrics,
    naive_buggy_span_recall,
    paired_cluster_permutation_test,
    span_recall_precision,
)


def test_official_overlapping_span_bug_counterexample_and_interval_union_fix() -> None:
    """Minimal counterexample proving unmerged pairwise summation yields Recall > 1.0,
    while Interval-Union enforces 0.0 <= Recall, Precision <= 1.0.
    """
    gold = [CharSpan("cuad/contract_a.txt", 100, 200)]  # 100 chars
    # Two overlapping retrieved chunks both covering the exact same gold characters [100, 200).
    retrieved = [
        CharSpan("cuad/contract_a.txt", 80, 210),
        CharSpan("cuad/contract_a.txt", 90, 220),
    ]

    buggy_recall = naive_buggy_span_recall(retrieved, gold)
    assert buggy_recall == pytest.approx(2.0)
    assert buggy_recall > 1.0

    fixed = span_recall_precision(retrieved, gold)
    assert fixed.recall == pytest.approx(1.0)
    assert 0.0 <= fixed.recall <= 1.0
    assert 0.0 <= fixed.precision <= 1.0
    assert fixed.overlap_chars == 100
    assert fixed.retrieved_chars == 140  # merged [80, 220)
    assert fixed.precision == pytest.approx(100 / 140)
    assert fixed.doc_hit is True


def test_stage1_and_stage2_decomposition() -> None:
    s1 = span_recall_precision(
        retrieved=[CharSpan("cuad/wrong.txt", 0, 500)],
        gold=[CharSpan("cuad/right.txt", 100, 200)],
    )
    s2 = span_recall_precision(
        retrieved=[CharSpan("cuad/right.txt", 100, 150)],
        gold=[CharSpan("cuad/right.txt", 100, 200)],
    )
    assert s1.doc_hit is False
    assert s2.doc_hit is True

    decomp = decompose_stage_metrics([s1, s2])
    assert decomp["stage1_doc_hit_rate"] == pytest.approx(0.5)
    assert decomp["stage2_conditional_recall"] == pytest.approx(0.5)
    assert decomp["mean_recall"] == pytest.approx(0.25)


def test_track_b_delta_recall_threshold_sensitivity_and_3tier_cost() -> None:
    """Verify primary ΔRecall@4000, Recovery/Regression@τ across τ ∈ {0.5, 0.8, 1.0}, and 3-tier cost."""
    rows = [
        # Q1: Pass1 0.0 -> 0.6 (recovers at 0.5, fails at 0.8 & 1.0)
        RecoveryQueryResult("q1", "doc1", 0.0, 0.6, True, 0.002, manual_correct=False),
        # Q2: Pass1 0.3 -> 0.85 (recovers at 0.5 & 0.8, fails at 1.0)
        RecoveryQueryResult("q2", "doc1", 0.3, 0.85, True, 0.002, manual_correct=True),
        # Q3: Pass1 0.85 -> 1.0 (already passed 0.5 & 0.8 -> unnecessary retry; recovers at 1.0)
        RecoveryQueryResult("q3", "doc2", 0.85, 1.0, True, 0.002, manual_correct=True),
        # Q4: Pass1 1.0 -> 0.7 (regressed below 0.8 & 1.0 and continuous regression!)
        RecoveryQueryResult("q4", "doc2", 1.0, 0.7, True, 0.002, manual_correct=None),
    ]
    summary = compute_track_b_summary(rows)

    assert summary.n_queries == 4
    assert summary.mean_delta_recall == pytest.approx((0.6 + 0.55 + 0.15 - 0.3) / 4)
    assert summary.continuous_regression_rate == pytest.approx(0.25)
    assert summary.cost_per_query == pytest.approx(0.002)
    # Manual sample has 3 items (total manual cost 0.006) with 2 correct -> 0.003 per correct answer.
    assert summary.n_manual_reviewed == 3
    assert summary.cost_per_correct_answer_manual == pytest.approx(0.003)

    by_tau = {m.threshold: m for m in summary.by_threshold}
    assert set(by_tau.keys()) == {0.50, 0.80, 1.00}

    # At tau=0.80: pass1_fail = {q1, q2}, q2 recovers -> 1/2 = 0.5; pass1_pass = {q3, q4}, q4 regresses -> 1/2 = 0.5
    m80 = by_tau[0.80]
    assert m80.recovery_rate == pytest.approx(0.5)
    assert m80.regression_rate == pytest.approx(0.5)
    assert m80.unnecessary_retry_rate == pytest.approx(1.0)
    # Final successes at 0.80 = {q2, q3} (2 queries), total cost = 0.008 -> 0.004
    assert m80.cost_per_successful_retrieval == pytest.approx(0.004)

    # At tau=0.50: pass1_fail = {q1, q2}, both >= 0.5 -> recovery 1.0; pass1_pass = {q3, q4}, both >= 0.5 -> reg 0.0
    m50 = by_tau[0.50]
    assert m50.recovery_rate == pytest.approx(1.0)
    assert m50.regression_rate == pytest.approx(0.0)


def test_abstention_prf1() -> None:
    metrics = abstention_prf1(
        is_unanswerable=[True, True, False, False],
        predicted_abstain=[True, False, True, False],
    )
    assert (metrics.tp, metrics.fp, metrics.fn, metrics.tn) == (1, 1, 1, 1)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1 == pytest.approx(0.5)


def test_cluster_bootstrap_and_paired_permutation() -> None:
    # 12 distinct document clusters where system B beats system A on every cluster.
    clusters = [f"doc_{i}" for i in range(12) for _ in range(3)]
    vals_a = [0.20 + (i % 3) * 0.02 for i in range(36)]
    vals_b = [v + 0.35 for v in vals_a]

    ci = cluster_bootstrap_ci(vals_b, clusters, n_resamples=500, seed=7)
    assert ci.n_clusters == 12
    assert ci.ci_low <= ci.mean <= ci.ci_high

    diff, p_val = paired_cluster_permutation_test(
        vals_a, vals_b, clusters, n_permutations=1000, seed=7
    )
    assert diff == pytest.approx(0.35)
    assert p_val < 0.01
