"""Frozen EvaluatorSpec fingerprinting & NOT_EVALUATED coverage isolation (from how-agents-work Ch.11).

Prevents two silent evaluation bugs:
1. Comparing results produced by different models, prompts, thresholds, or code revisions.
2. Folding infrastructure outages (`5xx`, timeouts, trace drops) into quality `0.0` (`FAIL`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum


class EvalStatus(StrEnum):
    """Distinct evaluation outcome separating quality failures from infrastructure gaps."""

    PASS = "pass"
    FAIL = "fail"
    NOT_EVALUATED = "not_evaluated"
    SKIPPED_INTERNAL = "skipped_internal"


@dataclass(frozen=True)
class EvaluatorSpec:
    """Immutable snapshot of evaluator configuration stamped onto every `results/*.json` artifact."""

    track: str
    impl_version: str
    split: str
    git_sha: str
    primary_model: str
    threshold: float | None = None
    prompt_sha256: str | None = None
    frozen_digest: str | None = None

    def fingerprint(self) -> str:
        """Deterministic 16-hex-char fingerprint; mismatched specs must not be compared."""
        canonical = json.dumps(asdict(self), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["fingerprint"] = self.fingerprint()
        return data


@dataclass(frozen=True)
class CoverageSummary:
    """Separates evaluation coverage from pass rate so provider outages never look like regressions."""

    total: int
    evaluated: int
    passed: int
    failed: int
    not_evaluated: int
    skipped_internal: int
    coverage_rate: float
    not_evaluated_rate: float
    pass_rate_on_evaluated: float | None
    coverage_ok: bool


def summarize_eval_coverage(
    statuses: list[EvalStatus],
    *,
    max_not_eval_ratio: float = 0.05,
) -> CoverageSummary:
    """Compute pass rate strictly over evaluated items and flag coverage degradation."""
    if not statuses:
        raise ValueError("statuses must be non-empty")

    total = len(statuses)
    passed = sum(1 for s in statuses if s is EvalStatus.PASS)
    failed = sum(1 for s in statuses if s is EvalStatus.FAIL)
    not_eval = sum(1 for s in statuses if s is EvalStatus.NOT_EVALUATED)
    skipped = sum(1 for s in statuses if s is EvalStatus.SKIPPED_INTERNAL)
    evaluated = passed + failed

    not_eval_rate = not_eval / total
    coverage_rate = evaluated / total
    pass_rate = (passed / evaluated) if evaluated > 0 else None
    return CoverageSummary(
        total=total,
        evaluated=evaluated,
        passed=passed,
        failed=failed,
        not_evaluated=not_eval,
        skipped_internal=skipped,
        coverage_rate=coverage_rate,
        not_evaluated_rate=not_eval_rate,
        pass_rate_on_evaluated=pass_rate,
        coverage_ok=(not_eval_rate <= max_not_eval_ratio + 1e-12),
    )


def assert_compatible_specs(base: EvaluatorSpec, candidate: EvaluatorSpec) -> None:
    """Fail fast when comparing two artifacts built under incompatible evaluator specs."""
    if (
        base.track != candidate.track
        or base.split != candidate.split
        or base.impl_version != candidate.impl_version
        or base.threshold != candidate.threshold
    ):
        raise ValueError(
            "Incompatible EvaluatorSpec comparison: "
            f"base=({base.track}, {base.split}, v={base.impl_version}, tau={base.threshold}) vs "
            f"candidate=({candidate.track}, {candidate.split}, v={candidate.impl_version}, tau={candidate.threshold})"
        )
