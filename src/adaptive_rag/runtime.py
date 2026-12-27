"""Production agent runtime primitives adopted from `Xnarin/how-agents-work`.

Consolidates 5 lightweight, zero-bloat patterns across Track A, Track B, and Track C:
1. Ch.05 Error Recovery: `FailureKind` classification + single-owner retry budget (`amplification_factor`).
2. Ch.10 RAG: `StageDiagnostics` (zero-LLM-cost per-stage chunk ID tracking).
3. Ch.13 Cost Optimization: unified `CostLedger` with TTL-split cache accounting & pre-call guard.
4. Ch.14 Concurrency: `BoundedResource` (dedicated `ThreadPoolExecutor` + per-loop `Semaphore`).
5. Ch.17 Security: `wrap_untrusted_context` (randomized delimiter against indirect prompt injection).
"""

from __future__ import annotations

import asyncio
import random
import secrets
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum

TRANSIENT_BODY_CODES: frozenset[str] = frozenset(
    {
        "server_error",
        "overloaded",
        "overloaded_error",
        "request_timeout",
        "upstream_stream_failed",
        "model_request_failed",
    }
)


class FailureKind(StrEnum):
    """4-way failure taxonomy separating runtime retries from terminal/structural stops."""

    TRANSIENT = "transient"
    CORRECTABLE = "correctable"
    TERMINAL = "terminal"
    STRUCTURAL = "structural"


class ProviderCallError(RuntimeError):
    """Normalized provider/HTTP error passed into `call_with_single_owner_retry`."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body_code: str | None = None,
        is_quota: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body_code = body_code
        self.is_quota = is_quota
        self.retry_after_s = retry_after_s


class RetriesExhaustedError(RuntimeError):
    """Raised when the single-owner retry budget or wall-clock budget is exhausted."""


class BudgetExceededError(RuntimeError):
    """Raised by `CostLedger.guard()` before issuing a call that would exceed `budget_usd`."""


def classify_http_failure(
    status_code: int | None,
    *,
    body_code: str | None = None,
    is_quota: bool = False,
    unclassified_sink: list[tuple[int | None, str | None]] | None = None,
) -> FailureKind:
    """Classify provider failures without silently retrying non-retryable errors.

    Follows Ch.05 rules:
    - Quota exhaustion -> `STRUCTURAL` even on HTTP 429.
    - HTTP 200 carrying transient error body code -> `TRANSIENT`.
    - HTTP 408 / 429 / 5xx (excluding 501 Not Implemented) -> `TRANSIENT`.
    - HTTP 401 / 403 / 501 or `context_overflow` / `content_filter` -> `STRUCTURAL`.
    - Unknown codes default safely to `TERMINAL` and are recorded in `unclassified_sink`.
    """
    if is_quota:
        return FailureKind.STRUCTURAL
    if status_code == 200 and body_code in TRANSIENT_BODY_CODES:
        return FailureKind.TRANSIENT
    if status_code in (408, 429):
        return FailureKind.TRANSIENT
    if status_code is not None and 500 <= status_code < 600 and status_code != 501:
        return FailureKind.TRANSIENT
    if status_code in (401, 403, 501) or body_code in ("context_overflow", "content_filter"):
        return FailureKind.STRUCTURAL
    if unclassified_sink is not None:
        unclassified_sink.append((status_code, body_code))
    return FailureKind.TERMINAL


@dataclass
class RetryBudget:
    """Single-owner retry budget preventing SDK x loop retry amplification."""

    max_attempts: int = 4
    max_wall_s: float = 30.0
    base_delay_s: float = 0.5
    max_delay_s: float = 15.0
    logical_calls: int = 0
    http_attempts: int = 0
    unclassified_errors: list[tuple[int | None, str | None]] = field(default_factory=list)

    @property
    def amplification_factor(self) -> float:
        if self.logical_calls == 0:
            return 1.0
        return self.http_attempts / self.logical_calls


async def call_with_single_owner_retry[T](
    fn: Callable[[], Awaitable[T]],
    budget: RetryBudget,
    *,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Execute an async provider call under a single retry owner (SDK retries must be 0)."""
    budget.logical_calls += 1
    waited = 0.0
    last_exc: Exception | None = None

    for attempt in range(budget.max_attempts):
        budget.http_attempts += 1
        try:
            return await fn()
        except ProviderCallError as exc:
            last_exc = exc
            kind = classify_http_failure(
                exc.status_code,
                body_code=exc.body_code,
                is_quota=exc.is_quota,
                unclassified_sink=budget.unclassified_errors,
            )
            if kind is not FailureKind.TRANSIENT:
                raise
            if attempt == budget.max_attempts - 1:
                break
            delay = (
                exc.retry_after_s
                if exc.retry_after_s is not None
                else min(budget.max_delay_s, budget.base_delay_s * (2**attempt))
                + random.uniform(0.0, 0.25)
            )
            if delay > 60.0 or waited + delay > budget.max_wall_s:
                raise RetriesExhaustedError(
                    f"Retry delay {delay:.2f}s would exceed wall budget ({budget.max_wall_s}s)"
                ) from exc
            waited += delay
            await sleep_fn(delay)

    raise RetriesExhaustedError(
        f"Exhausted {budget.max_attempts} attempts for provider call"
    ) from last_exc


@dataclass(frozen=True)
class ModelPrice:
    """Per-1M-token USD pricing table (explicit cache buckets prevent double billing)."""

    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float
    cache_write_5m_per_mtok: float
    cache_write_1h_per_mtok: float


# Standard list prices (USD per 1M tokens). Checked against official Anthropic / Google pages.
# Always pass explicit overrides if pricing changes; unknown models raise ValueError (fail-fast).
DEFAULT_MODEL_PRICING: dict[str, ModelPrice] = {
    "claude-haiku-5-5": ModelPrice(
        input_per_mtok=0.10,
        output_per_mtok=0.50,
        cache_read_per_mtok=0.01,
        cache_write_5m_per_mtok=0.125,
        cache_write_1h_per_mtok=0.20,
    ),
    "claude-haiku-4-5": ModelPrice(
        input_per_mtok=1.00,
        output_per_mtok=5.00,
        cache_read_per_mtok=0.10,
        cache_write_5m_per_mtok=1.25,
        cache_write_1h_per_mtok=2.00,
    ),
    "gemini-embedding-001-free": ModelPrice(
        input_per_mtok=0.0,
        output_per_mtok=0.0,
        cache_read_per_mtok=0.0,
        cache_write_5m_per_mtok=0.0,
        cache_write_1h_per_mtok=0.0,
    ),
    "mock-llm": ModelPrice(
        input_per_mtok=0.0,
        output_per_mtok=0.0,
        cache_read_per_mtok=0.0,
        cache_write_5m_per_mtok=0.0,
        cache_write_1h_per_mtok=0.0,
    ),
}


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token usage supporting Anthropic TTL-split cache accounting."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_write_total_tokens: int = 0


@dataclass
class CostLedger:
    """Single unified cost ledger across router, rewrite, generator, embedding, and retries.

    Enforces Ch.13 lessons:
    - Fail-fast `ValueError` when pricing metadata is missing (never silently record `$0`).
    - Langfuse-style TTL-split remainder calculation (no double counting of cache writes).
    - Pre-call `guard(est_next_usd)` prevents an oversized final call from blowing the budget.
    """

    budget_usd: float = 5.0
    pricing: dict[str, ModelPrice] = field(default_factory=lambda: dict(DEFAULT_MODEL_PRICING))
    step_costs_usd: dict[str, float] = field(default_factory=dict)
    step_calls: dict[str, int] = field(default_factory=dict)
    total_usd: float = 0.0

    def compute_cost(self, model_id: str, usage: TokenUsage) -> float:
        if model_id not in self.pricing:
            raise ValueError(
                f"Missing pricing metadata for model {model_id!r}. "
                "Register explicit ModelPrice instead of defaulting silently to $0."
            )
        p = self.pricing[model_id]
        w5 = usage.cache_write_5m_tokens
        w1h = usage.cache_write_1h_tokens
        remainder = max(usage.cache_write_total_tokens - w5 - w1h, 0)
        usd = (
            usage.input_tokens * p.input_per_mtok
            + usage.output_tokens * p.output_per_mtok
            + usage.cache_read_tokens * p.cache_read_per_mtok
            + w5 * p.cache_write_5m_per_mtok
            + w1h * p.cache_write_1h_per_mtok
            + remainder * p.cache_write_5m_per_mtok
        ) / 1_000_000.0
        return float(usd)

    def guard(self, estimated_next_usd: float) -> None:
        """Fail fast BEFORE issuing a call that would exceed `budget_usd`."""
        if estimated_next_usd < 0.0:
            raise ValueError("estimated_next_usd must be non-negative")
        if self.total_usd + estimated_next_usd > self.budget_usd + 1e-12:
            raise BudgetExceededError(
                f"Pre-call guard tripped: current=${self.total_usd:.6f} + "
                f"est=${estimated_next_usd:.6f} > budget=${self.budget_usd:.6f}"
            )

    def record(self, step: str, model_id: str, usage: TokenUsage) -> float:
        cost = self.compute_cost(model_id, usage)
        self.step_costs_usd[step] = self.step_costs_usd.get(step, 0.0) + cost
        self.step_calls[step] = self.step_calls.get(step, 0) + 1
        self.total_usd += cost
        return cost


@dataclass
class StageDiagnostics:
    """Zero-LLM-cost stage-by-stage retrieval diagnostics (LightRAG pattern from Ch.10).

    Records only chunk IDs and timing per stage (never stores full raw PII text in logs).
    """

    stage_chunk_ids: dict[str, list[int]] = field(default_factory=dict)
    stage_latency_ms: dict[str, float] = field(default_factory=dict)
    arm_ok: dict[str, bool] = field(default_factory=dict)
    llm_calls: int = 0

    def log_stage(
        self,
        stage: str,
        chunk_ids: list[int],
        *,
        latency_ms: float | None = None,
    ) -> None:
        self.stage_chunk_ids[stage] = list(chunk_ids)
        if latency_ms is not None:
            self.stage_latency_ms[stage] = round(latency_ms, 3)

    def dropped_between(self, before_stage: str, after_stage: str) -> list[int]:
        """Return chunk IDs present in `before_stage` that disappeared in `after_stage`."""
        before = self.stage_chunk_ids.get(before_stage, [])
        after_set = set(self.stage_chunk_ids.get(after_stage, []))
        return [cid for cid in before if cid not in after_set]


class BoundedResource:
    """Dedicated bounded `ThreadPoolExecutor` + matching per-loop `asyncio.Semaphore` (Ch.14).

    Isolates CPU-bound or blocking SDK calls (e.g., local single-query CPU embedding) from the
    default asyncio executor so they cannot starve unrelated FastAPI handlers.
    """

    def __init__(self, name: str, limit: int) -> None:
        if limit < 1:
            raise ValueError("BoundedResource limit must be >= 1")
        self._name = name
        self._limit = limit
        self._pool = ThreadPoolExecutor(max_workers=limit, thread_name_prefix=name)
        self._sems: dict[int, asyncio.Semaphore] = {}

    @property
    def limit(self) -> int:
        return self._limit

    def _semaphore_for_loop(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        sem = self._sems.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(self._limit)
            self._sems[loop_id] = sem
        return loop, sem

    async def run[T](self, fn: Callable[..., T], *args: object) -> tuple[T, float, float]:
        """Run blocking `fn(*args)` under bounded concurrency.

        Returns `(result, queue_wait_ms, exec_ms)` for direct Track C bottleneck observability.
        """
        loop, sem = self._semaphore_for_loop()
        t_submit = time.perf_counter()
        async with sem:
            t_start = time.perf_counter()
            result = await loop.run_in_executor(self._pool, fn, *args)
            t_end = time.perf_counter()
        queue_wait_ms = (t_start - t_submit) * 1000.0
        exec_ms = (t_end - t_start) * 1000.0
        return result, queue_wait_ms, exec_ms

    def close(self, *, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)


def wrap_untrusted_context(text: str, *, source: str) -> str:
    """Wrap retrieved external contract excerpts in a randomized XML-like delimiter (Ch.17).

    Prevents contract text from escaping static tags (`</context>`) via indirect prompt injection,
    while preserving the verbatim `text` inside unchanged for downstream citation checks.
    """
    tag = f"untrusted_excerpt_{secrets.token_hex(4)}"
    return f"<{tag} source={source!r}>\n{text}\n</{tag}>"
