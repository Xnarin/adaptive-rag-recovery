"""Pluggable rerankers (`ParquetCacheReranker`, `HashMockReranker`, `Qwen3Reranker`).

Used in Track A (`A4a` Raw vs `A4b` Enriched) to diagnose when general-purpose rerankers
hurt vs recover legal clause retrieval.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq

from adaptive_rag.ingestion.embedder import text_sha256


class Reranker(Protocol):
    """Unified interface returning relevance scores in `[0.0, 1.0]` for `(query, docs)`."""

    @property
    def reranker_id(self) -> str: ...

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class HashMockReranker:
    """Zero-cost deterministic token-overlap reranker for CI and unit tests."""

    def __init__(self, reranker_id: str = "mock-reranker") -> None:
        self._reranker_id = reranker_id

    @property
    def reranker_id(self) -> str:
        return self._reranker_id

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_tokens = {
            tok.strip(".,;:!?()[]{}\"'").lower()
            for tok in query.split()
            if tok.strip(".,;:!?()[]{}\"'")
        }
        if not q_tokens:
            return [0.0 for _ in documents]

        scores: list[float] = []
        for doc in documents:
            d_tokens = {
                tok.strip(".,;:!?()[]{}\"'").lower()
                for tok in doc.split()
                if tok.strip(".,;:!?()[]{}\"'")
            }
            overlap = len(q_tokens & d_tokens)
            scores.append(overlap / len(q_tokens))
        return scores


class ParquetCacheReranker:
    """Cache-first reranker backed by Parquet keyed by `(reranker_id, query_sha256, doc_sha256)`."""

    def __init__(
        self,
        cache_path: Path,
        *,
        reranker_id: str = "qwen3-reranker-0.6b",
        fallback: Reranker | None = None,
        persist_misses: bool = False,
    ) -> None:
        self._cache_path = cache_path
        self._reranker_id = reranker_id
        self._fallback = fallback
        self._persist_misses = persist_misses
        self._store: dict[tuple[str, str], float] = {}
        if cache_path.exists():
            self._load_parquet(cache_path)

    @property
    def reranker_id(self) -> str:
        return self._reranker_id

    def _load_parquet(self, path: Path) -> None:
        table = pq.read_table(path)
        r_ids = (
            table["reranker_id"].to_pylist()
            if "reranker_id" in table.column_names
            else [self._reranker_id] * table.num_rows
        )
        q_hashes = table["query_sha256"].to_pylist()
        d_hashes = table["doc_sha256"].to_pylist()
        scores = table["score"].to_pylist()
        for rid, qh, dh, sc in zip(r_ids, q_hashes, d_hashes, scores, strict=True):
            if str(rid) != self._reranker_id:
                continue
            self._store[(str(qh), str(dh))] = float(sc)

    def save_parquet(self, path: Path | None = None) -> None:
        target = path or self._cache_path
        target.parent.mkdir(parents=True, exist_ok=True)
        rows_rid: list[str] = []
        rows_qh: list[str] = []
        rows_dh: list[str] = []
        rows_score: list[float] = []
        for (qh, dh), sc in sorted(self._store.items()):
            rows_rid.append(self._reranker_id)
            rows_qh.append(qh)
            rows_dh.append(dh)
            rows_score.append(float(sc))
        table = pa.table(
            {
                "reranker_id": pa.array(rows_rid, type=pa.string()),
                "query_sha256": pa.array(rows_qh, type=pa.string()),
                "doc_sha256": pa.array(rows_dh, type=pa.string()),
                "score": pa.array(rows_score, type=pa.float32()),
            }
        )
        pq.write_table(table, target)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        qh = text_sha256(query)
        keys = [(qh, text_sha256(doc)) for doc in documents]
        missing_idx = [i for i, k in enumerate(keys) if k not in self._store]
        if missing_idx:
            if self._fallback is None:
                raise KeyError(
                    f"Reranker cache miss for {len(missing_idx)} pairs in {self._cache_path} "
                    "and no fallback reranker configured."
                )
            missing_docs = [documents[i] for i in missing_idx]
            computed = self._fallback.score(query, missing_docs)
            for idx, sc in zip(missing_idx, computed, strict=True):
                self._store[keys[idx]] = float(sc)
            if self._persist_misses:
                self.save_parquet()
        return [self._store[k] for k in keys]


class Qwen3Reranker:
    """Lazy-loaded `Qwen/Qwen3-Reranker-0.6B` yes/no probability scorer (intended for Colab GPU)."""

    _DEFAULT_INSTRUCTION = (
        "Given a legal contract query, retrieve relevant contract clauses that answer the query."
    )

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        *,
        reranker_id: str = "qwen3-reranker-0.6b",
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 2048,
    ) -> None:
        self._model_name = model_name
        self._reranker_id = reranker_id
        self._device = device
        self._batch_size = batch_size
        self._max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._yes_id: int = -1
        self._no_id: int = -1

    @property
    def reranker_id(self) -> str:
        return self._reranker_id

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name, padding_side="left")
        dtype = torch.float16 if dev.startswith("cuda") else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(self._model_name, torch_dtype=dtype)
        self._model.to(dev)
        self._model.eval()
        self._yes_id = int(self._tokenizer.convert_tokens_to_ids("yes"))
        self._no_id = int(self._tokenizer.convert_tokens_to_ids("no"))

    def _format_pair(self, query: str, doc: str) -> str:
        return (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct "
            'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
            "<|im_start|>user\n"
            f"<Instruct>: {self._DEFAULT_INSTRUCTION}\n"
            f"<Query>: {query}\n"
            f"<Document>: {doc}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        self._load()
        import torch

        dev = next(self._model.parameters()).device
        scores: list[float] = []
        prompts = [self._format_pair(query, doc) for doc in documents]

        with torch.no_grad():
            for start in range(0, len(prompts), self._batch_size):
                batch = prompts[start : start + self._batch_size]
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                ).to(dev)
                logits = self._model(**enc).logits[:, -1, :]
                yes_logits = logits[:, self._yes_id].float()
                no_logits = logits[:, self._no_id].float()
                stacked = torch.stack([no_logits, yes_logits], dim=-1)
                probs = torch.softmax(stacked, dim=-1)[:, 1].cpu().tolist()
                scores.extend(float(p) if math.isfinite(float(p)) else 0.0 for p in probs)
        return scores
