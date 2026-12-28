"""Pluggable 1024-d embedders with Parquet cache, local CPU, Gemini MRL, and zero-cost Mock."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

EmbeddingInputType = Literal["document", "query"]
FloatArray = npt.NDArray[np.float32]


def text_sha256(text: str) -> str:
    """Compute canonical UTF-8 SHA-256 hex digest for cache keying."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(vectors: FloatArray) -> FloatArray:
    """Row-wise L2 normalization producing unit-length float32 vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / safe_norms).astype(np.float32)


class Embedder(Protocol):
    """Unified interface for all 1024-dim L2-normalized embedding backends."""

    @property
    def embedder_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(
        self,
        texts: list[str],
        *,
        input_type: EmbeddingInputType = "document",
    ) -> FloatArray: ...


class HashMockEmbedder:
    """Deterministic zero-cost embedder for unit and DB integration tests.

    Encodes token bag-of-hashes into a normalized 1024-d vector so semantically overlapping
    tokens reliably yield higher cosine similarity than unrelated texts without ML weights.
    """

    def __init__(self, embedder_id: str = "mock-hash", dim: int = 1024) -> None:
        self._embedder_id = embedder_id
        self._dim = dim

    @property
    def embedder_id(self) -> str:
        return self._embedder_id

    @property
    def dim(self) -> int:
        return self._dim

    def embed(
        self,
        texts: list[str],
        *,
        input_type: EmbeddingInputType = "document",
    ) -> FloatArray:
        _ = input_type
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = [tok.strip(".,;:!?()[]{}\"'").lower() for tok in text.split()]
            tokens = [t for t in tokens if t]
            if not tokens:
                out[row_idx, 0] = 1.0
                continue
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self._dim
                sign = 1.0 if (val >> 63) == 0 else -1.0
                out[row_idx, bucket] += sign
        return l2_normalize(out)


class ParquetCacheEmbedder:
    """Cache-first wrapper backed by a Parquet file keyed by `(embedder_id, input_type, sha256)`.

    Allows Colab GPU or batch API precomputation to populate `cache/<embedder_id>.parquet`
    and serves cache hits locally in microseconds while falling back to `fallback` on misses.
    """

    def __init__(
        self,
        cache_path: Path,
        *,
        embedder_id: str,
        dim: int = 1024,
        fallback: Embedder | None = None,
        persist_misses: bool = False,
    ) -> None:
        self._cache_path = cache_path
        self._embedder_id = embedder_id
        self._dim = dim
        self._fallback = fallback
        self._persist_misses = persist_misses
        self._store: dict[tuple[str, str], FloatArray] = {}
        if cache_path.exists():
            self._load_parquet(cache_path)

    @property
    def embedder_id(self) -> str:
        return self._embedder_id

    @property
    def dim(self) -> int:
        return self._dim

    def _load_parquet(self, path: Path) -> None:
        table = pq.read_table(path)
        hashes = table["text_sha256"].to_pylist()
        input_types = (
            table["input_type"].to_pylist()
            if "input_type" in table.column_names
            else ["document"] * len(hashes)
        )
        vectors = table["embedding"].to_pylist()
        embedder_ids = (
            table["embedder_id"].to_pylist()
            if "embedder_id" in table.column_names
            else [self._embedder_id] * len(hashes)
        )
        for emb_id, h, itype, vec in zip(embedder_ids, hashes, input_types, vectors, strict=True):
            if emb_id != self._embedder_id:
                continue
            arr = np.asarray(vec, dtype=np.float32)
            if arr.shape != (self._dim,):
                raise ValueError(
                    f"Cached vector dim mismatch for {emb_id}: expected {self._dim}, got {arr.shape}"
                )
            self._store[(str(itype), str(h))] = l2_normalize(arr)

    def save_parquet(self, path: Path | None = None) -> None:
        """Persist current in-memory cache entries to Parquet."""
        target = path or self._cache_path
        target.parent.mkdir(parents=True, exist_ok=True)
        rows_emb_id: list[str] = []
        rows_itype: list[str] = []
        rows_hash: list[str] = []
        rows_vec: list[list[float]] = []
        for (itype, h), vec in sorted(self._store.items()):
            rows_emb_id.append(self._embedder_id)
            rows_itype.append(itype)
            rows_hash.append(h)
            rows_vec.append(vec.astype(np.float32).tolist())
        table = pa.table(
            {
                "embedder_id": pa.array(rows_emb_id, type=pa.string()),
                "input_type": pa.array(rows_itype, type=pa.string()),
                "text_sha256": pa.array(rows_hash, type=pa.string()),
                "embedding": pa.array(rows_vec, type=pa.list_(pa.float32(), self._dim)),
            }
        )
        pq.write_table(table, target)

    def embed(
        self,
        texts: list[str],
        *,
        input_type: EmbeddingInputType = "document",
    ) -> FloatArray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        keys = [(input_type, text_sha256(t)) for t in texts]
        missing_indices = [i for i, k in enumerate(keys) if k not in self._store]
        if missing_indices:
            if self._fallback is None:
                raise KeyError(
                    f"Cache miss for {len(missing_indices)} texts in {self._cache_path} "
                    f"and no fallback embedder configured."
                )
            missing_texts = [texts[i] for i in missing_indices]
            computed = l2_normalize(self._fallback.embed(missing_texts, input_type=input_type))
            for idx, vec in zip(missing_indices, computed, strict=True):
                self._store[keys[idx]] = vec
            if self._persist_misses:
                self.save_parquet()

        return np.vstack([self._store[k] for k in keys]).astype(np.float32)


class GeminiAPIEmbedder:
    """Google Gemini Embedding API adapter with MRL truncation to 1024d + explicit L2 normalization.

    Supports `gemini-embedding-001` (uses `task_type=RETRIEVAL_DOCUMENT/RETRIEVAL_QUERY` and
    manual L2 normalization for dimensions < 3072) and `gemini-embedding-2`.
    Note: Gemini Free Tier terms permit Google to use submitted data to improve products —
    suitable for public LegalBench-RAG benchmarks, not private NDA production traffic.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gemini-embedding-001",
        embedder_id: str = "gemini-001",
        dim: int = 1024,
        batch_size: int = 64,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._embedder_id = embedder_id
        self._dim = dim
        self._batch_size = batch_size

    @property
    def embedder_id(self) -> str:
        return self._embedder_id

    @property
    def dim(self) -> int:
        return self._dim

    def embed(
        self,
        texts: list[str],
        *,
        input_type: EmbeddingInputType = "document",
    ) -> FloatArray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._api_key)
        task_type = "RETRIEVAL_QUERY" if input_type == "query" else "RETRIEVAL_DOCUMENT"
        all_vecs: list[list[float]] = []

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            if self._model == "gemini-embedding-001":
                resp = client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self._dim,
                    ),
                )
                for emb in resp.embeddings or []:
                    all_vecs.append(list(emb.values or []))
            else:
                # gemini-embedding-2 aggregates plain lists; wrap each entry individually.
                prefix = (
                    "task: search result | query: "
                    if input_type == "query"
                    else "title: none | text: "
                )
                for text in batch:
                    resp = client.models.embed_content(
                        model=self._model,
                        contents=f"{prefix}{text}",
                        config=types.EmbedContentConfig(output_dimensionality=self._dim),
                    )
                    if resp.embeddings:
                        all_vecs.append(list(resp.embeddings[0].values or []))

        return l2_normalize(np.asarray(all_vecs, dtype=np.float32))


class SentenceTransformerEmbedder:
    """Lazy-loaded local/Colab open-weight embedder (Qwen3-Embedding-0.6B or BAAI/bge-m3)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        *,
        embedder_id: str = "qwen3-0.6b",
        dim: int = 1024,
        device: str | None = None,
        batch_size: int = 16,
        max_seq_length: int = 1024,
        use_fp16_on_cuda: bool = True,
        show_progress_bar: bool = False,
    ) -> None:
        self._model_name = model_name
        self._embedder_id = embedder_id
        self._dim = dim
        self._device = device
        self._batch_size = batch_size
        self._max_seq_length = max_seq_length
        self._use_fp16_on_cuda = use_fp16_on_cuda
        self._show_progress_bar = show_progress_bar
        self._model: object | None = None

    @property
    def embedder_id(self) -> str:
        return self._embedder_id

    @property
    def dim(self) -> int:
        return self._dim

    def _get_model(self) -> object:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self._model_name, device=self._device)
            model.max_seq_length = self._max_seq_length
            if self._use_fp16_on_cuda and str(model.device).startswith("cuda"):
                model.half()
            self._model = model
        return self._model

    def embed(
        self,
        texts: list[str],
        *,
        input_type: EmbeddingInputType = "document",
    ) -> FloatArray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        model = self._get_model()
        kwargs: dict[str, object] = {
            "batch_size": self._batch_size,
            "normalize_embeddings": True,
            "show_progress_bar": self._show_progress_bar,
        }
        if input_type == "query" and "qwen3" in self._model_name.lower():
            kwargs["prompt_name"] = "query"
        encoded = model.encode(texts, **kwargs)  # type: ignore[attr-defined]
        arr = np.asarray(encoded, dtype=np.float32)
        if arr.shape[1] != self._dim:
            arr = arr[:, : self._dim]
        return l2_normalize(arr)
