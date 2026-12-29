"""
Standalone dense neural retriever with parent-level MaxSim aggregation.

Combines `BaseTextEmbedder`, evidence-preserving `EmbeddingWindow` records, and
`PassageEmbeddingCache` to perform exact NumPy cosine similarity search over
window embeddings while returning original `ParsedChunk` objects with deterministic
tie-breaking and full provenance/window diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from utils.embedding_cache import PassageCacheResult, PassageEmbeddingCache
from utils.embedding_windows import (
    EmbeddingWindow,
    WindowConfig,
    build_embedding_windows,
)
from utils.embeddings import (
    BaseTextEmbedder,
    EmbeddingValidationError,
    FastEmbedTextEmbedder,
)
from utils.pdf_parser import ParsedChunk


@dataclass(frozen=True)
class DenseRetrievalHit:
    """Structured dense retrieval hit carrying parent provenance and winning window."""

    chunk: ParsedChunk
    score: float
    parent_index: int
    best_window_id: str
    best_window_index: int
    best_window_text: str
    best_window_token_count: int


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
    return top_k


def _validate_min_score(min_score: Optional[float]) -> Optional[float]:
    if min_score is None:
        return None
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        raise ValueError(
            f"min_score must be a finite float in [-1.0, 1.0] or None, got {min_score!r}."
        )
    val = float(min_score)
    if not math.isfinite(val) or val < -1.0 or val > 1.0:
        raise ValueError(
            f"min_score must be finite and within [-1.0, 1.0], got {min_score!r}."
        )
    return val


class DenseChunkRetriever:
    """
    Exact NumPy cosine-similarity dense retriever over windowed passage embeddings
    with parent-level MaxSim scoring and canonical `References` exclusion.
    """

    def __init__(
        self,
        chunks: Sequence[ParsedChunk],
        *,
        embedder: Optional[BaseTextEmbedder] = None,
        window_config: Optional[WindowConfig] = None,
        embedding_cache: Optional[PassageEmbeddingCache] = None,
        exclude_references: bool = True,
        batch_size: Optional[int] = None,
    ) -> None:
        t_start = time.perf_counter()

        self.embedder: BaseTextEmbedder = (
            embedder if embedder is not None else FastEmbedTextEmbedder()
        )
        self.window_config: WindowConfig = (
            window_config if window_config is not None else WindowConfig()
        )
        self.cache: PassageEmbeddingCache = (
            embedding_cache if embedding_cache is not None else PassageEmbeddingCache()
        )
        self.exclude_references: bool = bool(exclude_references)

        source_chunks: List[ParsedChunk] = list(chunks)
        self.total_parsed_chunks: int = len(source_chunks)
        if self.exclude_references:
            self.chunks: List[ParsedChunk] = [
                c for c in source_chunks if c.section != "References"
            ]
        else:
            self.chunks = source_chunks

        self.indexed_chunks: int = len(self.chunks)
        self.excluded_references_chunks: int = (
            self.total_parsed_chunks - self.indexed_chunks
        )

        dim = int(self.embedder.config.embedding_dim)
        self.windows: List[EmbeddingWindow] = []
        self.window_parent_indices: np.ndarray = np.empty((0,), dtype=np.int64)
        self.window_matrix: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._cache_result: Optional[PassageCacheResult] = None
        self.window_build_ms: float = 0.0
        self.cache_lookup_ms: float = 0.0

        if self.chunks:
            t_win = time.perf_counter()
            self.windows = build_embedding_windows(
                self.chunks, self.embedder, self.window_config
            )
            parent_idx_by_obj = {id(ch): idx for idx, ch in enumerate(self.chunks)}
            self.window_parent_indices = np.array(
                [parent_idx_by_obj[id(w.parent_chunk)] for w in self.windows],
                dtype=np.int64,
            )
            self.window_build_ms = (time.perf_counter() - t_win) * 1000.0

            t_cache = time.perf_counter()
            cache_res = self.cache.embed_texts(
                [w.text for w in self.windows],
                self.embedder,
                window_config=self.window_config,
                batch_size=batch_size,
            )
            self.cache_lookup_ms = (time.perf_counter() - t_cache) * 1000.0
            self._cache_result = cache_res
            mat = self._validate_matrix(cache_res.embeddings, len(self.windows), dim)
            self.window_matrix = np.ascontiguousarray(mat, dtype=np.float32)

        self.index_build_ms: float = (time.perf_counter() - t_start) * 1000.0

    def _validate_matrix(
        self,
        matrix: Any,
        expected_rows: int,
        dim: int,
    ) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.shape != (expected_rows, dim):
            raise EmbeddingValidationError(
                f"Indexed window matrix has shape {arr.shape}; expected ({expected_rows}, {dim})."
            )
        if expected_rows == 0:
            return arr
        if not np.isfinite(arr).all():
            raise EmbeddingValidationError("Indexed window matrix contains NaN or Inf.")
        norms = np.linalg.norm(arr, axis=1)
        tol = float(self.embedder.config.norm_tolerance)
        if np.any(norms <= 1e-12) or float(np.max(np.abs(norms - 1.0))) > tol:
            raise EmbeddingValidationError(
                "Indexed window matrix must contain L2-normalized unit vectors."
            )
        return arr

    def _validate_query_vector(self, raw_vec: Any) -> np.ndarray:
        dim = int(self.embedder.config.embedding_dim)
        tol = float(self.embedder.config.norm_tolerance)
        vec = np.asarray(raw_vec, dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != dim:
            raise EmbeddingValidationError(
                f"Query embedding has shape {vec.shape}; expected ({dim},)."
            )
        if not np.isfinite(vec).all():
            raise EmbeddingValidationError("Query embedding contains NaN or Inf.")
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12 or abs(norm - 1.0) > tol:
            raise EmbeddingValidationError(
                f"Query embedding must be L2-normalized within tolerance {tol:.1e} "
                f"(got norm={norm:.6f})."
            )
        return vec

    def retrieve_with_diagnostics(
        self,
        query: str,
        top_k: int = 6,
        *,
        use_query_instruction: Optional[bool] = None,
        min_score: Optional[float] = None,
    ) -> List[DenseRetrievalHit]:
        """
        Rank indexed parent chunks via exact window cosine similarity + parent
        MaxSim aggregation and return structured hits with winning window metadata.
        """
        k = _validate_top_k(top_k)
        threshold = _validate_min_score(min_score)

        if not isinstance(query, str):
            raise ValueError(f"Query must be a str, got {type(query).__name__}.")
        if not query.strip():
            return []
        if not self.chunks or self.window_matrix.shape[0] == 0:
            return []

        q_raw = self.embedder.embed_query(
            query, use_query_instruction=use_query_instruction
        )
        q_vec = self._validate_query_vector(q_raw)

        # Exact normalized inner product across all N_windows.
        raw_scores = self.window_matrix @ q_vec
        if not np.isfinite(raw_scores).all():
            raise EmbeddingValidationError("Cosine similarity computation produced NaN or Inf.")

        score_bound = 1.0 + max(1e-4, 3.0 * float(self.embedder.config.norm_tolerance))
        if np.any(raw_scores < -score_bound) or np.any(raw_scores > score_bound):
            raise EmbeddingValidationError(
                f"Window similarity scores fell outside expected unit dot-product range "
                f"[{ -score_bound:.6f}, {score_bound:.6f}] "
                f"(min={float(np.min(raw_scores)):.6f}, max={float(np.max(raw_scores)):.6f})."
            )

        clipped_scores = np.clip(raw_scores, -1.0, 1.0)

        # Parent-level MaxSim initialized to -inf (never 0.0) so negative scores stay intact.
        n_parents = len(self.chunks)
        parent_scores = np.full(n_parents, -np.inf, dtype=np.float64)
        best_win_pos = np.full(n_parents, -1, dtype=np.int64)

        for w_pos in range(len(self.windows)):
            p_idx = int(self.window_parent_indices[w_pos])
            w_score = float(clipped_scores[w_pos])
            cur_best = int(best_win_pos[p_idx])
            if (
                cur_best == -1
                or w_score > parent_scores[p_idx]
                or (
                    w_score == parent_scores[p_idx]
                    and self.windows[w_pos].window_index
                    < self.windows[cur_best].window_index
                )
            ):
                parent_scores[p_idx] = w_score
                best_win_pos[p_idx] = w_pos

        # Stable sort descending guarantees lower parent_index wins exact ties
        # and top_k=6 matches top_k=10[:6] strictly.
        ranked_parents = np.argsort(-parent_scores, kind="stable")

        hits: List[DenseRetrievalHit] = []
        for raw_p_idx in ranked_parents:
            p_idx = int(raw_p_idx)
            best_pos = int(best_win_pos[p_idx])
            if best_pos < 0:
                continue
            final_score = float(parent_scores[p_idx])
            if threshold is not None and final_score < threshold:
                continue
            win = self.windows[best_pos]
            hits.append(
                DenseRetrievalHit(
                    chunk=self.chunks[p_idx],
                    score=final_score,
                    parent_index=p_idx,
                    best_window_id=win.window_id,
                    best_window_index=win.window_index,
                    best_window_text=win.text,
                    best_window_token_count=win.token_count,
                )
            )
            if len(hits) >= k:
                break

        return hits

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        *,
        use_query_instruction: Optional[bool] = None,
        min_score: Optional[float] = None,
    ) -> List[Tuple[ParsedChunk, float]]:
        """
        Drop-in compatible with `HybridChunkRetriever.retrieve()`: return up to
        `top_k` `(ParsedChunk, cosine_similarity_score)` pairs sorted descending.
        """
        diag_hits = self.retrieve_with_diagnostics(
            query,
            top_k=top_k,
            use_query_instruction=use_query_instruction,
            min_score=min_score,
        )
        return [(h.chunk, h.score) for h in diag_hits]

    def get_index_stats(self) -> Dict[str, Any]:
        """Return index, cache, artifact, and memory diagnostics separate from citations."""
        cr = self._cache_result
        cache_stats = {
            "enabled": self.cache.enabled,
            "cache_dir": str(self.cache.cache_dir),
            "hits": cr.cache_hits if cr is not None else 0,
            "misses": cr.cache_misses if cr is not None else 0,
            "unique_inferred": cr.unique_inferred if cr is not None else 0,
            "duplicate_items": cr.duplicate_items if cr is not None else 0,
            "corrupted_entries": cr.corrupted_entries if cr is not None else 0,
            "inference_calls": cr.inference_calls if cr is not None else 0,
        }
        return {
            "retriever_class": "DenseChunkRetriever",
            "model_metadata": self.embedder.get_metadata(),
            "artifact_fingerprint": self.embedder.get_artifact_fingerprint(),
            "default_use_query_instruction": self.embedder.config.use_query_instruction,
            "window_config": self.window_config.to_cache_dict(),
            "exclude_references": self.exclude_references,
            "total_parsed_chunks": self.total_parsed_chunks,
            "indexed_parent_chunks": self.indexed_chunks,
            "excluded_references_chunks": self.excluded_references_chunks,
            "total_windows": len(self.windows),
            "prose_windows": sum(1 for w in self.windows if not w.is_table),
            "table_windows": sum(1 for w in self.windows if w.is_table),
            "cache_stats": cache_stats,
            "window_generation_ms": self.window_build_ms,
            "cache_lookup_ms": self.cache_lookup_ms,
            "index_build_ms": self.index_build_ms,
            "matrix_shape": list(self.window_matrix.shape),
            "matrix_dtype": str(self.window_matrix.dtype),
            "matrix_nbytes": int(self.window_matrix.nbytes),
            "matrix_c_contiguous": bool(self.window_matrix.flags["C_CONTIGUOUS"]),
            "parent_mapping_len": int(self.window_parent_indices.shape[0]),
        }
