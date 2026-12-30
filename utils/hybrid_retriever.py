"""
Hybrid lexical-dense retrieval via Weighted Reciprocal Rank Fusion (RRF).

Combines three independent ranking signals over the same canonical non-References
parent chunk corpus:
  1. Sparse lexical BM25 (`HybridChunkRetriever.retrieve_bm25`, positive matches `> 0.0`)
  2. Sparse lexical TF-IDF (`HybridChunkRetriever.retrieve_tfidf`, positive matches `> 0.0`)
  3. Dense neural retrieval (`DenseChunkRetriever` using BGE + parent-level MaxSim)

Fuses candidate unions strictly by 1-based reciprocal rank rather than raw
incomparable scores:

    score(parent) = sum(weight_i / (rrf_constant + rank_i(parent)))

Note on signal mass balance:
    Under default equal per-signal weights (`bm25_weight=1.0`, `tfidf_weight=1.0`,
    `dense_weight=1.0`), the two lexical signals together carry 2/3 of the
    maximum possible RRF mass (`2 / (k + 1)`) whereas the single dense signal
    carries 1/3 (`1 / (k + 1)`). Weights are exposed explicitly for controlled
    Milestone 5D.2 ablation studies. RRF scores are uncalibrated ranking signals,
    not relevance probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from agents.research_query_skill import HybridChunkRetriever
from utils.pdf_parser import ParsedChunk

if TYPE_CHECKING:
    from utils.dense_retriever import DenseChunkRetriever
    from utils.embedding_cache import PassageEmbeddingCache
    from utils.embedding_windows import WindowConfig
    from utils.embeddings import BaseTextEmbedder


DEFAULT_RRF_CONSTANT = 60.0
DEFAULT_CANDIDATE_DEPTH = 30
DEFAULT_BM25_WEIGHT = 1.0
DEFAULT_TFIDF_WEIGHT = 1.0
DEFAULT_DENSE_WEIGHT = 1.0


@dataclass(frozen=True)
class HybridRetrievalHit:
    """Structured hybrid RRF retrieval hit with per-signal ranks, contributions, and window info."""

    chunk: ParsedChunk
    score: float
    parent_index: int
    bm25_rank: Optional[int]
    tfidf_rank: Optional[int]
    dense_rank: Optional[int]
    bm25_rrf: float
    tfidf_rrf: float
    dense_rrf: float
    bm25_score: Optional[float]
    tfidf_score: Optional[float]
    dense_score: Optional[float]
    best_window_id: Optional[str]
    best_window_index: Optional[int]
    best_window_text: Optional[str]
    best_window_token_count: Optional[int]


def _validate_weight(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}.")
    return val


def _validate_rrf_constant(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"rrf_constant must be a finite positive number, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"rrf_constant must be finite and > 0.0, got {value!r}.")
    return val


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


class LexicalDenseHybridRetriever:
    """
    Reusable hybrid retriever fusing independent BM25, TF-IDF, and dense MaxSim
    rankings via deterministic Weighted Reciprocal Rank Fusion (RRF).

    Notes on lexical gating and candidate depth:
    - Lexical rankers (`retrieve_bm25` / `retrieve_tfidf`) exclude only non-positive
      matches (`score <= 0.0`) and do NOT enforce `HybridChunkRetriever`'s
      `min_overlap` / `min_tfidf=0.04` hard gate, so weak partial lexical matches
      remain eligible while valid dense-only candidates are never removed.
    - Query-time `top_k` must satisfy `1 <= top_k <= candidate_depth`; calling
      with `top_k > candidate_depth` raises `ValueError` to keep the candidate
      pool fixed and guarantee `top_k=6 == top_k=10[:6]` prefix consistency.
    - When `dense_weight == 0.0`, dense retrieval is completely skipped so ONNX
      Runtime remains uninitialized and optional neural packages stay unused.
    """

    def __init__(
        self,
        chunks: Sequence[ParsedChunk],
        *,
        bm25_weight: float = DEFAULT_BM25_WEIGHT,
        tfidf_weight: float = DEFAULT_TFIDF_WEIGHT,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
        rrf_constant: float = DEFAULT_RRF_CONSTANT,
        candidate_depth: int = DEFAULT_CANDIDATE_DEPTH,
        exclude_references: bool = True,
        use_query_instruction: bool = True,
        lexical_retriever: Optional[HybridChunkRetriever] = None,
        dense_retriever: Optional[DenseChunkRetriever] = None,
        embedder: Optional[BaseTextEmbedder] = None,
        window_config: Optional[WindowConfig] = None,
        embedding_cache: Optional[PassageEmbeddingCache] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        t_start = time.perf_counter()

        self.bm25_weight: float = _validate_weight("bm25_weight", bm25_weight)
        self.tfidf_weight: float = _validate_weight("tfidf_weight", tfidf_weight)
        self.dense_weight: float = _validate_weight("dense_weight", dense_weight)
        if (self.bm25_weight + self.tfidf_weight + self.dense_weight) <= 0.0:
            raise ValueError(
                "At least one signal weight (bm25_weight, tfidf_weight, dense_weight) must be > 0.0."
            )
        self.rrf_constant: float = _validate_rrf_constant(rrf_constant)
        self.candidate_depth: int = _validate_positive_int("candidate_depth", candidate_depth)
        self.exclude_references: bool = bool(exclude_references)
        self.use_query_instruction: bool = bool(use_query_instruction)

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
        self._parent_index_by_id: Dict[int, int] = {
            id(ch): idx for idx, ch in enumerate(self.chunks)
        }

        self.lexical_retriever: Optional[HybridChunkRetriever] = None
        self.dense_retriever: Optional[Any] = None
        self.lexical_index_build_ms: float = 0.0
        self.dense_index_build_ms: float = 0.0

        use_lexical = (self.bm25_weight > 0.0) or (self.tfidf_weight > 0.0)
        if lexical_retriever is not None:
            self._validate_injected_corpus(lexical_retriever, "lexical_retriever")
            self.lexical_retriever = lexical_retriever
        elif use_lexical and self.chunks:
            t_lex = time.perf_counter()
            self.lexical_retriever = HybridChunkRetriever(
                self.chunks, exclude_references=False
            )
            self.lexical_index_build_ms = (time.perf_counter() - t_lex) * 1000.0

        if dense_retriever is not None:
            self._validate_injected_corpus(dense_retriever, "dense_retriever")
            self.dense_retriever = dense_retriever
        elif self.dense_weight > 0.0 and self.chunks:
            t_den = time.perf_counter()
            from utils.dense_retriever import DenseChunkRetriever

            self.dense_retriever = DenseChunkRetriever(
                self.chunks,
                embedder=embedder,
                window_config=window_config,
                embedding_cache=embedding_cache,
                exclude_references=False,
                batch_size=batch_size,
            )
            self.dense_index_build_ms = (time.perf_counter() - t_den) * 1000.0

        self.index_build_ms: float = (time.perf_counter() - t_start) * 1000.0

    def _validate_injected_corpus(self, sub_retriever: Any, label: str) -> None:
        sub_chunks = getattr(sub_retriever, "chunks", None)
        if sub_chunks is None:
            raise ValueError(f"Injected {label} must expose a `.chunks` sequence.")
        for ch in sub_chunks:
            if id(ch) not in self._parent_index_by_id:
                raise ValueError(
                    f"Injected {label} contains chunk {getattr(ch, 'chunk_id', '<unknown>')!r} "
                    f"that is missing from canonical `self.chunks`."
                )

    def _resolve_parent_index(self, chunk: ParsedChunk, source_label: str) -> int:
        idx = self._parent_index_by_id.get(id(chunk))
        if idx is None:
            raise ValueError(
                f"{source_label} returned chunk {getattr(chunk, 'chunk_id', '<unknown>')!r} "
                f"outside canonical `self.chunks`."
            )
        return idx

    def _collect_signal_candidates(
        self,
        query: str,
        eff_depth: int,
        eff_use_query_instruction: bool,
    ) -> Tuple[
        List[Tuple[int, float]],
        List[Tuple[int, float]],
        List[Tuple[int, Any]],
    ]:
        """
        Fetch independent top-`eff_depth` candidates from each active signal,
        skipping any signal whose weight is 0.0.
        """
        bm25_cands: List[Tuple[int, float]] = []
        tfidf_cands: List[Tuple[int, float]] = []
        dense_cands: List[Tuple[int, Any]] = []

        if self.bm25_weight > 0.0 and self.lexical_retriever is not None:
            for ch, sc in self.lexical_retriever.retrieve_bm25(query, top_k=eff_depth):
                if float(sc) > 0.0:
                    bm25_cands.append((self._resolve_parent_index(ch, "bm25"), float(sc)))

        if self.tfidf_weight > 0.0 and self.lexical_retriever is not None:
            for ch, sc in self.lexical_retriever.retrieve_tfidf(query, top_k=eff_depth):
                if float(sc) > 0.0:
                    tfidf_cands.append((self._resolve_parent_index(ch, "tfidf"), float(sc)))

        if self.dense_weight > 0.0 and self.dense_retriever is not None:
            diag_hits = self.dense_retriever.retrieve_with_diagnostics(
                query,
                top_k=eff_depth,
                use_query_instruction=eff_use_query_instruction,
            )
            for dh in diag_hits:
                p_idx = self._resolve_parent_index(dh.chunk, "dense")
                dense_cands.append((p_idx, dh))

        return bm25_cands, tfidf_cands, dense_cands

    def _fuse_weighted_rrf(
        self,
        bm25_cands: Sequence[Tuple[int, float]],
        tfidf_cands: Sequence[Tuple[int, float]],
        dense_cands: Sequence[Tuple[int, Any]],
    ) -> List[HybridRetrievalHit]:
        """
        Aggregate candidate signals into unique parent `HybridRetrievalHit` items
        using Weighted Reciprocal Rank Fusion and sort deterministically.
        """
        acc: Dict[int, Dict[str, Any]] = {}

        def _entry(p_idx: int) -> Dict[str, Any]:
            rec = acc.get(p_idx)
            if rec is None:
                rec = {
                    "bm25_rank": None,
                    "tfidf_rank": None,
                    "dense_rank": None,
                    "bm25_rrf": 0.0,
                    "tfidf_rrf": 0.0,
                    "dense_rrf": 0.0,
                    "bm25_score": None,
                    "tfidf_score": None,
                    "dense_score": None,
                    "best_window_id": None,
                    "best_window_index": None,
                    "best_window_text": None,
                    "best_window_token_count": None,
                }
                acc[p_idx] = rec
            return rec

        for rank, (p_idx, raw_score) in enumerate(bm25_cands, start=1):
            rec = _entry(p_idx)
            if rec["bm25_rank"] is None:
                rec["bm25_rank"] = rank
                rec["bm25_score"] = float(raw_score)
                rec["bm25_rrf"] = self.bm25_weight / (self.rrf_constant + float(rank))

        for rank, (p_idx, raw_score) in enumerate(tfidf_cands, start=1):
            rec = _entry(p_idx)
            if rec["tfidf_rank"] is None:
                rec["tfidf_rank"] = rank
                rec["tfidf_score"] = float(raw_score)
                rec["tfidf_rrf"] = self.tfidf_weight / (self.rrf_constant + float(rank))

        for rank, (p_idx, dh) in enumerate(dense_cands, start=1):
            rec = _entry(p_idx)
            if rec["dense_rank"] is None:
                rec["dense_rank"] = rank
                rec["dense_score"] = float(dh.score)
                rec["dense_rrf"] = self.dense_weight / (self.rrf_constant + float(rank))
                rec["best_window_id"] = dh.best_window_id
                rec["best_window_index"] = dh.best_window_index
                rec["best_window_text"] = dh.best_window_text
                rec["best_window_token_count"] = dh.best_window_token_count

        fused: List[HybridRetrievalHit] = []
        for p_idx, rec in acc.items():
            total_rrf = float(rec["bm25_rrf"] + rec["tfidf_rrf"] + rec["dense_rrf"])
            fused.append(
                HybridRetrievalHit(
                    chunk=self.chunks[p_idx],
                    score=total_rrf,
                    parent_index=p_idx,
                    bm25_rank=rec["bm25_rank"],
                    tfidf_rank=rec["tfidf_rank"],
                    dense_rank=rec["dense_rank"],
                    bm25_rrf=float(rec["bm25_rrf"]),
                    tfidf_rrf=float(rec["tfidf_rrf"]),
                    dense_rrf=float(rec["dense_rrf"]),
                    bm25_score=rec["bm25_score"],
                    tfidf_score=rec["tfidf_score"],
                    dense_score=rec["dense_score"],
                    best_window_id=rec["best_window_id"],
                    best_window_index=rec["best_window_index"],
                    best_window_text=rec["best_window_text"],
                    best_window_token_count=rec["best_window_token_count"],
                )
            )

        # Deterministic descending RRF score, tie-broken by canonical parent_index.
        fused.sort(key=lambda hit: (-hit.score, hit.parent_index))
        return fused

    def retrieve_candidate_pool(
        self,
        query: str,
        *,
        use_query_instruction: Optional[bool] = None,
    ) -> List[HybridRetrievalHit]:
        """
        Return the complete Weighted RRF-sorted union of active signal candidates
        prior to top-k truncation (up to `len(active_signals) * candidate_depth`).
        Returns `[]` immediately on empty/whitespace queries or empty corpora
        without triggering lazy neural model initialization.
        """
        if not isinstance(query, str):
            raise ValueError(f"Query must be a str, got {type(query).__name__}.")
        if not query.strip():
            return []
        if not self.chunks:
            return []

        eff_depth = min(self.candidate_depth, len(self.chunks))
        eff_qi = (
            self.use_query_instruction
            if use_query_instruction is None
            else bool(use_query_instruction)
        )
        bm25_cands, tfidf_cands, dense_cands = self._collect_signal_candidates(
            query, eff_depth, eff_qi
        )
        return self._fuse_weighted_rrf(bm25_cands, tfidf_cands, dense_cands)

    def retrieve_with_diagnostics(
        self,
        query: str,
        top_k: int = 6,
        *,
        use_query_instruction: Optional[bool] = None,
    ) -> List[HybridRetrievalHit]:
        """
        Retrieve up to `top_k` unique parent chunks using Weighted RRF across
        BM25, TF-IDF, and dense MaxSim, returning per-signal ranks and window provenance.
        """
        k = _validate_positive_int("top_k", top_k)
        if k > self.candidate_depth:
            raise ValueError(
                f"top_k ({k}) exceeds configured candidate_depth ({self.candidate_depth}). "
                f"Initialize LexicalDenseHybridRetriever with candidate_depth >= {k}."
            )
        fused = self.retrieve_candidate_pool(
            query, use_query_instruction=use_query_instruction
        )
        return fused[:k]

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        *,
        use_query_instruction: Optional[bool] = None,
    ) -> List[Tuple[ParsedChunk, float]]:
        """
        Drop-in compatible with evaluator interface: delegates directly to
        `retrieve_with_diagnostics()` so dense inference runs at most once per
        query and diagnostics/standard outputs match identically.
        """
        diag_hits = self.retrieve_with_diagnostics(
            query, top_k=top_k, use_query_instruction=use_query_instruction
        )
        return [(hit.chunk, hit.score) for hit in diag_hits]

    def get_index_stats(self) -> Dict[str, Any]:
        """Return hybrid fusion config, mass balance, corpus counts, and sub-retriever metadata."""
        lex_sum = self.bm25_weight + self.tfidf_weight
        total_w = lex_sum + self.dense_weight
        dense_stats = (
            self.dense_retriever.get_index_stats()
            if self.dense_retriever is not None and hasattr(self.dense_retriever, "get_index_stats")
            else None
        )
        return {
            "retriever_class": "LexicalDenseHybridRetriever",
            "fusion_method": "weighted_rrf",
            "rrf_constant": self.rrf_constant,
            "weights": {
                "bm25_weight": self.bm25_weight,
                "tfidf_weight": self.tfidf_weight,
                "dense_weight": self.dense_weight,
            },
            "signal_mass_share": {
                "lexical_combined_share": lex_sum / total_w,
                "dense_share": self.dense_weight / total_w,
            },
            "candidate_depth": self.candidate_depth,
            "effective_candidate_depth": min(self.candidate_depth, len(self.chunks)),
            "exclude_references": self.exclude_references,
            "use_query_instruction": self.use_query_instruction,
            "total_parsed_chunks": self.total_parsed_chunks,
            "indexed_parent_chunks": self.indexed_chunks,
            "excluded_references_chunks": self.excluded_references_chunks,
            "lexical_active": self.lexical_retriever is not None and lex_sum > 0.0,
            "dense_active": self.dense_retriever is not None and self.dense_weight > 0.0,
            "dense_stats": dense_stats,
            "lexical_index_build_ms": self.lexical_index_build_ms,
            "dense_index_build_ms": self.dense_index_build_ms,
            "index_build_ms": self.index_build_ms,
        }
