"""
Reusable local CPU neural cross-encoder reranking module for PaperTrail AI.

Provides:
- `BaseCrossEncoder` and `FastEmbedCrossEncoder` targeting
  `Xenova/ms-marco-MiniLM-L-6-v2` (snapshot
  a09144355adeed5f58c8ed011d209bf8ee5a1fec, FP32 ONNX CPU, max 512 joint tokens,
  raw classification logits without sigmoid/thresholding).
- Evidence-preserving adaptive query-passage pair windowing built on top of
  `utils/embedding_windows.build_embedding_windows()` using a separate
  file-local tokenizer with truncation and padding disabled.
- `RerankedChunkRetriever`, a two-stage pipeline executing H3 weighted hybrid
  candidate pool generation followed by batched cross-encoder scoring and
  parent-level MaxSim pooling with deterministic tie-breaking.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import importlib.metadata as importlib_metadata
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from utils.embedding_cache import PassageEmbeddingCache
from utils.embedding_windows import (
    DEFAULT_DIRECT_MAX_CONTENT_TOKENS,
    DEFAULT_OVERLAP_CONTENT_TOKENS,
    DEFAULT_TARGET_WINDOW_CONTENT_TOKENS,
    EmbeddingWindow,
    WindowConfig,
    build_embedding_windows,
)
from utils.embeddings import BaseTextEmbedder
from utils.evidence_selector import (
    DocumentScopeDetector,
    DocumentScopeResult,
    EvidenceSelectorConfig,
    build_parent_similarity_vectors,
    canonical_document_key,
    select_diverse_evidence,
)
from utils.hybrid_retriever import (
    DEFAULT_RRF_CONSTANT,
    HybridRetrievalHit,
    LexicalDenseHybridRetriever,
)
from utils.pdf_parser import ParsedChunk
from utils.relevance_gate import (
    GatedRetrievalResult,
    RelevanceGateConfig,
    evaluate_relevance_gate,
)


DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
VALIDATED_RERANKER_HF_REPO = "Xenova/ms-marco-MiniLM-L-6-v2"
VALIDATED_RERANKER_REVISION = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"
VALIDATED_RERANKER_MODEL_FILE = "onnx/model.onnx"
VALIDATED_RERANKER_ONNX_PRECISION = "fp32"
VALIDATED_RERANKER_MAX_TOKENS = 512
DEFAULT_RERANKER_CACHE_DIR = "~/.cache/fastembed"
DEFAULT_RERANKER_PROVIDER = "CPUExecutionProvider"
DEFAULT_RERANKER_BATCH_SIZE = 8

VALIDATED_MODEL_ONNX_SHA256 = (
    "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870"
)
VALIDATED_TOKENIZER_JSON_SHA256 = (
    "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
)

# Validated H3 Stage-1 hybrid defaults from Milestone 5D.2.
DEFAULT_H3_BM25_WEIGHT = 1.0
DEFAULT_H3_TFIDF_WEIGHT = 1.0
DEFAULT_H3_DENSE_WEIGHT = 3.0
DEFAULT_H3_RRF_CONSTANT = DEFAULT_RRF_CONSTANT
DEFAULT_H3_CANDIDATE_DEPTH = 30
DEFAULT_MIN_PASSAGE_TOKENS = 16


class CrossEncoderError(RuntimeError):
    """Base error for cross-encoder initialization, validation, and inference."""


class MissingCrossEncoderCacheError(CrossEncoderError, FileNotFoundError):
    """Raised when offline loading is enabled and local reranker artifacts are absent."""


class CrossEncoderInitializationError(CrossEncoderError):
    """Raised when the underlying ONNX cross-encoder or tokenizer fails to load."""


class CrossEncoderInferenceError(CrossEncoderError):
    """Raised when cross-encoder batch inference fails unexpectedly."""


class CrossEncoderValidationError(CrossEncoderError, ValueError):
    """Raised when artifacts or returned logits violate expected runtime contracts."""


class CrossEncoderTokenBudgetError(CrossEncoderError, ValueError):
    """Raised when a query or query-passage pair exceeds the model token limit."""


def _validate_positive_int(name: str, value: int, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return value


def _safe_dist_version(dist_name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class CrossEncoderModelConfig:
    """Immutable runtime and provenance configuration for local cross-encoder reranking."""

    model_name: str = DEFAULT_RERANKER_MODEL
    hf_repo: str = VALIDATED_RERANKER_HF_REPO
    revision: str = VALIDATED_RERANKER_REVISION
    model_file: str = VALIDATED_RERANKER_MODEL_FILE
    precision: str = VALIDATED_RERANKER_ONNX_PRECISION
    max_tokens: int = VALIDATED_RERANKER_MAX_TOKENS
    cache_dir: Path = Path(DEFAULT_RERANKER_CACHE_DIR).expanduser()
    providers: Tuple[str, ...] = (DEFAULT_RERANKER_PROVIDER,)
    local_files_only: bool = True
    default_batch_size: int = DEFAULT_RERANKER_BATCH_SIZE
    expected_model_sha256: Optional[str] = None
    expected_tokenizer_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_positive_int("max_tokens", self.max_tokens, minimum=4)
        _validate_positive_int("default_batch_size", self.default_batch_size, minimum=1)
        if not self.providers:
            raise ValueError("providers must contain at least one execution provider.")


@dataclass(frozen=True)
class RerankRetrievalHit:
    """
    Structured Stage-2 reranking hit preserving parent chunk identity, Stage-1
    H3 signal ranks/RRF contributions, and Stage-2 winning window provenance.
    """

    chunk: ParsedChunk
    score: float
    parent_index: int
    stage1_rrf_rank: int
    stage1_rrf_score: float
    bm25_rank: Optional[int]
    tfidf_rank: Optional[int]
    dense_rank: Optional[int]
    bm25_rrf: float
    tfidf_rrf: float
    dense_rrf: float
    bm25_score: Optional[float]
    tfidf_score: Optional[float]
    dense_score: Optional[float]
    best_dense_window_id: Optional[str]
    best_dense_window_index: Optional[int]
    best_dense_window_text: Optional[str]
    best_dense_window_token_count: Optional[int]
    best_rerank_window_id: str
    best_rerank_window_index: int
    best_rerank_window_text: str
    best_rerank_pair_token_count: int
    scored_window_count: int
    rerank_window_source: str
    rerank_score: Optional[float] = None
    rerank_rank: Optional[int] = None
    selection_rank: Optional[int] = None
    selection_score: Optional[float] = None
    norm_relevance: Optional[float] = None
    redundancy_penalty: Optional[float] = None
    page_penalty: Optional[float] = None
    doc_coverage_bonus: Optional[float] = None
    document_key: Optional[str] = None
    doc_scope_mode: Optional[str] = None


class BaseCrossEncoder(ABC):
    """Abstract contract for CPU-local neural cross-encoder scorers."""

    @property
    @abstractmethod
    def config(self) -> CrossEncoderModelConfig:
        """Return immutable cross-encoder model configuration."""

    @abstractmethod
    def count_pair_tokens(self, query: str, passage: str) -> int:
        """Count exact joint `(query, passage)` tokens including special tokens."""

    @abstractmethod
    def score_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        batch_size: Optional[int] = None,
    ) -> List[float]:
        """Score ordered `(query, passage)` pairs, returning finite raw logits."""

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """Return model configuration, artifact digests, and runtime initialization state."""

    def get_artifact_fingerprint(self) -> str:
        """Return deterministic identity for the resolved model and tokenizer artifacts."""
        cfg = self.config
        return (
            f"meta:{cfg.model_name}:{cfg.hf_repo}@{cfg.revision}:"
            f"{cfg.model_file}:{cfg.precision}:{cfg.max_tokens}"
        )


class FastEmbedCrossEncoder(BaseCrossEncoder):
    """
    Lazy-loaded, offline-first FastEmbed `TextCrossEncoder` wrapper pinned to
    `CPUExecutionProvider`.

    Uses a standalone untruncated/unpadded WordPiece tokenizer for exact joint
    pair token measurement (so silent right-truncation inside FastEmbed never
    masks oversized inputs), memoizes resolved ONNX/tokenizer SHA-256 digests
    once per instance, and returns raw classification logits without sigmoid.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_RERANKER_MODEL,
        hf_repo: str = VALIDATED_RERANKER_HF_REPO,
        revision: str = VALIDATED_RERANKER_REVISION,
        model_file: str = VALIDATED_RERANKER_MODEL_FILE,
        precision: str = VALIDATED_RERANKER_ONNX_PRECISION,
        max_tokens: int = VALIDATED_RERANKER_MAX_TOKENS,
        cache_dir: str | Path = DEFAULT_RERANKER_CACHE_DIR,
        providers: Sequence[str] = (DEFAULT_RERANKER_PROVIDER,),
        local_files_only: bool = True,
        default_batch_size: int = DEFAULT_RERANKER_BATCH_SIZE,
        expected_model_sha256: Optional[str] = None,
        expected_tokenizer_sha256: Optional[str] = None,
        _model_factory: Optional[Callable[[CrossEncoderModelConfig], Any]] = None,
        _tokenizer_factory: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        _validate_positive_int("max_tokens", max_tokens, minimum=4)
        _validate_positive_int("default_batch_size", default_batch_size, minimum=1)
        provider_tuple = tuple(str(p) for p in providers if str(p).strip())
        if not provider_tuple:
            raise ValueError("providers must contain at least one execution provider.")

        resolved_cache = Path(os.path.expanduser(str(cache_dir)))
        self._config = CrossEncoderModelConfig(
            model_name=model_name,
            hf_repo=hf_repo,
            revision=revision,
            model_file=model_file,
            precision=precision,
            max_tokens=max_tokens,
            cache_dir=resolved_cache,
            providers=provider_tuple,
            local_files_only=bool(local_files_only),
            default_batch_size=default_batch_size,
            expected_model_sha256=(
                expected_model_sha256.strip().lower()
                if isinstance(expected_model_sha256, str) and expected_model_sha256.strip()
                else None
            ),
            expected_tokenizer_sha256=(
                expected_tokenizer_sha256.strip().lower()
                if isinstance(expected_tokenizer_sha256, str) and expected_tokenizer_sha256.strip()
                else None
            ),
        )
        self._model_factory = _model_factory
        self._tokenizer_factory = _tokenizer_factory
        self._model: Any = None
        self._tokenizer: Any = None
        self._artifact_fingerprint: Optional[str] = None
        self._artifact_fingerprint_dir: Optional[Path] = None
        self._model_sha256: Optional[str] = None
        self._tokenizer_sha256: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def config(self) -> CrossEncoderModelConfig:
        return self._config

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _repo_cache_dir(self) -> Path:
        folder = "models--" + self._config.hf_repo.replace("/", "--")
        return self._config.cache_dir / folder

    def _resolve_snapshot_dir(self, *, require_model_file: bool = False) -> Path:
        repo_dir = self._repo_cache_dir()
        candidates: List[Path] = []
        if self._config.revision:
            candidates.append(repo_dir / "snapshots" / self._config.revision)

        refs_main = repo_dir / "refs" / "main"
        if refs_main.is_file():
            ref_sha = refs_main.read_text(encoding="utf-8").strip()
            if ref_sha:
                ref_path = repo_dir / "snapshots" / ref_sha
                if ref_path not in candidates:
                    candidates.append(ref_path)

        snapshots_root = repo_dir / "snapshots"
        if snapshots_root.is_dir():
            for child in sorted(snapshots_root.iterdir()):
                if child.is_dir() and child not in candidates:
                    candidates.append(child)

        required = ["tokenizer.json"]
        if require_model_file and self._config.model_file:
            required.append(self._config.model_file)

        for cand in candidates:
            if all((cand / rel).is_file() for rel in required):
                return cand

        raise MissingCrossEncoderCacheError(
            f"Cached cross-encoder artifacts {required} for '{self._config.model_name}' "
            f"(repo '{self._config.hf_repo}', revision '{self._config.revision}') were not "
            f"found under '{self._config.cache_dir}'. Populate the offline cache before "
            f"running with local_files_only=True."
        )

    def _verify_expected_digests_locked(
        self,
        *,
        onnx_sha: Optional[str],
        tok_sha: Optional[str],
        snap_dir: Path,
    ) -> None:
        exp_m = self._config.expected_model_sha256
        if exp_m is not None and onnx_sha is not None and onnx_sha != exp_m:
            raise CrossEncoderValidationError(
                f"Cross-encoder model artifact SHA-256 mismatch in '{snap_dir}': "
                f"expected '{exp_m}', got '{onnx_sha}'."
            )
        exp_t = self._config.expected_tokenizer_sha256
        if exp_t is not None and tok_sha is not None and tok_sha != exp_t:
            raise CrossEncoderValidationError(
                f"Cross-encoder tokenizer SHA-256 mismatch in '{snap_dir}': "
                f"expected '{exp_t}', got '{tok_sha}'."
            )

    def _compute_and_memoize_fingerprint_locked(self, *, require_model_file: bool) -> str:
        if self._artifact_fingerprint is not None and (
            not require_model_file or self._model_sha256 is not None
        ):
            return self._artifact_fingerprint

        snap_dir: Optional[Path] = None
        model_file = self._config.model_file

        if self._model is not None:
            inner = getattr(self._model, "model", None)
            inner_dir = getattr(inner, "_model_dir", None)
            if inner_dir:
                cand = Path(inner_dir)
                if cand.is_dir():
                    snap_dir = cand
            desc = getattr(inner, "model_description", None)
            desc_file = getattr(desc, "model_file", None)
            if desc_file:
                model_file = str(desc_file)

        if snap_dir is None:
            try:
                snap_dir = self._resolve_snapshot_dir(require_model_file=require_model_file)
            except MissingCrossEncoderCacheError:
                if self._model_factory is None and self._config.local_files_only:
                    raise
                snap_dir = None

        if snap_dir is not None:
            onnx_path = snap_dir / model_file
            tok_path = snap_dir / "tokenizer.json"
            if self._tokenizer_sha256 is None and tok_path.is_file():
                self._tokenizer_sha256 = self._sha256_file(tok_path)
            if self._model_sha256 is None and onnx_path.is_file():
                self._model_sha256 = self._sha256_file(onnx_path)

            self._verify_expected_digests_locked(
                onnx_sha=self._model_sha256,
                tok_sha=self._tokenizer_sha256,
                snap_dir=snap_dir,
            )
            if onnx_path.is_file() and tok_path.is_file():
                self._artifact_fingerprint_dir = snap_dir.resolve()
                self._artifact_fingerprint = (
                    f"files:{self._config.hf_repo}:{snap_dir.name}:"
                    f"onnx={self._model_sha256}:tok={self._tokenizer_sha256}"
                )
                return self._artifact_fingerprint

        # When injected test doubles supply no files, verify digest expectations fail clearly if set.
        if (
            self._config.expected_model_sha256 is not None
            or self._config.expected_tokenizer_sha256 is not None
        ) and self._model_factory is None:
            raise MissingCrossEncoderCacheError(
                f"Cannot verify expected artifact SHA-256 digests: snapshot files missing "
                f"under '{self._config.cache_dir}'."
            )

        self._artifact_fingerprint_dir = None
        self._artifact_fingerprint = super().get_artifact_fingerprint()
        return self._artifact_fingerprint

    def get_artifact_fingerprint(self) -> str:
        """
        Compute once and memoize a deterministic artifact fingerprint combining the
        resolved `onnx/model.onnx` and `tokenizer.json` SHA-256 digests without
        re-hashing on subsequent queries.
        """
        if self._artifact_fingerprint is not None:
            return self._artifact_fingerprint
        with self._lock:
            return self._compute_and_memoize_fingerprint_locked(require_model_file=True)

    def _get_tokenizer(self) -> Any:
        """
        Lazily load the standalone file-local tokenizer with truncation and
        padding disabled so joint pair lengths are measured without silent clipping.
        """
        if self._tokenizer is not None:
            return self._tokenizer

        with self._lock:
            if self._tokenizer is not None:
                return self._tokenizer

            if self._tokenizer_factory is not None:
                tok_path = (
                    self._repo_cache_dir()
                    / "snapshots"
                    / self._config.revision
                    / "tokenizer.json"
                )
                try:
                    tok = self._tokenizer_factory(tok_path)
                except MissingCrossEncoderCacheError:
                    raise
                except Exception as exc:
                    raise CrossEncoderInitializationError(
                        f"Failed to initialize custom cross-encoder tokenizer: {exc}"
                    ) from exc
            else:
                require_onnx = self._config.expected_model_sha256 is not None
                snapshot_dir = self._resolve_snapshot_dir(require_model_file=require_onnx)
                tok_path = snapshot_dir / "tokenizer.json"
                if tok_path.is_file() and self._tokenizer_sha256 is None:
                    self._tokenizer_sha256 = self._sha256_file(tok_path)
                if require_onnx and (snapshot_dir / self._config.model_file).is_file():
                    if self._model_sha256 is None:
                        self._model_sha256 = self._sha256_file(
                            snapshot_dir / self._config.model_file
                        )
                self._verify_expected_digests_locked(
                    onnx_sha=self._model_sha256,
                    tok_sha=self._tokenizer_sha256,
                    snap_dir=snapshot_dir,
                )
                try:
                    from tokenizers import Tokenizer

                    tok = Tokenizer.from_file(str(tok_path))
                except Exception as exc:
                    raise CrossEncoderInitializationError(
                        f"Failed to load cross-encoder tokenizer from '{tok_path}': {exc}"
                    ) from exc

            if hasattr(tok, "no_truncation"):
                tok.no_truncation()
            if hasattr(tok, "no_padding"):
                tok.no_padding()

            self._tokenizer = tok
            return self._tokenizer

    def _get_model(self) -> Any:
        """Lazily initialize and reuse the CPU-only FastEmbed cross-encoder."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            if self._model_factory is not None:
                try:
                    model = self._model_factory(self._config)
                except MissingCrossEncoderCacheError:
                    raise
                except CrossEncoderValidationError:
                    raise
                except Exception as exc:
                    raise CrossEncoderInitializationError(
                        f"Failed to initialize custom cross-encoder model: {exc}"
                    ) from exc
                self._model = model
                inner_dir = getattr(getattr(model, "model", None), "_model_dir", None)
                if inner_dir and Path(inner_dir).resolve() != self._artifact_fingerprint_dir:
                    self._artifact_fingerprint = None
                    self._model_sha256 = None
                    self._tokenizer_sha256 = None
                return self._model

            # Resolve local cache and validate/memoize digests once before ORT session creation.
            if self._config.local_files_only:
                self._compute_and_memoize_fingerprint_locked(require_model_file=True)

            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                model = TextCrossEncoder(
                    model_name=self._config.model_name,
                    cache_dir=str(self._config.cache_dir),
                    providers=list(self._config.providers),
                    local_files_only=self._config.local_files_only,
                )
            except Exception as exc:
                raise CrossEncoderInitializationError(
                    f"Failed to initialize FastEmbed cross-encoder '{self._config.model_name}' "
                    f"(cache_dir='{self._config.cache_dir}', local_files_only={self._config.local_files_only}, "
                    f"providers={list(self._config.providers)}): {exc}"
                ) from exc

            self._model = model
            inner_dir = getattr(getattr(model, "model", None), "_model_dir", None)
            if inner_dir and Path(inner_dir).resolve() != self._artifact_fingerprint_dir:
                self._artifact_fingerprint = None
                self._model_sha256 = None
                self._tokenizer_sha256 = None
                self._compute_and_memoize_fingerprint_locked(require_model_file=True)
            return self._model

    def count_pair_tokens(self, query: str, passage: str) -> int:
        """
        Count exact joint `(query, passage)` WordPiece tokens including all
        special tokens (`[CLS]`, `[SEP]`, `[SEP]`) without truncation or padding.
        """
        if not isinstance(query, str):
            raise ValueError(f"Query must be a str, got {type(query).__name__}.")
        if not isinstance(passage, str):
            raise ValueError(f"Passage must be a str, got {type(passage).__name__}.")
        tok = self._get_tokenizer()
        enc = tok.encode(query, passage)
        return len(enc.ids)

    def score_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        batch_size: Optional[int] = None,
    ) -> List[float]:
        """
        Validate all `(query, passage)` pairs against the 512-token joint budget
        and compute raw ONNX cross-encoder logits in original input order.
        """
        if isinstance(pairs, (str, bytes)):
            raise ValueError("pairs must be a sequence of (query, passage) tuples, not str/bytes.")
        pair_list = list(pairs)
        eff_bs = (
            self._config.default_batch_size
            if batch_size is None
            else _validate_positive_int("batch_size", batch_size, minimum=1)
        )
        if not pair_list:
            return []

        cleaned_pairs: List[Tuple[str, str]] = []
        max_tok = self._config.max_tokens
        for idx, item in enumerate(pair_list):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    f"Pair at index {idx} must be a (query, passage) 2-tuple, got {item!r}."
                )
            q, p = item
            if not isinstance(q, str) or not q.strip():
                raise ValueError(f"Pair query at index {idx} must be a non-empty string.")
            if not isinstance(p, str) or not p.strip():
                raise ValueError(f"Pair passage at index {idx} must be a non-empty string.")
            q_clean = q.strip()
            p_clean = p.strip()
            n_tok = self.count_pair_tokens(q_clean, p_clean)
            if n_tok > max_tok:
                raise CrossEncoderTokenBudgetError(
                    f"Pair at index {idx} requires {n_tok} joint tokens, exceeding "
                    f"model max_tokens ({max_tok}). Window oversized passages before scoring."
                )
            cleaned_pairs.append((q_clean, p_clean))

        model = self._get_model()
        try:
            raw_scores = list(model.rerank_pairs(cleaned_pairs, batch_size=eff_bs))
        except CrossEncoderError:
            raise
        except Exception as exc:
            raise CrossEncoderInferenceError(
                f"Cross-encoder batch scoring failed for {len(cleaned_pairs)} pairs: {exc}"
            ) from exc

        if len(raw_scores) != len(cleaned_pairs):
            raise CrossEncoderValidationError(
                f"Cross-encoder returned {len(raw_scores)} logits for {len(cleaned_pairs)} input pairs."
            )

        out: List[float] = []
        for idx, sc in enumerate(raw_scores):
            if isinstance(sc, bool) or not isinstance(sc, (int, float)):
                # NumPy scalars implement numbers.Real in some setups or fail isinstance(..., float).
                try:
                    val = float(sc)
                except (TypeError, ValueError) as exc:
                    raise CrossEncoderValidationError(
                        f"Non-numeric logit at index {idx}: {sc!r}"
                    ) from exc
            else:
                val = float(sc)
            if not math.isfinite(val):
                raise CrossEncoderValidationError(
                    f"Non-finite logit ({val!r}) returned by cross-encoder at index {idx}."
                )
            out.append(val)
        return out

    def get_metadata(self) -> Dict[str, Any]:
        """Return model metadata, initialization state, and memoized file digests."""
        cfg = self._config
        return {
            "model_name": cfg.model_name,
            "hf_repo": cfg.hf_repo,
            "revision": cfg.revision,
            "model_file": cfg.model_file,
            "precision": cfg.precision,
            "max_tokens": cfg.max_tokens,
            "cache_dir": str(cfg.cache_dir),
            "providers": list(cfg.providers),
            "local_files_only": cfg.local_files_only,
            "default_batch_size": cfg.default_batch_size,
            "model_initialized": self._model is not None,
            "tokenizer_initialized": self._tokenizer is not None,
            "model_sha256": self._model_sha256,
            "tokenizer_sha256": self._tokenizer_sha256,
            "artifact_fingerprint": self._artifact_fingerprint,
            "runtime_versions": {
                "fastembed": _safe_dist_version("fastembed"),
                "onnxruntime": _safe_dist_version("onnxruntime"),
                "tokenizers": _safe_dist_version("tokenizers"),
                "huggingface_hub": _safe_dist_version("huggingface-hub"),
                "numpy": _safe_dist_version("numpy"),
            },
        }


@dataclass(frozen=True)
class _AdapterConfig:
    max_tokens: int


class _QueryPairBudgetAdapter:
    """
    Minimal adapter allowing `build_embedding_windows()` to measure and enforce
    exact cross-encoder `(query, candidate_window)` joint token counts cleanly.
    """

    def __init__(self, reranker: BaseCrossEncoder, query: str) -> None:
        self._reranker = reranker
        self._query = query
        self.config = _AdapterConfig(max_tokens=reranker.config.max_tokens)

    def count_tokens(
        self,
        text: str,
        *,
        is_query: bool = False,
        use_query_instruction: Optional[bool] = None,
    ) -> int:
        del is_query, use_query_instruction
        return self._reranker.count_pair_tokens(self._query, text)


@dataclass(frozen=True)
class _PreparedCandidateWindow:
    parent_chunk: ParsedChunk
    hit: HybridRetrievalHit
    parent_index: int
    stage1_rrf_rank: int
    window: EmbeddingWindow
    pair_token_count: int
    window_source: str


def _build_query_dependent_window_config(
    remaining_passage_budget: int,
) -> WindowConfig:
    """
    Derive an evidence-preserving `WindowConfig` fitting strictly inside
    `remaining_passage_budget` passage tokens while retaining standard BGE
    targets whenever the budget allows.
    """
    direct_max = min(DEFAULT_DIRECT_MAX_CONTENT_TOKENS, remaining_passage_budget)
    target_max = min(DEFAULT_TARGET_WINDOW_CONTENT_TOKENS, remaining_passage_budget)
    if target_max > 1 and target_max >= remaining_passage_budget - 10 and remaining_passage_budget > 20:
        target_max = min(DEFAULT_TARGET_WINDOW_CONTENT_TOKENS, remaining_passage_budget - 10)
    target_max = max(1, target_max)
    overlap = min(DEFAULT_OVERLAP_CONTENT_TOKENS, max(0, target_max // 4))
    return WindowConfig(
        direct_max_content_tokens=direct_max,
        target_window_content_tokens=target_max,
        overlap_content_tokens=overlap,
    )


def _expand_parent_windows(
    cleaned_query: str,
    hit: HybridRetrievalHit,
    parent_index: int,
    stage1_rrf_rank: int,
    *,
    reranker: BaseCrossEncoder,
    prebuilt_windows: Optional[Sequence[EmbeddingWindow]],
    pair_adapter: _QueryPairBudgetAdapter,
    adaptive_window_config: WindowConfig,
) -> List[_PreparedCandidateWindow]:
    """
    Expand one candidate parent chunk into exact token-verified `(query, window)`
    items. Reuses all prebuilt BGE windows when every joint pair fits <= `max_tokens`,
    otherwise re-windows cleanly from `hit.chunk` with the query-dependent budget.
    """
    max_joint = int(reranker.config.max_tokens)
    parent_chunk = hit.chunk

    if prebuilt_windows:
        reused: List[_PreparedCandidateWindow] = []
        all_fit = True
        for w in prebuilt_windows:
            pair_tok = reranker.count_pair_tokens(cleaned_query, w.text)
            if pair_tok > max_joint:
                all_fit = False
                break
            reused.append(
                _PreparedCandidateWindow(
                    parent_chunk=parent_chunk,
                    hit=hit,
                    parent_index=parent_index,
                    stage1_rrf_rank=stage1_rrf_rank,
                    window=w,
                    pair_token_count=pair_tok,
                    window_source="prebuilt_bge_reused",
                )
            )
        if all_fit and reused:
            return reused
        source_tag = "adaptive_rewindowed"
    else:
        source_tag = "lexical_only_windowed"

    generated = build_embedding_windows(
        [parent_chunk], pair_adapter, adaptive_window_config
    )
    prepared: List[_PreparedCandidateWindow] = []
    for w in generated:
        pair_tok = reranker.count_pair_tokens(cleaned_query, w.text)
        if pair_tok > max_joint:
            raise CrossEncoderTokenBudgetError(
                f"Adaptively generated window '{w.window_id}' still requires {pair_tok} "
                f"joint tokens (> {max_joint})."
            )
        prepared.append(
            _PreparedCandidateWindow(
                parent_chunk=parent_chunk,
                hit=hit,
                parent_index=parent_index,
                stage1_rrf_rank=stage1_rrf_rank,
                window=w,
                pair_token_count=pair_tok,
                window_source=source_tag,
            )
        )
    return prepared


class RerankedChunkRetriever:
    """
    Two-stage H3 Hybrid + Neural Cross-Encoder Reranking Retriever.

    Stage 1 executes `LexicalDenseHybridRetriever.retrieve_candidate_pool()`
    under the selected H3 configuration (`bm25=1.0`, `tfidf=1.0`, `dense=3.0`,
    `rrf=60`, `depth=30`, prefixed BGE queries) to obtain the complete sorted
    candidate union without top-k clipping.

    Stage 2 scores all token-verified windows of every candidate parent using
    `BaseCrossEncoder` on the unprefixed raw user query, aggregates window
    logits per unique `id(chunk)` via MaxSim (initialized at `-inf`, ties
    broken by lowest `window_index`), and sorts parents stably by
    `(-rerank_score, parent_index)`.
    """

    def __init__(
        self,
        chunks: Sequence[ParsedChunk],
        *,
        hybrid_retriever: Optional[LexicalDenseHybridRetriever] = None,
        reranker: Optional[BaseCrossEncoder] = None,
        bm25_weight: float = DEFAULT_H3_BM25_WEIGHT,
        tfidf_weight: float = DEFAULT_H3_TFIDF_WEIGHT,
        dense_weight: float = DEFAULT_H3_DENSE_WEIGHT,
        rrf_constant: float = DEFAULT_H3_RRF_CONSTANT,
        candidate_depth: int = DEFAULT_H3_CANDIDATE_DEPTH,
        exclude_references: bool = True,
        use_query_instruction: bool = True,
        embedder: Optional[BaseTextEmbedder] = None,
        window_config: Optional[WindowConfig] = None,
        embedding_cache: Optional[PassageEmbeddingCache] = None,
        batch_size: Optional[int] = None,
        min_passage_tokens: int = DEFAULT_MIN_PASSAGE_TOKENS,
        evidence_selector: Optional[EvidenceSelectorConfig] = None,
        scope_detector: Optional[DocumentScopeDetector] = None,
        doc_metadata_by_key: Optional[Dict[str, Dict[str, Optional[str]]]] = None,
        relevance_gate: Optional[RelevanceGateConfig] = None,
    ) -> None:
        t_start = time.perf_counter()

        self.min_passage_tokens: int = _validate_positive_int(
            "min_passage_tokens", min_passage_tokens, minimum=1
        )
        self.batch_size: Optional[int] = (
            None
            if batch_size is None
            else _validate_positive_int("batch_size", batch_size, minimum=1)
        )

        self.hybrid_retriever: LexicalDenseHybridRetriever = (
            hybrid_retriever
            if hybrid_retriever is not None
            else LexicalDenseHybridRetriever(
                chunks,
                bm25_weight=bm25_weight,
                tfidf_weight=tfidf_weight,
                dense_weight=dense_weight,
                rrf_constant=rrf_constant,
                candidate_depth=candidate_depth,
                exclude_references=exclude_references,
                use_query_instruction=use_query_instruction,
                embedder=embedder,
                window_config=window_config,
                embedding_cache=embedding_cache,
            )
        )
        self.reranker: BaseCrossEncoder = (
            reranker if reranker is not None else FastEmbedCrossEncoder()
        )
        if self.reranker.config.max_tokens - 3 < self.min_passage_tokens:
            raise ValueError(
                f"min_passage_tokens ({self.min_passage_tokens}) cannot leave viable capacity "
                f"inside reranker max_tokens ({self.reranker.config.max_tokens})."
            )

        self.chunks: List[ParsedChunk] = list(self.hybrid_retriever.chunks)
        self.total_parsed_chunks: int = int(
            getattr(self.hybrid_retriever, "total_parsed_chunks", len(self.chunks))
        )
        self.indexed_chunks: int = int(
            getattr(self.hybrid_retriever, "indexed_chunks", len(self.chunks))
        )
        self.excluded_references_chunks: int = int(
            getattr(self.hybrid_retriever, "excluded_references_chunks", 0)
        )
        self.exclude_references: bool = bool(
            getattr(self.hybrid_retriever, "exclude_references", exclude_references)
        )

        self._parent_index_by_id: Dict[int, int] = {
            id(ch): idx for idx, ch in enumerate(self.chunks)
        }

        # Index ALL prebuilt BGE windows per original parent chunk object identity.
        self._prebuilt_windows_by_parent_id: Dict[int, List[EmbeddingWindow]] = {}
        dense_ret = getattr(self.hybrid_retriever, "dense_retriever", None)
        prebuilt_windows = getattr(dense_ret, "windows", None)
        if prebuilt_windows:
            for win in prebuilt_windows:
                self._prebuilt_windows_by_parent_id.setdefault(
                    id(win.parent_chunk), []
                ).append(win)
            for win_list in self._prebuilt_windows_by_parent_id.values():
                win_list.sort(key=lambda w: w.window_index)

        self.evidence_selector: Optional[EvidenceSelectorConfig] = evidence_selector
        self._parent_vectors_by_id = build_parent_similarity_vectors(
            self.chunks, dense_ret
        )
        self._scope_detector: DocumentScopeDetector = (
            scope_detector
            if scope_detector is not None
            else DocumentScopeDetector.build_from_chunks(
                self.chunks, doc_metadata_by_key=doc_metadata_by_key
            )
        )
        self._last_scope_result: Optional[DocumentScopeResult] = None
        if relevance_gate is not None and not isinstance(
            relevance_gate, RelevanceGateConfig
        ):
            raise ValueError(
                "relevance_gate must be a RelevanceGateConfig or None, got "
                f"{type(relevance_gate).__name__}."
            )
        self.relevance_gate: Optional[RelevanceGateConfig] = relevance_gate

        self.index_build_ms: float = (time.perf_counter() - t_start) * 1000.0

    def retrieve_scored_pool(self, query: str) -> List[RerankRetrievalHit]:
        """
        Execute Stage-1 H3 candidate pool generation and Stage-2 cross-encoder
        scoring over ALL expanded candidate windows, returning the complete
        deduplicated pool sorted deterministically by `(-score, parent_index)`
        prior to top-k truncation or post-reranking evidence selection.
        """
        if not isinstance(query, str):
            raise ValueError(f"Query must be a str, got {type(query).__name__}.")
        cleaned_query = query.strip()
        if not cleaned_query or not self.chunks:
            return []

        stage1_hits = self.hybrid_retriever.retrieve_candidate_pool(cleaned_query)
        if not stage1_hits:
            return []

        # Deduplicate Stage-1 candidate parents strictly by id(chunk), preserving first rank.
        unique_candidates: List[Tuple[int, int, HybridRetrievalHit]] = []
        seen_parent_ids: set[int] = set()
        for r_idx, hit in enumerate(stage1_hits, start=1):
            pid = id(hit.chunk)
            if pid in seen_parent_ids:
                continue
            seen_parent_ids.add(pid)
            canonical_pidx = self._parent_index_by_id.get(pid, hit.parent_index)
            unique_candidates.append((r_idx, canonical_pidx, hit))

        # Check remaining passage token capacity using the cross-encoder's raw query tokens.
        max_joint = int(self.reranker.config.max_tokens)
        q_pair_overhead = self.reranker.count_pair_tokens(cleaned_query, "")
        remaining_budget = max_joint - q_pair_overhead
        if remaining_budget < self.min_passage_tokens:
            raise CrossEncoderTokenBudgetError(
                f"Query leaves only {remaining_budget} passage tokens within reranker "
                f"max_tokens={max_joint} (minimum required: {self.min_passage_tokens})."
            )

        pair_adapter = _QueryPairBudgetAdapter(self.reranker, cleaned_query)
        adaptive_cfg = _build_query_dependent_window_config(remaining_budget)

        expanded_windows: List[_PreparedCandidateWindow] = []
        for s1_rank, p_idx, hit in unique_candidates:
            prebuilt = self._prebuilt_windows_by_parent_id.get(id(hit.chunk))
            expanded_windows.extend(
                _expand_parent_windows(
                    cleaned_query,
                    hit,
                    p_idx,
                    s1_rank,
                    reranker=self.reranker,
                    prebuilt_windows=prebuilt,
                    pair_adapter=pair_adapter,
                    adaptive_window_config=adaptive_cfg,
                )
            )

        if not expanded_windows:
            return []

        pairs = [(cleaned_query, item.window.text) for item in expanded_windows]
        window_scores = self.reranker.score_pairs(pairs, batch_size=self.batch_size)
        if len(window_scores) != len(expanded_windows):
            raise CrossEncoderValidationError(
                f"Expected {len(expanded_windows)} reranker scores, got {len(window_scores)}."
            )

        # Parent-level MaxSim pooling across all scored windows (handle negative logits safely).
        best_by_parent: Dict[int, Tuple[float, int, _PreparedCandidateWindow, int]] = {}
        for item, raw_score in zip(expanded_windows, window_scores):
            pid = id(item.parent_chunk)
            score = float(raw_score)
            cur = best_by_parent.get(pid)
            if cur is None:
                best_by_parent[pid] = (score, 1, item, item.window.window_index)
                continue
            prev_best_score, win_count, prev_best_item, prev_win_idx = cur
            win_idx = item.window.window_index
            if score > prev_best_score or (
                score == prev_best_score and win_idx < prev_win_idx
            ):
                best_by_parent[pid] = (score, win_count + 1, item, win_idx)
            else:
                best_by_parent[pid] = (
                    prev_best_score,
                    win_count + 1,
                    prev_best_item,
                    prev_win_idx,
                )

        # Stable deterministic ordering: descending raw cross-encoder logit, tie-broken by parent_index.
        ordered_entries = sorted(
            best_by_parent.values(),
            key=lambda entry: (-entry[0], entry[2].parent_index),
        )

        reranked_pool: List[RerankRetrievalHit] = []
        for r_rank, (best_score, scored_cnt, best_item, _) in enumerate(
            ordered_entries, start=1
        ):
            h1 = best_item.hit
            reranked_pool.append(
                RerankRetrievalHit(
                    chunk=best_item.parent_chunk,
                    score=best_score,
                    parent_index=best_item.parent_index,
                    stage1_rrf_rank=best_item.stage1_rrf_rank,
                    stage1_rrf_score=float(h1.score),
                    bm25_rank=h1.bm25_rank,
                    tfidf_rank=h1.tfidf_rank,
                    dense_rank=h1.dense_rank,
                    bm25_rrf=float(h1.bm25_rrf),
                    tfidf_rrf=float(h1.tfidf_rrf),
                    dense_rrf=float(h1.dense_rrf),
                    bm25_score=h1.bm25_score,
                    tfidf_score=h1.tfidf_score,
                    dense_score=h1.dense_score,
                    best_dense_window_id=h1.best_window_id,
                    best_dense_window_index=h1.best_window_index,
                    best_dense_window_text=h1.best_window_text,
                    best_dense_window_token_count=h1.best_window_token_count,
                    best_rerank_window_id=best_item.window.window_id,
                    best_rerank_window_index=int(best_item.window.window_index),
                    best_rerank_window_text=best_item.window.text,
                    best_rerank_pair_token_count=int(best_item.pair_token_count),
                    scored_window_count=int(scored_cnt),
                    rerank_window_source=best_item.window_source,
                    rerank_score=best_score,
                    rerank_rank=r_rank,
                    document_key=canonical_document_key(best_item.parent_chunk),
                )
            )
        return reranked_pool

    def retrieve_with_gate(
        self,
        query: str,
        top_k: int = 6,
        *,
        requested_doc_ids: Optional[Sequence[str]] = None,
    ) -> GatedRetrievalResult:
        """
        Stateless, thread-safe gated retrieval pipeline:
        1) Run Stage-1 H3 candidate pool + Stage-2 cross-encoder scoring ONCE.
        2) Evaluate the query-level relevance gate strictly against the maximum
           raw cross-encoder logit across the complete pre-MMR scored pool.
        3) Skip diversity selection and return `hits=[]` when rejected; otherwise
           apply optional diversity selection up to `top_k`.
        Always preserves `gate_decision` and `raw_scored_pool` cleanly without
        mutating retriever instance state.
        """
        k = _validate_positive_int("top_k", top_k, minimum=1)
        scored_pool = self.retrieve_scored_pool(query)
        gate_decision = evaluate_relevance_gate(scored_pool, self.relevance_gate)

        if not gate_decision.passed:
            return GatedRetrievalResult(
                hits=[],
                gate_decision=gate_decision,
                raw_scored_pool=scored_pool,
                scope_result=None,
            )

        if self.evidence_selector is None or not scored_pool:
            return GatedRetrievalResult(
                hits=list(scored_pool[:k]),
                gate_decision=gate_decision,
                raw_scored_pool=scored_pool,
                scope_result=None,
            )

        selected, scope = select_diverse_evidence(
            query.strip(),
            scored_pool,
            top_k=k,
            config=self.evidence_selector,
            parent_vectors_by_id=self._parent_vectors_by_id,
            scope_detector=self._scope_detector,
            requested_doc_ids=requested_doc_ids,
        )
        return GatedRetrievalResult(
            hits=selected,
            gate_decision=gate_decision,
            raw_scored_pool=scored_pool,
            scope_result=scope,
        )

    def retrieve_with_diagnostics(
        self,
        query: str,
        top_k: int = 6,
        *,
        requested_doc_ids: Optional[Sequence[str]] = None,
    ) -> List[RerankRetrievalHit]:
        """
        Execute Stage-1 H3 candidate pool generation, Stage-2 cross-encoder
        reranking over all expanded candidate windows, optional relevance gating,
        and optional post-reranking diversity/document selection, returning
        top-`top_k` unique parent chunks (or `[]` when rejected by the gate).
        """
        gated = self.retrieve_with_gate(
            query, top_k=top_k, requested_doc_ids=requested_doc_ids
        )
        self._last_scope_result = gated.scope_result
        return list(gated.hits)

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        *,
        requested_doc_ids: Optional[Sequence[str]] = None,
    ) -> List[Tuple[ParsedChunk, float]]:
        """
        Drop-in evaluator contract: delegates cleanly to stateless `retrieve_with_gate()`
        so Stage-1 and Stage-2 neural inference run at most once per query.
        Returns raw cross-encoder logits as the float score (or `[]` when rejected
        by the relevance gate) so downstream relevance diagnostics stay uncorrupted
        even when diversity selection reorders hits.
        """
        gated = self.retrieve_with_gate(
            query, top_k=top_k, requested_doc_ids=requested_doc_ids
        )
        return [
            (
                hit.chunk,
                float(hit.rerank_score if hit.rerank_score is not None else hit.score),
            )
            for hit in gated.hits
        ]

    def get_index_stats(self) -> Dict[str, Any]:
        """Return Stage-1 H3 configuration, corpus counts, and cross-encoder/selector metadata."""
        stage1_stats = (
            self.hybrid_retriever.get_index_stats()
            if hasattr(self.hybrid_retriever, "get_index_stats")
            else None
        )
        sel_cfg = (
            {
                "enabled": True,
                "lambda_mmr": self.evidence_selector.lambda_mmr,
                "page_penalty": self.evidence_selector.page_penalty,
                "doc_coverage_bonus": self.evidence_selector.doc_coverage_bonus,
                "enable_doc_scope_detection": self.evidence_selector.enable_doc_scope_detection,
            }
            if self.evidence_selector is not None
            else {"enabled": False}
        )
        gate_cfg = (
            {
                "enabled": bool(self.relevance_gate.enabled),
                "threshold": float(self.relevance_gate.threshold),
            }
            if self.relevance_gate is not None
            else {"enabled": False}
        )
        return {
            "retriever_class": "RerankedChunkRetriever",
            "stage1_hybrid_stats": stage1_stats,
            "reranker_metadata": self.reranker.get_metadata(),
            "batch_size": (
                self.batch_size
                if self.batch_size is not None
                else self.reranker.config.default_batch_size
            ),
            "min_passage_tokens": self.min_passage_tokens,
            "prebuilt_bge_parents_indexed": len(self._prebuilt_windows_by_parent_id),
            "parent_similarity_vectors_count": len(self._parent_vectors_by_id),
            "evidence_selector": sel_cfg,
            "relevance_gate": gate_cfg,
            "exclude_references": self.exclude_references,
            "total_parsed_chunks": self.total_parsed_chunks,
            "indexed_parent_chunks": self.indexed_chunks,
            "excluded_references_chunks": self.excluded_references_chunks,
            "index_build_ms": self.index_build_ms,
        }
