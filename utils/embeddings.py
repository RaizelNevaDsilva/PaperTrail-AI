"""
Reusable local CPU neural embedding module for PaperTrail AI.

Provides an abstract embedding interface (`BaseTextEmbedder`) and a concrete
FastEmbed/ONNX Runtime CPU implementation (`FastEmbedTextEmbedder`) configured
for `BAAI/bge-small-en-v1.5` (Qdrant/bge-small-en-v1.5-onnx-Q, revision
aa8f8b060edb00e03bfdd08813a2949946c8ba55, 384-d L2-normalized float32 outputs,
512-token limit). Designed for offline-first local execution with explicit token
budget validation and zero vector database or PyTorch dependencies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import importlib.metadata as importlib_metadata
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
VALIDATED_HF_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
VALIDATED_MODEL_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
VALIDATED_MODEL_FILE = "model_optimized.onnx"
VALIDATED_ONNX_PRECISION = "fp16-graph-optimized-o2"
VALIDATED_EMBEDDING_DIM = 384
VALIDATED_MAX_TOKENS = 512
DEFAULT_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_CACHE_DIR = "~/.cache/fastembed"
DEFAULT_PROVIDER = "CPUExecutionProvider"
DEFAULT_BATCH_SIZE = 32
DEFAULT_NORM_TOLERANCE = 1e-4


class EmbeddingError(RuntimeError):
    """Base error for neural embedding initialization, validation, and inference."""


class MissingModelCacheError(EmbeddingError, FileNotFoundError):
    """Raised when offline loading is enabled and the local model cache is absent."""


class ModelInitializationError(EmbeddingError):
    """Raised when the underlying ONNX embedding model or tokenizer fails to load."""


class EmbeddingInferenceError(EmbeddingError):
    """Raised when neural inference raises an unexpected runtime error."""


class EmbeddingValidationError(EmbeddingError, ValueError):
    """Raised when returned embeddings violate shape, finiteness, or norm contracts."""


class TokenBudgetExceededError(EmbeddingError, ValueError):
    """Raised when tokenized input exceeds the model's 512-token limit."""


@dataclass(frozen=True)
class EmbeddingModelConfig:
    """Immutable runtime and provenance configuration for local text embeddings."""

    model_name: str = DEFAULT_EMBEDDING_MODEL
    hf_repo: str = VALIDATED_HF_REPO
    revision: str = VALIDATED_MODEL_REVISION
    model_file: str = VALIDATED_MODEL_FILE
    precision: str = VALIDATED_ONNX_PRECISION
    embedding_dim: int = VALIDATED_EMBEDDING_DIM
    max_tokens: int = VALIDATED_MAX_TOKENS
    query_instruction: str = DEFAULT_QUERY_INSTRUCTION
    use_query_instruction: bool = True
    cache_dir: Path = Path(DEFAULT_CACHE_DIR).expanduser()
    providers: Tuple[str, ...] = (DEFAULT_PROVIDER,)
    local_files_only: bool = True
    default_batch_size: int = DEFAULT_BATCH_SIZE
    norm_tolerance: float = DEFAULT_NORM_TOLERANCE


class BaseTextEmbedder(ABC):
    """Abstract contract for CPU-local dense text embedding implementations."""

    @property
    @abstractmethod
    def config(self) -> EmbeddingModelConfig:
        """Return immutable model configuration."""

    @abstractmethod
    def count_tokens(
        self,
        text: str,
        *,
        is_query: bool = False,
        use_query_instruction: bool | None = None,
    ) -> int:
        """Count actual model tokens including special-token overhead without truncation."""

    @abstractmethod
    def embed_query(
        self,
        text: str,
        *,
        use_query_instruction: bool | None = None,
    ) -> np.ndarray:
        """Embed a single query string into a L2-normalized float32 vector of shape (D,)."""

    @abstractmethod
    def embed_passages(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Embed an ordered collection of passages into a float32 array of shape (N, D)."""

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """Return model artifact metadata, runtime configuration, and initialization state."""

    def get_artifact_fingerprint(self) -> str:
        """
        Return a deterministic fingerprint identifying the resolved model and
        tokenizer artifacts for passage cache keying.
        """
        cfg = self.config
        return (
            f"meta:{cfg.model_name}:{cfg.hf_repo}@{cfg.revision}:"
            f"{cfg.model_file}:{cfg.precision}:{cfg.embedding_dim}"
        )


def _safe_dist_version(dist_name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None


class FastEmbedTextEmbedder(BaseTextEmbedder):
    """
    Lazy-loaded, offline-first FastEmbed embedder pinned to CPUExecutionProvider.

    Maintains separate instances for ONNX inference and untruncated WordPiece
    token counting so `count_tokens()` works offline without initializing ONNX,
    and oversized inputs are rejected explicitly instead of being truncated at 512.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        hf_repo: str = VALIDATED_HF_REPO,
        revision: str = VALIDATED_MODEL_REVISION,
        model_file: str = VALIDATED_MODEL_FILE,
        precision: str = VALIDATED_ONNX_PRECISION,
        embedding_dim: int = VALIDATED_EMBEDDING_DIM,
        max_tokens: int = VALIDATED_MAX_TOKENS,
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
        use_query_instruction: bool = True,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        providers: Sequence[str] = (DEFAULT_PROVIDER,),
        local_files_only: bool = True,
        default_batch_size: int = DEFAULT_BATCH_SIZE,
        norm_tolerance: float = DEFAULT_NORM_TOLERANCE,
        _model_factory: Optional[Callable[[EmbeddingModelConfig], Any]] = None,
        _tokenizer_factory: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        if isinstance(default_batch_size, bool) or not isinstance(default_batch_size, int) or default_batch_size < 1:
            raise ValueError(f"default_batch_size must be a positive integer, got {default_batch_size!r}.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 3:
            raise ValueError(f"max_tokens must be an integer >= 3, got {max_tokens!r}.")
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 1:
            raise ValueError(f"embedding_dim must be a positive integer, got {embedding_dim!r}.")
        provider_tuple = tuple(str(p) for p in providers if str(p).strip())
        if not provider_tuple:
            raise ValueError("providers must contain at least one execution provider.")

        resolved_cache = Path(os.path.expanduser(str(cache_dir)))
        self._config = EmbeddingModelConfig(
            model_name=model_name,
            hf_repo=hf_repo,
            revision=revision,
            model_file=model_file,
            precision=precision,
            embedding_dim=embedding_dim,
            max_tokens=max_tokens,
            query_instruction=query_instruction,
            use_query_instruction=bool(use_query_instruction),
            cache_dir=resolved_cache,
            providers=provider_tuple,
            local_files_only=bool(local_files_only),
            default_batch_size=default_batch_size,
            norm_tolerance=float(norm_tolerance),
        )
        self._model_factory = _model_factory
        self._tokenizer_factory = _tokenizer_factory
        self._model: Any = None
        self._tokenizer: Any = None
        self._artifact_fingerprint: Optional[str] = None
        self._artifact_fingerprint_dir: Optional[Path] = None
        self._lock = threading.Lock()

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def get_artifact_fingerprint(self) -> str:
        """
        Compute once and memoize a deterministic fingerprint incorporating the
        actual resolved/loaded `.onnx` model file and `tokenizer.json` SHA-256
        digests (without initializing ONNX on warm cache hits).
        """
        if self._artifact_fingerprint is not None:
            return self._artifact_fingerprint

        with self._lock:
            if self._artifact_fingerprint is not None:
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
                    snap_dir = self._resolve_snapshot_dir(require_model_file=True)
                except MissingModelCacheError:
                    if self._model_factory is None and self._config.local_files_only:
                        raise
                    snap_dir = None

            if snap_dir is not None:
                onnx_path = snap_dir / model_file
                tok_path = snap_dir / "tokenizer.json"
                if onnx_path.is_file() and tok_path.is_file():
                    onnx_sha = self._sha256_file(onnx_path)
                    tok_sha = self._sha256_file(tok_path)
                    self._artifact_fingerprint_dir = snap_dir.resolve()
                    self._artifact_fingerprint = (
                        f"files:{self._config.hf_repo}:{snap_dir.name}:"
                        f"onnx={onnx_sha}:tok={tok_sha}"
                    )
                    return self._artifact_fingerprint

            self._artifact_fingerprint_dir = None
            self._artifact_fingerprint = super().get_artifact_fingerprint()
            return self._artifact_fingerprint

    @property
    def config(self) -> EmbeddingModelConfig:
        return self._config

    def _repo_cache_dir(self) -> Path:
        folder = "models--" + self._config.hf_repo.replace("/", "--")
        return self._config.cache_dir / folder

    def _resolve_snapshot_dir(self, *, require_model_file: bool = False) -> Path:
        """
        Resolve the local HuggingFace cache snapshot directory without performing
        any network or Hub API calls.
        """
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

        required_files = ["tokenizer.json"]
        if require_model_file and self._config.model_file:
            required_files.append(self._config.model_file)

        for cand in candidates:
            if all((cand / fname).is_file() for fname in required_files):
                return cand

        raise MissingModelCacheError(
            f"Cached model artifacts {required_files} for '{self._config.model_name}' "
            f"(repo '{self._config.hf_repo}', revision '{self._config.revision}') were not found "
            f"under '{self._config.cache_dir}'. Ensure the offline model cache is populated before "
            f"running with local_files_only=True."
        )

    def _get_tokenizer(self) -> Any:
        """
        Lazily load the standalone untruncated tokenizer directly from the cached
        snapshot's `tokenizer.json` without invoking ONNX or HuggingFace Hub.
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
                except MissingModelCacheError:
                    raise
                except Exception as exc:
                    raise ModelInitializationError(
                        f"Failed to initialize custom tokenizer: {exc}"
                    ) from exc
            else:
                snapshot_dir = self._resolve_snapshot_dir(require_model_file=False)
                tok_path = snapshot_dir / "tokenizer.json"
                try:
                    from tokenizers import Tokenizer

                    tok = Tokenizer.from_file(str(tok_path))
                except Exception as exc:
                    raise ModelInitializationError(
                        f"Failed to load tokenizer from '{tok_path}': {exc}"
                    ) from exc

            # Ensure length measurement is never silently capped at 512 tokens.
            if hasattr(tok, "no_truncation"):
                tok.no_truncation()
            if hasattr(tok, "no_padding"):
                tok.no_padding()

            self._tokenizer = tok
            return self._tokenizer

    def _get_model(self) -> Any:
        """Lazily initialize and reuse the CPU-only FastEmbed model."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            if self._model_factory is not None:
                try:
                    model = self._model_factory(self._config)
                except MissingModelCacheError:
                    raise
                except Exception as exc:
                    raise ModelInitializationError(
                        f"Failed to initialize custom embedding model: {exc}"
                    ) from exc
                self._model = model
                inner_dir = getattr(getattr(model, "model", None), "_model_dir", None)
                if inner_dir and Path(inner_dir).resolve() != self._artifact_fingerprint_dir:
                    self._artifact_fingerprint = None
                return self._model

            if self._config.local_files_only:
                self._resolve_snapshot_dir(require_model_file=True)

            try:
                from fastembed import TextEmbedding

                model = TextEmbedding(
                    model_name=self._config.model_name,
                    cache_dir=str(self._config.cache_dir),
                    providers=list(self._config.providers),
                    local_files_only=self._config.local_files_only,
                )
            except Exception as exc:
                raise ModelInitializationError(
                    f"Failed to initialize FastEmbed model '{self._config.model_name}' "
                    f"(cache_dir='{self._config.cache_dir}', local_files_only={self._config.local_files_only}, "
                    f"providers={list(self._config.providers)}): {exc}"
                ) from exc

            self._model = model
            inner_dir = getattr(getattr(model, "model", None), "_model_dir", None)
            if inner_dir and Path(inner_dir).resolve() != self._artifact_fingerprint_dir:
                self._artifact_fingerprint = None
            return self._model

    def _prepare_query_text(
        self,
        text: str,
        *,
        use_query_instruction: bool | None = None,
    ) -> str:
        """
        Validate a query string and apply the BGE query instruction at most once
        when enabled. Shared between `count_tokens()` and `embed_query()`.
        """
        if not isinstance(text, str):
            raise ValueError(f"Query text must be a str, got {type(text).__name__}.")
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Query text must not be empty or whitespace-only.")

        apply_prefix = (
            self._config.use_query_instruction
            if use_query_instruction is None
            else bool(use_query_instruction)
        )
        if apply_prefix and self._config.query_instruction:
            if cleaned.startswith(self._config.query_instruction):
                return cleaned
            return f"{self._config.query_instruction}{cleaned}"
        return cleaned

    def count_tokens(
        self,
        text: str,
        *,
        is_query: bool = False,
        use_query_instruction: bool | None = None,
    ) -> int:
        """
        Return the exact uncapped token count (including [CLS] and [SEP]) for a
        passage or prepared query using the standalone offline tokenizer.
        """
        if not isinstance(text, str):
            raise ValueError(f"Input text must be a str, got {type(text).__name__}.")

        prepared = (
            self._prepare_query_text(text, use_query_instruction=use_query_instruction)
            if is_query
            else text
        )
        tok = self._get_tokenizer()
        try:
            enc = tok.encode(prepared, add_special_tokens=True)
            ids = enc.ids if hasattr(enc, "ids") else enc
            return int(len(ids))
        except Exception as exc:
            raise ModelInitializationError(f"Tokenizer encoding failed: {exc}") from exc

    def _validate_vectors(
        self,
        raw_vectors: Iterable[Any],
        *,
        expected_count: int,
    ) -> np.ndarray:
        """Verify shape, float32 dtype, finiteness, non-zero norm, and L2 normalization."""
        vec_list = list(raw_vectors)
        if len(vec_list) != expected_count:
            raise EmbeddingValidationError(
                f"Expected {expected_count} embedding vectors, received {len(vec_list)}."
            )
        if expected_count == 0:
            return np.empty((0, self._config.embedding_dim), dtype=np.float32)

        try:
            converted = [np.asarray(v, dtype=np.float32) for v in vec_list]
        except Exception as exc:
            raise EmbeddingValidationError(
                f"Failed to convert returned embeddings to float32 arrays: {exc}"
            ) from exc

        for idx, vec in enumerate(converted):
            if vec.ndim != 1 or vec.shape[0] != self._config.embedding_dim:
                raise EmbeddingValidationError(
                    f"Embedding at index {idx} has shape {vec.shape}; expected "
                    f"({self._config.embedding_dim},)."
                )

        arr = np.stack(converted, axis=0).astype(np.float32, copy=False)
        if arr.shape != (expected_count, self._config.embedding_dim):
            raise EmbeddingValidationError(
                f"Stacked embedding matrix has shape {arr.shape}; expected "
                f"({expected_count}, {self._config.embedding_dim})."
            )

        if not np.isfinite(arr).all():
            raise EmbeddingValidationError("Embedding output contains NaN or Inf values.")

        norms = np.linalg.norm(arr, axis=1)
        if np.any(norms <= 1e-12):
            bad_idx = int(np.where(norms <= 1e-12)[0][0])
            raise EmbeddingValidationError(
                f"Embedding at index {bad_idx} has zero or near-zero norm ({float(norms[bad_idx]):.6e})."
            )

        max_norm_err = float(np.max(np.abs(norms - 1.0)))
        if max_norm_err > self._config.norm_tolerance:
            raise EmbeddingValidationError(
                f"Returned embeddings are not L2-normalized within tolerance "
                f"{self._config.norm_tolerance:.1e} (max |norm - 1| = {max_norm_err:.6e})."
            )
        return arr

    def embed_query(
        self,
        text: str,
        *,
        use_query_instruction: bool | None = None,
    ) -> np.ndarray:
        """
        Validate and embed one query string into a 1-D L2-normalized float32
        vector of shape `(embedding_dim,)`.
        """
        prepared = self._prepare_query_text(
            text, use_query_instruction=use_query_instruction
        )
        token_count = self.count_tokens(
            text, is_query=True, use_query_instruction=use_query_instruction
        )
        if token_count > self._config.max_tokens:
            raise TokenBudgetExceededError(
                f"Query length ({token_count} tokens including special tokens and query prefix) "
                f"exceeds the {self._config.max_tokens}-token limit for '{self._config.model_name}'. "
                f"Shorten the query to fit within {self._config.max_tokens} tokens."
            )

        model = self._get_model()
        try:
            raw = list(model.query_embed(prepared))
        except Exception as exc:
            raise EmbeddingInferenceError(f"Query embedding inference failed: {exc}") from exc

        validated = self._validate_vectors(raw, expected_count=1)
        return validated[0]

    def embed_passages(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> np.ndarray:
        """
        Validate and embed an ordered sequence of passage strings into a 2-D
        L2-normalized float32 matrix of shape `(N, embedding_dim)`. Query
        instructions are never applied to passages.
        """
        if isinstance(texts, (str, bytes)):
            raise ValueError(
                "embed_passages() expects a sequence of strings, not a single str/bytes."
            )
        passages = list(texts)
        if not passages:
            return np.empty((0, self._config.embedding_dim), dtype=np.float32)

        eff_batch_size = (
            self._config.default_batch_size if batch_size is None else batch_size
        )
        if (
            isinstance(eff_batch_size, bool)
            or not isinstance(eff_batch_size, int)
            or eff_batch_size < 1
        ):
            raise ValueError(
                f"batch_size must be a positive integer, got {eff_batch_size!r}."
            )

        for idx, passage in enumerate(passages):
            if not isinstance(passage, str) or not passage.strip():
                raise ValueError(
                    f"Passage at index {idx} must be a non-empty, non-whitespace string."
                )
            token_count = self.count_tokens(passage, is_query=False)
            if token_count > self._config.max_tokens:
                raise TokenBudgetExceededError(
                    f"Passage at index {idx} has {token_count} tokens (including special tokens), "
                    f"exceeding the {self._config.max_tokens}-token limit for '{self._config.model_name}'. "
                    f"Window or split the passage before embedding."
                )

        model = self._get_model()
        try:
            raw = list(model.passage_embed(passages, batch_size=eff_batch_size))
        except Exception as exc:
            raise EmbeddingInferenceError(
                f"Passage embedding inference failed: {exc}"
            ) from exc

        return self._validate_vectors(raw, expected_count=len(passages))

    def get_metadata(self) -> Dict[str, Any]:
        """Return validated model artifact metadata and live component initialization state."""
        return {
            "model_name": self._config.model_name,
            "hf_repo": self._config.hf_repo,
            "revision": self._config.revision,
            "model_file": self._config.model_file,
            "precision": self._config.precision,
            "embedding_dim": self._config.embedding_dim,
            "max_tokens": self._config.max_tokens,
            "query_instruction": self._config.query_instruction,
            "use_query_instruction": self._config.use_query_instruction,
            "cache_dir": str(self._config.cache_dir),
            "providers": list(self._config.providers),
            "local_files_only": self._config.local_files_only,
            "default_batch_size": self._config.default_batch_size,
            "norm_tolerance": self._config.norm_tolerance,
            "model_initialized": self._model is not None,
            "tokenizer_initialized": self._tokenizer is not None,
            "runtime_versions": {
                "fastembed": _safe_dist_version("fastembed"),
                "onnxruntime": _safe_dist_version("onnxruntime"),
                "tokenizers": _safe_dist_version("tokenizers"),
                "huggingface_hub": _safe_dist_version("huggingface-hub"),
                "numpy": np.__version__,
            },
        }
