"""
Persistent local CPU passage-embedding cache for PaperTrail AI.

Stores validated 1-D `float32` passage vectors on disk under
`~/.cache/papertrail-ai/embeddings/` (outside Git) using SHA-256 keys derived
from exact window text, model artifact/revision identity, tokenizer identity,
passage-affecting config, and windowing schema version — deliberately excluding
query-only (`use_query_instruction`, `query_instruction`) and runtime-only
settings (`default_batch_size`, `cache_dir`, `local_files_only`). Uses `.npy`
serialization with `allow_pickle=False` and atomic file replacement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from utils.embedding_windows import EmbeddingWindow, WindowConfig
from utils.embeddings import BaseTextEmbedder


EMBEDDING_CACHE_SCHEMA_VERSION = "1.0"
DEFAULT_EMBEDDING_CACHE_DIR = Path.home() / ".cache" / "papertrail-ai" / "embeddings"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_artifact_fingerprint(embedder: BaseTextEmbedder) -> str:
    """
    Resolve and memoize the passage artifact fingerprint from `embedder`
    (reflecting resolved/loaded on-disk `.onnx` and `tokenizer.json` files when
    present, or deterministic metadata fallback for in-memory test doubles).
    """
    return embedder.get_artifact_fingerprint()


def build_passage_cache_key(
    text: str,
    embedder: BaseTextEmbedder,
    *,
    window_config: Optional[WindowConfig] = None,
    tokenizer_identity: Optional[str] = None,
    artifact_fingerprint: Optional[str] = None,
) -> str:
    """
    Compute a deterministic SHA-256 cache key for a single passage/window string.

    Includes resolved model/tokenizer artifact identity plus passage-affecting
    config/windowing fields, and excludes query-only or runtime-only settings
    (`use_query_instruction`, `query_instruction`, `default_batch_size`,
    `cache_dir`, `local_files_only`).
    """
    cfg = embedder.config
    art_fp = (
        artifact_fingerprint
        if artifact_fingerprint is not None
        else (
            tokenizer_identity
            if tokenizer_identity is not None
            else _resolve_artifact_fingerprint(embedder)
        )
    )
    payload = {
        "cache_schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "text_sha256": _sha256_text(text),
        "model": {
            "model_name": cfg.model_name,
            "hf_repo": cfg.hf_repo,
            "revision": cfg.revision,
            "model_file": cfg.model_file,
            "precision": cfg.precision,
            "embedding_dim": int(cfg.embedding_dim),
            "max_tokens": int(cfg.max_tokens),
            "norm_tolerance": float(cfg.norm_tolerance),
        },
        "artifact_fingerprint": art_fp,
        "window_config": (
            window_config.to_cache_dict() if window_config is not None else None
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class PassageCacheResult:
    """Result matrix and hit/miss/corruption diagnostics for cached passage embedding."""

    embeddings: np.ndarray
    total_items: int
    cache_hits: int
    cache_misses: int
    unique_inferred: int
    duplicate_items: int
    corrupted_entries: int
    inference_calls: int
    cache_keys: List[str]
    events: List[str] = field(default_factory=list)


class PassageEmbeddingCache:
    """
    Disk-backed local `.npy` cache for passage embeddings with safe atomic writes,
    strict vector validation, duplicate-in-batch collapsing, and corruption recovery.
    """

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_EMBEDDING_CACHE_DIR,
        *,
        enabled: bool = True,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.cache_dir: Path = Path(os.path.expanduser(str(cache_dir)))

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.npy"

    def _try_read_valid_vector(
        self,
        key: str,
        *,
        embedding_dim: int,
        norm_tolerance: float,
    ) -> tuple[Optional[np.ndarray], Optional[str]]:
        """
        Attempt to load and strictly validate a cached vector without pickle.
        Returns `(vector, None)` on valid hit, `(None, None)` on miss, or
        `(None, corruption_reason)` when corrupted/incompatible.
        """
        path = self._entry_path(key)
        if not path.is_file():
            return None, None
        try:
            with path.open("rb") as fh:
                arr = np.load(fh, allow_pickle=False)
        except Exception as exc:
            path.unlink(missing_ok=True)
            return None, f"Corrupted cache entry '{key[:12]}' removed (read error: {exc})"

        if not isinstance(arr, np.ndarray) or arr.dtype != np.float32:
            path.unlink(missing_ok=True)
            dtype_str = getattr(arr, "dtype", type(arr).__name__)
            return None, f"Incompatible cache entry '{key[:12]}' removed (dtype={dtype_str})"

        if arr.shape != (embedding_dim,):
            path.unlink(missing_ok=True)
            return None, (
                f"Incompatible cache entry '{key[:12]}' removed "
                f"(shape={arr.shape}, expected=({embedding_dim},))"
            )

        if not np.isfinite(arr).all():
            path.unlink(missing_ok=True)
            return None, f"Corrupted cache entry '{key[:12]}' removed (non-finite values)"

        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12 or abs(norm - 1.0) > norm_tolerance:
            path.unlink(missing_ok=True)
            return None, f"Corrupted cache entry '{key[:12]}' removed (invalid norm={norm:.6f})"

        return arr.astype(np.float32, copy=False), None

    def _write_atomic(self, key: str, vec: np.ndarray) -> None:
        """Atomically write a validated 1-D float32 vector via temp file + fsync + replace."""
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[Path] = None
        try:
            fd, raw_tmp = tempfile.mkstemp(
                prefix=f".{key[:8]}_", suffix=".tmp", dir=str(path.parent)
            )
            tmp_path = Path(raw_tmp)
            with os.fdopen(fd, "wb") as fh:
                np.save(fh, vec.astype(np.float32, copy=False), allow_pickle=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp_path), str(path))
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def embed_texts(
        self,
        texts: Sequence[str],
        embedder: BaseTextEmbedder,
        *,
        window_config: Optional[WindowConfig] = None,
        batch_size: Optional[int] = None,
    ) -> PassageCacheResult:
        """
        Return ordered L2-normalized `(N, D)` float32 embeddings for `texts`,
        reading valid entries from disk and calling `embedder.embed_passages()`
        only for unique cache misses.
        """
        if isinstance(texts, (str, bytes)):
            raise ValueError("embed_texts() expects a sequence of strings, not str/bytes.")
        items = list(texts)
        dim = int(embedder.config.embedding_dim)
        norm_tol = float(embedder.config.norm_tolerance)

        if not items:
            return PassageCacheResult(
                embeddings=np.empty((0, dim), dtype=np.float32),
                total_items=0,
                cache_hits=0,
                cache_misses=0,
                unique_inferred=0,
                duplicate_items=0,
                corrupted_entries=0,
                inference_calls=0,
                cache_keys=[],
                events=[],
            )

        for idx, text in enumerate(items):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Passage at index {idx} must be a non-empty, non-whitespace string."
                )

        artifact_fp = _resolve_artifact_fingerprint(embedder)
        item_keys = [
            build_passage_cache_key(
                text,
                embedder,
                window_config=window_config,
                artifact_fingerprint=artifact_fp,
            )
            for text in items
        ]

        resolved_by_key: Dict[str, np.ndarray] = {}
        miss_keys: List[str] = []
        miss_texts: List[str] = []
        seen_miss_keys = set()
        events: List[str] = []
        cache_hits = 0
        cache_misses = 0
        corrupted = 0

        # Resolve per-item hits/misses while collapsing duplicate texts cleanly.
        unique_disk_cache: Dict[str, Optional[np.ndarray]] = {}
        for text, key in zip(items, item_keys):
            if key in resolved_by_key:
                cache_hits += 1
                continue

            if self.enabled:
                if key not in unique_disk_cache:
                    vec, err = self._try_read_valid_vector(
                        key, embedding_dim=dim, norm_tolerance=norm_tol
                    )
                    unique_disk_cache[key] = vec
                    if err is not None:
                        corrupted += 1
                        events.append(err)
                cached_vec = unique_disk_cache[key]
                if cached_vec is not None:
                    resolved_by_key[key] = cached_vec
                    cache_hits += 1
                    continue

            cache_misses += 1
            if key not in seen_miss_keys:
                seen_miss_keys.add(key)
                miss_keys.append(key)
                miss_texts.append(text)

        inference_calls = 0
        if miss_texts:
            miss_mat = embedder.embed_passages(miss_texts, batch_size=batch_size)
            inference_calls = 1
            for m_key, m_vec in zip(miss_keys, miss_mat):
                resolved_by_key[m_key] = m_vec
                if self.enabled:
                    self._write_atomic(m_key, m_vec)

        ordered = np.stack([resolved_by_key[k] for k in item_keys], axis=0).astype(
            np.float32, copy=False
        )
        duplicate_items = len(items) - len(set(item_keys))
        return PassageCacheResult(
            embeddings=ordered,
            total_items=len(items),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            unique_inferred=len(miss_texts),
            duplicate_items=duplicate_items,
            corrupted_entries=corrupted,
            inference_calls=inference_calls,
            cache_keys=item_keys,
            events=events,
        )

    def embed_windows(
        self,
        windows: Sequence[EmbeddingWindow],
        embedder: BaseTextEmbedder,
        *,
        window_config: Optional[WindowConfig] = None,
        batch_size: Optional[int] = None,
    ) -> PassageCacheResult:
        """Embed an ordered sequence of `EmbeddingWindow` instances via disk cache."""
        texts = [w.text for w in windows]
        return self.embed_texts(
            texts,
            embedder,
            window_config=window_config,
            batch_size=batch_size,
        )

    def disk_usage_bytes(self) -> int:
        """Return total size in bytes of `.npy` files under `cache_dir`."""
        if not self.cache_dir.exists():
            return 0
        return sum(
            p.stat().st_size
            for p in self.cache_dir.rglob("*.npy")
            if p.is_file()
        )
