"""
Query-level retrieval relevance gating for PaperTrail AI (Milestone 5E).

Evaluates the maximum raw cross-encoder logit across the complete pre-MMR
Stage-2 scored candidate pool to decide whether retrieved evidence passes a
configured minimum relevance threshold or should be rejected cleanly before
downstream diversity selection and synthesis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Literal, Optional, Sequence

import numpy as np

DEFAULT_RELEVANCE_THRESHOLD: float = -3.0

GateDecisionType = Literal[
    "allow",
    "reject_low_relevance",
    "reject_empty_pool",
    "disabled",
]


class RelevanceGateError(ValueError):
    """Base error raised for invalid relevance gate configuration or inputs."""


class RelevanceGateValidationError(RelevanceGateError):
    """Raised when thresholds, booleans, or candidate logits fail validation."""


def validate_gate_bool(name: str, value: Any) -> bool:
    """Validate an explicit boolean flag without silent truthy/numeric coercion."""
    if not isinstance(value, (bool, np.bool_)):
        raise RelevanceGateValidationError(
            f"{name} must be a bool, got {type(value).__name__} ({value!r})."
        )
    return bool(value)


def validate_finite_logit(name: str, value: Any) -> float:
    """
    Validate that a threshold or cross-encoder logit is a finite real number.

    Explicitly rejects `bool` / `np.bool_` (since `bool` subclasses `int`),
    non-numeric types, `NaN`, `+inf`, and `-inf`.
    """
    if isinstance(value, (bool, np.bool_)):
        raise RelevanceGateValidationError(
            f"{name} must be a finite numeric value, got bool ({value!r})."
        )
    if not isinstance(value, (int, float, np.number)):
        raise RelevanceGateValidationError(
            f"{name} must be a finite numeric value, got {type(value).__name__} ({value!r})."
        )
    val = float(value)
    if not math.isfinite(val):
        raise RelevanceGateValidationError(
            f"{name} must be finite (not NaN or +/-inf), got {value!r}."
        )
    return val


@dataclass(frozen=True)
class RelevanceGateConfig:
    """Immutable configuration for retrieval-level cross-encoder gating."""

    enabled: bool = True
    threshold: float = DEFAULT_RELEVANCE_THRESHOLD

    def __post_init__(self) -> None:
        eff_enabled = validate_gate_bool("enabled", self.enabled)
        eff_threshold = validate_finite_logit("threshold", self.threshold)
        object.__setattr__(self, "enabled", eff_enabled)
        object.__setattr__(self, "threshold", eff_threshold)


@dataclass(frozen=True)
class RelevanceGateDecision:
    """Stateless audit record for a single query's retrieval relevance gate check."""

    enabled: bool
    passed: bool
    decision: GateDecisionType
    reason: str
    max_raw_logit: Optional[float]
    applied_threshold: Optional[float]
    candidate_count: int
    min_raw_logit: Optional[float] = None


@dataclass(frozen=True)
class GatedRetrievalResult:
    """
    Stateless wrapper returned by `RerankedChunkRetriever.retrieve_with_gate()`
    preserving post-gate selected hits, gate audit metadata, and the full
    pre-gate Stage-2 scored candidate pool.
    """

    hits: List[Any]
    gate_decision: RelevanceGateDecision
    raw_scored_pool: List[Any]
    scope_result: Optional[Any] = None


def extract_raw_cross_encoder_logit(candidate: Any) -> float:
    """
    Extract and validate the raw cross-encoder logit from a scored candidate.

    Uses `rerank_score` when populated (raw Stage-2 cross-encoder logit) or
    falls back to `score` when constructing pre-MMR Stage-2 hits; never reads
    MMR `selection_score`, normalized relevance, Stage-1 RRF, or BGE similarity.
    """
    raw = getattr(candidate, "rerank_score", None)
    field_name = "candidate.rerank_score"
    if raw is None:
        raw = getattr(candidate, "score", None)
        field_name = "candidate.score"
    return validate_finite_logit(field_name, raw)


def evaluate_relevance_gate(
    scored_pool: Sequence[Any],
    config: Optional[RelevanceGateConfig],
) -> RelevanceGateDecision:
    """
    Evaluate retrieval relevance strictly from the maximum raw cross-encoder
    logit across the complete pre-MMR candidate pool.

    Always validates every candidate logit even when the gate is disabled so
    corrupt non-finite scores never masquerade as normal retrieval.
    """
    if config is not None and not isinstance(config, RelevanceGateConfig):
        raise RelevanceGateValidationError(
            f"config must be RelevanceGateConfig or None, got {type(config).__name__}."
        )

    raw_logits: List[float] = [
        extract_raw_cross_encoder_logit(cand) for cand in scored_pool
    ]
    cand_count = len(raw_logits)
    max_logit: Optional[float] = max(raw_logits) if raw_logits else None
    min_logit: Optional[float] = min(raw_logits) if raw_logits else None

    if config is None or not config.enabled:
        return RelevanceGateDecision(
            enabled=False,
            passed=True,
            decision="disabled",
            reason=(
                "Relevance gate disabled; passing candidate pool unchanged."
                if cand_count > 0
                else "Relevance gate disabled (empty candidate pool)."
            ),
            max_raw_logit=max_logit,
            applied_threshold=None,
            candidate_count=cand_count,
            min_raw_logit=min_logit,
        )

    thr = float(config.threshold)
    if cand_count == 0 or max_logit is None:
        return RelevanceGateDecision(
            enabled=True,
            passed=False,
            decision="reject_empty_pool",
            reason=(
                f"Rejected: candidate pool is empty before relevance gating "
                f"(threshold={thr:.4f})."
            ),
            max_raw_logit=None,
            applied_threshold=thr,
            candidate_count=0,
            min_raw_logit=None,
        )

    if max_logit >= thr:
        return RelevanceGateDecision(
            enabled=True,
            passed=True,
            decision="allow",
            reason=(
                f"Passed: max raw cross-encoder logit {max_logit:.4f} >= "
                f"threshold {thr:.4f} across {cand_count} candidates."
            ),
            max_raw_logit=max_logit,
            applied_threshold=thr,
            candidate_count=cand_count,
            min_raw_logit=min_logit,
        )

    return RelevanceGateDecision(
        enabled=True,
        passed=False,
        decision="reject_low_relevance",
        reason=(
            f"Rejected: max raw cross-encoder logit {max_logit:.4f} < "
            f"threshold {thr:.4f} across {cand_count} candidates."
        ),
        max_raw_logit=max_logit,
        applied_threshold=thr,
        candidate_count=cand_count,
        min_raw_logit=min_logit,
    )
