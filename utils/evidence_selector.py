"""
Post-reranking evidence selection (MMR, page redundancy, and document coverage).

Operates exclusively on the complete cross-encoder-scored parent candidate pool
(before top-k truncation) using pre-cached BGE window vectors indexed by
`id(parent_chunk)`—introducing zero additional neural inference calls.

All selection scores (`selection_score`, `norm_relevance`, `redundancy_penalty`,
`page_penalty`, `doc_coverage_bonus`) are stored strictly separately from raw
cross-encoder logits (`rerank_score`) so downstream relevance gating stays
uncorrupted and strict `top_k=6 == top_k=10[:6]` prefix consistency holds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

import numpy as np

from utils.pdf_parser import ParsedChunk

if TYPE_CHECKING:
    from utils.reranker import RerankRetrievalHit


DEFAULT_MMR_LAMBDA = 0.75
DEFAULT_PAGE_REDUNDANCY_PENALTY = 0.15
DEFAULT_DOC_COVERAGE_BONUS = 0.25

# Common academic/NLP terms excluded from automatic single-token paper aliases so
# generic topic queries never falsely match specific documents.
_GENERIC_TITLE_TERMS: frozenset[str] = frozenset(
    {
        "abstract",
        "analysis",
        "approach",
        "approaches",
        "architecture",
        "architectures",
        "attention",
        "based",
        "benchmark",
        "classification",
        "deep",
        "document",
        "documents",
        "efficient",
        "encoder",
        "encoders",
        "evaluation",
        "fast",
        "for",
        "from",
        "general",
        "graph",
        "graphs",
        "hierarchical",
        "improved",
        "introduction",
        "language",
        "large",
        "learning",
        "linear",
        "long",
        "longer",
        "mechanism",
        "mechanisms",
        "method",
        "methods",
        "model",
        "models",
        "multi",
        "neural",
        "network",
        "networks",
        "paper",
        "pretraining",
        "pre",
        "representation",
        "representations",
        "retrieval",
        "scaling",
        "self",
        "sequence",
        "sequences",
        "sparse",
        "study",
        "survey",
        "task",
        "tasks",
        "text",
        "the",
        "training",
        "transformer",
        "transformers",
        "understanding",
        "via",
        "with",
    }
)


def _validate_unit_interval(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be within [0.0, 1.0], got {value!r}.")
    return val


def _validate_non_negative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float >= 0.0, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}.")
    return val


def _fold_text_basic(text: str) -> str:
    """Fold diacritics/ligatures gently and strip English possessives for scope matching."""
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_ish = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    low = ascii_ish.lower()
    low = re.sub(r"[\u2019']s\b", "", low)
    return low


def _tokenize_alpha(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", _fold_text_basic(text))


def canonical_document_key(chunk: ParsedChunk) -> str:
    """Return a stable document identity key from chunk provenance."""
    sha = (chunk.doc_sha256 or "").strip()
    if sha:
        return f"sha256:{sha}"
    title = (chunk.paper_title or "").strip()
    if title:
        return f"title:{title}"
    return f"obj:{id(chunk)}"


def build_parent_similarity_vectors(
    chunks: Sequence[ParsedChunk],
    dense_retriever: Any,
) -> Dict[int, np.ndarray]:
    """
    Build L2-normalized parent-level semantic vectors strictly from existing
    prebuilt BGE window embeddings indexed by `id(parent_chunk)`—never invoking
    neural inference and remaining invariant to post-hoc adaptive windowing.

    Choice justification: Using the L2-normalized mean over each parent's prebuilt
    window matrix rows provides an exact O(d) parent vector for both single-window
    (~84% of Dev parents) and multi-window parents without touching `adaptive_rewindowed`
    IDs or adding pairwise multi-window overhead during greedy MMR.
    """
    if dense_retriever is None:
        return {}
    windows = getattr(dense_retriever, "windows", None)
    matrix = getattr(dense_retriever, "window_matrix", None)
    if not windows or matrix is None or getattr(matrix, "shape", (0,))[0] == 0:
        return {}
    if len(windows) != int(matrix.shape[0]):
        raise ValueError(
            f"Dense retriever windows length ({len(windows)}) mismatches window_matrix "
            f"rows ({matrix.shape[0]})."
        )

    rows_by_pid: Dict[int, List[int]] = {}
    for w_idx, win in enumerate(windows):
        rows_by_pid.setdefault(id(win.parent_chunk), []).append(w_idx)

    allowed_pids = {id(ch) for ch in chunks} if chunks else set(rows_by_pid.keys())
    vectors: Dict[int, np.ndarray] = {}
    for pid, row_indices in rows_by_pid.items():
        if pid not in allowed_pids:
            continue
        sub = np.asarray(matrix[row_indices], dtype=np.float32)
        mean_vec = sub.mean(axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 1e-12 and math.isfinite(norm):
            vectors[pid] = np.ascontiguousarray(mean_vec / norm, dtype=np.float32)
    return vectors


@dataclass(frozen=True)
class DocumentProfile:
    """Corpus-agnostic document metadata used for optional scope detection."""

    doc_key: str
    paper_title: str = ""
    filename_stem: Optional[str] = None
    doc_id: Optional[str] = None
    header_text: str = ""


@dataclass(frozen=True)
class DocumentScopeResult:
    """Transparent result of query-time document scope resolution."""

    mode: str  # "explicit", "multi_doc", "single_doc", "none", "ambiguous"
    matched_doc_keys: Tuple[str, ...]
    coverage_target_keys: Tuple[str, ...]  # Non-empty only when >= 2 docs should be covered
    matched_aliases: Dict[str, Tuple[str, ...]]
    source: str  # "explicit_override" or "automatic_metadata"


@dataclass(frozen=True)
class EvidenceSelectorConfig:
    """Immutable post-reranking diversity and document coverage configuration."""

    lambda_mmr: float = DEFAULT_MMR_LAMBDA
    page_penalty: float = DEFAULT_PAGE_REDUNDANCY_PENALTY
    doc_coverage_bonus: float = DEFAULT_DOC_COVERAGE_BONUS
    enable_doc_scope_detection: bool = True

    def __post_init__(self) -> None:
        _validate_unit_interval("lambda_mmr", self.lambda_mmr)
        _validate_non_negative("page_penalty", self.page_penalty)
        _validate_non_negative("doc_coverage_bonus", self.doc_coverage_bonus)


class DocumentScopeDetector:
    """
    Corpus-agnostic query-time document scope detector.

    Extracts discriminative aliases strictly from corpus metadata (title prefixes
    before `:`, unique capitalized/acronym tokens, and optional filename stems /
    explicit doc_ids), pruning any term shared across multiple documents.
    When an upstream planner supplies `requested_doc_ids`, explicit overrides
    take precedence cleanly. Single-document, absent, or ambiguous queries leave
    `coverage_target_keys = ()` so multi-doc bonuses never misfire.
    """

    def __init__(self, profiles: Sequence[DocumentProfile]) -> None:
        self._profiles: Dict[str, DocumentProfile] = {}
        self._id_lookup: Dict[str, str] = {}
        raw_aliases: Dict[str, Set[str]] = {}

        for prof in profiles:
            self._profiles[prof.doc_key] = prof
            self._id_lookup[prof.doc_key.lower()] = prof.doc_key
            if prof.doc_id:
                self._id_lookup[prof.doc_id.strip().lower()] = prof.doc_key
            if prof.filename_stem:
                self._id_lookup[prof.filename_stem.strip().lower()] = prof.doc_key
            raw_aliases[prof.doc_key] = self._extract_candidate_aliases(prof)

        # Prune any alias claimed by >= 2 distinct documents so generic overlap stays safe.
        claim_counts: Dict[str, int] = {}
        for aliases in raw_aliases.values():
            for al in aliases:
                claim_counts[al] = claim_counts.get(al, 0) + 1

        self._aliases_by_doc: Dict[str, Tuple[str, ...]] = {
            doc_key: tuple(sorted(al for al in aliases if claim_counts.get(al, 0) == 1))
            for doc_key, aliases in raw_aliases.items()
        }

    @staticmethod
    def build_from_chunks(
        chunks: Sequence[ParsedChunk],
        doc_metadata_by_key: Optional[Dict[str, Dict[str, Optional[str]]]] = None,
    ) -> "DocumentScopeDetector":
        first_chunk_by_key: Dict[str, ParsedChunk] = {}
        for ch in chunks:
            dk = canonical_document_key(ch)
            if dk not in first_chunk_by_key:
                first_chunk_by_key[dk] = ch

        profiles: List[DocumentProfile] = []
        meta_map = doc_metadata_by_key or {}
        for dk, ch in first_chunk_by_key.items():
            extra = meta_map.get(dk, {})
            profiles.append(
                DocumentProfile(
                    doc_key=dk,
                    paper_title=(extra.get("paper_title") or ch.paper_title or "").strip(),
                    filename_stem=extra.get("filename_stem"),
                    doc_id=extra.get("doc_id"),
                    header_text=ch.text[:240],
                )
            )
        return DocumentScopeDetector(profiles)

    @staticmethod
    def _extract_candidate_aliases(prof: DocumentProfile) -> Set[str]:
        aliases: Set[str] = set()
        title = (prof.paper_title or "").strip()
        if not title and prof.header_text:
            title = prof.header_text.splitlines()[0].strip()

        if prof.filename_stem:
            stem_toks = [
                t for t in _tokenize_alpha(prof.filename_stem) if len(t) >= 3 and t not in _GENERIC_TITLE_TERMS
            ]
            if stem_toks:
                phrase = " ".join(stem_toks)
                aliases.add(phrase)
                joined = "".join(stem_toks)
                if len(joined) >= 4 and joined not in _GENERIC_TITLE_TERMS:
                    aliases.add(joined)

        if prof.doc_id:
            id_toks = [t for t in _tokenize_alpha(prof.doc_id) if len(t) >= 3 and t not in _GENERIC_TITLE_TERMS]
            if id_toks:
                aliases.add(" ".join(id_toks))
                aliases.add("".join(id_toks))

        if title:
            # Prefer distinctive title prefix before ':' or em-dash / ' - ' (standard ML/NLP naming).
            head = re.split(r":|\s+[\u2014-]\s+", title, maxsplit=1)[0].strip()
            head_toks = _tokenize_alpha(head)
            if 1 <= len(head_toks) <= 5 and head != title:
                non_gen = [t for t in head_toks if t not in _GENERIC_TITLE_TERMS]
                if len(head_toks) == 1:
                    tok = head_toks[0]
                    if len(tok) >= 3 and tok not in _GENERIC_TITLE_TERMS:
                        aliases.add(tok)
                elif non_gen:
                    phrase = " ".join(head_toks)
                    if len(phrase) >= 5:
                        aliases.add(phrase)
                    joined = "".join(head_toks)
                    if len(joined) >= 4 and joined not in _GENERIC_TITLE_TERMS:
                        aliases.add(joined)

            # Fallback/addition for titles without ':' or with acronyms (e.g., BERT, XLNet, LED).
            raw_words = re.findall(r"[A-Za-z0-9-]+", title)
            for rw in raw_words:
                folded = "".join(_tokenize_alpha(rw))
                is_acronym_or_camel = (
                    len(rw) >= 3
                    and (rw.isupper() or any(c.isupper() for c in rw[1:]))
                )
                if is_acronym_or_camel and len(folded) >= 3 and folded not in _GENERIC_TITLE_TERMS:
                    aliases.add(folded)

            if not aliases:
                title_toks = [
                    t for t in _tokenize_alpha(title) if len(t) >= 5 and t not in _GENERIC_TITLE_TERMS
                ]
                for tok in title_toks[:3]:
                    aliases.add(tok)

        return aliases

    def detect(
        self,
        query: str,
        *,
        requested_doc_ids: Optional[Sequence[str]] = None,
    ) -> DocumentScopeResult:
        """
        Resolve query document scope either from explicit planner/user overrides
        or automatically from query tokens matched against unique corpus aliases.
        """
        if requested_doc_ids is not None:
            resolved: List[str] = []
            seen: Set[str] = set()
            for raw in requested_doc_ids:
                key = str(raw).strip()
                if not key:
                    continue
                canonical = self._id_lookup.get(key.lower())
                if canonical is None:
                    # Also support matching bare 64-char SHA or sha256: prefix.
                    canonical = self._id_lookup.get(f"sha256:{key.lower()}")
                if canonical is None:
                    raise ValueError(
                        f"Unknown requested document identifier {raw!r}; known keys/ids: "
                        f"{sorted(self._profiles.keys())}."
                    )
                if canonical not in seen:
                    seen.add(canonical)
                    resolved.append(canonical)

            target_keys = tuple(resolved) if len(resolved) >= 2 else ()
            mode = (
                "explicit"
                if len(resolved) >= 2
                else ("single_doc" if len(resolved) == 1 else "none")
            )
            return DocumentScopeResult(
                mode=mode,
                matched_doc_keys=tuple(resolved),
                coverage_target_keys=target_keys,
                matched_aliases={dk: ("<explicit>",) for dk in resolved},
                source="explicit_override",
            )

        q_toks = _tokenize_alpha(query or "")
        if not q_toks:
            return DocumentScopeResult(
                mode="none",
                matched_doc_keys=(),
                coverage_target_keys=(),
                matched_aliases={},
                source="automatic_metadata",
            )

        q_unigrams = set(q_toks)
        q_ngrams: Set[str] = set(q_toks)
        for n in range(2, min(6, len(q_toks) + 1)):
            for i in range(len(q_toks) - n + 1):
                q_ngrams.add(" ".join(q_toks[i : i + n]))
                q_ngrams.add("".join(q_toks[i : i + n]))

        matched_aliases: Dict[str, Tuple[str, ...]] = {}
        for doc_key, aliases in self._aliases_by_doc.items():
            hits = tuple(
                al for al in aliases if (al in q_unigrams or al in q_ngrams)
            )
            if hits:
                matched_aliases[doc_key] = hits

        matched_keys = tuple(
            dk for dk in self._profiles.keys() if dk in matched_aliases
        )
        if len(matched_keys) >= 2:
            return DocumentScopeResult(
                mode="multi_doc",
                matched_doc_keys=matched_keys,
                coverage_target_keys=matched_keys,
                matched_aliases=matched_aliases,
                source="automatic_metadata",
            )
        if len(matched_keys) == 1:
            return DocumentScopeResult(
                mode="single_doc",
                matched_doc_keys=matched_keys,
                coverage_target_keys=(),
                matched_aliases=matched_aliases,
                source="automatic_metadata",
            )
        return DocumentScopeResult(
            mode="none",
            matched_doc_keys=(),
            coverage_target_keys=(),
            matched_aliases={},
            source="automatic_metadata",
        )


def select_diverse_evidence(
    query: str,
    scored_pool: Sequence["RerankRetrievalHit"],
    *,
    top_k: int,
    config: Optional[EvidenceSelectorConfig] = None,
    parent_vectors_by_id: Optional[Dict[int, np.ndarray]] = None,
    scope_detector: Optional[DocumentScopeDetector] = None,
    requested_doc_ids: Optional[Sequence[str]] = None,
) -> Tuple[List["RerankRetrievalHit"], DocumentScopeResult]:
    """
    Deterministically select up to `top_k` parent hits from the complete
    Stage-2 scored pool using greedy MMR + soft page penalty + query-aware
    document coverage bonus.

    Mathematical objective for candidate c given selected set S:
        selection_score(c | S) =
            lambda_mmr * norm_rel(c)
          - (1 - lambda_mmr) * max_{s in S} clip(dot(v_c, v_s), 0.0, 1.0)
          - page_penalty * count_selected(doc(c), page(c))   [if page is not None]
          + doc_coverage_bonus                                [if doc(c) in uncovered target docs]

    Crucial invariants:
    - `norm_rel(c)` is min-max normalized ONCE over the full `scored_pool`
      (never over `top_k`), ensuring every component is independent of `top_k`
      and `top_k=6 == top_k=10[:6]` prefix consistency holds strictly.
    - `rerank_score` (raw cross-encoder logit) is never mutated or overwritten.
    - Exact `selection_score` ties break stably by `(-rerank_score, parent_index)`.
    """
    from dataclasses import replace

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

    cfg = config or EvidenceSelectorConfig()
    pool = list(scored_pool)
    if scope_detector is not None and (cfg.enable_doc_scope_detection or requested_doc_ids is not None):
        scope = scope_detector.detect(query, requested_doc_ids=requested_doc_ids)
    elif requested_doc_ids is not None:
        # Build ephemeral detector over pool chunks if explicit IDs were supplied.
        scope = DocumentScopeDetector.build_from_chunks([h.chunk for h in pool]).detect(
            query, requested_doc_ids=requested_doc_ids
        )
    else:
        scope = DocumentScopeResult(
            mode="none",
            matched_doc_keys=(),
            coverage_target_keys=(),
            matched_aliases={},
            source="disabled",
        )

    if not pool:
        return [], scope

    # Normalize raw cross-encoder logits once over the COMPLETE Stage-2 pool.
    logits = [float(getattr(h, "rerank_score", h.score)) for h in pool]
    max_logit = max(logits)
    min_logit = min(logits)
    span = max_logit - min_logit
    if span <= 1e-12:
        norm_rels = [1.0 for _ in logits]
    else:
        norm_rels = [(sc - min_logit) / span for sc in logits]

    vecs = parent_vectors_by_id or {}
    target_doc_set = set(scope.coverage_target_keys)
    eff_doc_bonus = cfg.doc_coverage_bonus if len(target_doc_set) >= 2 else 0.0

    n = len(pool)
    remaining_indices = list(range(n))
    selected_indices: List[int] = []
    selected_results: List[RerankRetrievalHit] = []

    covered_docs: Set[str] = set()
    page_counts: Dict[Tuple[str, int], int] = {}
    max_sim_to_selected: List[float] = [0.0] * n

    doc_keys = [canonical_document_key(h.chunk) for h in pool]
    target_limit = min(top_k, n)

    for sel_rank in range(1, target_limit + 1):
        best_pos = -1
        best_sort_key: Optional[Tuple[float, float, int]] = None
        best_components: Optional[Tuple[float, float, float, float, float]] = None

        for pos, idx in enumerate(remaining_indices):
            hit = pool[idx]
            nrel = norm_rels[idx]
            red = max_sim_to_selected[idx] if selected_indices else 0.0

            dkey = doc_keys[idx]
            raw_page = getattr(hit.chunk, "page_number", None)
            p_cnt = 0
            if raw_page is not None:
                p_cnt = page_counts.get((dkey, int(raw_page)), 0)
            p_pen = cfg.page_penalty * float(p_cnt)

            d_bon = (
                eff_doc_bonus
                if (eff_doc_bonus > 0.0 and dkey in target_doc_set and dkey not in covered_docs)
                else 0.0
            )

            mmr_rel = cfg.lambda_mmr * nrel
            mmr_red = (1.0 - cfg.lambda_mmr) * red
            sel_score = float(mmr_rel - mmr_red - p_pen + d_bon)

            # Negate sel_score and rerank_score so smaller tuple = better candidate;
            # parent_index breaks exact ties deterministically.
            raw_rerank = float(getattr(hit, "rerank_score", hit.score))
            cand_key = (-sel_score, -raw_rerank, int(hit.parent_index))
            if best_sort_key is None or cand_key < best_sort_key:
                best_sort_key = cand_key
                best_pos = pos
                best_components = (sel_score, nrel, red, p_pen, d_bon)

        assert best_pos >= 0 and best_components is not None
        chosen_idx = remaining_indices.pop(best_pos)
        chosen_hit = pool[chosen_idx]
        sel_score, nrel, red, p_pen, d_bon = best_components

        selected_indices.append(chosen_idx)
        chosen_doc = doc_keys[chosen_idx]
        covered_docs.add(chosen_doc)
        raw_page = getattr(chosen_hit.chunk, "page_number", None)
        if raw_page is not None:
            pkey = (chosen_doc, int(raw_page))
            page_counts[pkey] = page_counts.get(pkey, 0) + 1

        # Update running max clipped cosine similarity to all selected parents for remaining candidates.
        v_chosen = vecs.get(id(chosen_hit.chunk))
        if v_chosen is not None and remaining_indices:
            for rem_idx in remaining_indices:
                v_cand = vecs.get(id(pool[rem_idx].chunk))
                if v_cand is None:
                    continue
                raw_sim = float(np.dot(v_cand, v_chosen))
                clipped_sim = max(0.0, min(1.0, raw_sim))
                if clipped_sim > max_sim_to_selected[rem_idx]:
                    max_sim_to_selected[rem_idx] = clipped_sim

        raw_rerank = float(getattr(chosen_hit, "rerank_score", chosen_hit.score))
        updated_hit = replace(
            chosen_hit,
            score=raw_rerank,
            rerank_score=raw_rerank,
            rerank_rank=chosen_idx + 1,
            selection_rank=sel_rank,
            selection_score=sel_score,
            norm_relevance=nrel,
            redundancy_penalty=red,
            page_penalty=p_pen,
            doc_coverage_bonus=d_bon,
            document_key=chosen_doc,
            doc_scope_mode=scope.mode,
        )
        selected_results.append(updated_hit)

    return selected_results, scope
