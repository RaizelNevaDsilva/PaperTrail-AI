"""
Offline retrieval benchmark evaluator for PaperTrail AI (Milestone 5A.3).

Evaluates the existing `parse_pdf_to_chunks` + `HybridChunkRetriever` pipeline
against annotated retrieval benchmark datasets (`retrieval_dev.json` or `retrieval_test.json`)
without altering production retrieval ranking, thresholds, or parser behavior.

Run deterministic unit tests:
    python eval/test_retrieval_benchmark.py

Run development evaluation (after review approval):
    python eval/retrieval_benchmark.py --split dev
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import unicodedata

import numpy as np
import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.research_query_skill import HybridChunkRetriever, _STOP_WORDS
from utils.pdf_parser import ParsedChunk, ParsedDocument, parse_pdf_to_chunks


DEFAULT_MANIFEST_PATH = ROOT_DIR / "eval" / "corpus_manifest.json"
DEFAULT_DATASET_PATHS = {
    "dev": ROOT_DIR / "eval" / "datasets" / "retrieval_dev.json",
    "test": ROOT_DIR / "eval" / "datasets" / "retrieval_test.json",
}

_LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

_PUNCT_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "-",
}

_MD_SEPARATOR_ROW_RE = re.compile(
    r"(?m)^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$"
)
_LINE_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_SEPARATED_DIAERESIS_BETWEEN_ALPHA_RE = re.compile(
    r"([A-Za-z])\s*\u00a8\s*([A-Za-z])"
)
_LEADING_SEPARATED_DIAERESIS_RE = re.compile(r"\u00a8\s*([A-Za-z])")
_SPACED_COMBINING_DIAERESIS_RE = re.compile(r"(?:(?<=\s)|^)\u0308(?=[A-Za-z])")

# Heuristic bibliography signals used solely as a complementary check alongside
# parser `section == "References"` labels. Known limitations: dense Related Work
# prose with multiple inline proceedings/year citations can trigger false positives,
# while short tail fragments with 1 citation can produce false negatives.
_BIB_PATTERNS = (
    re.compile(r"\barxiv\s+preprint\b|\barxiv:\d{4}\.\d{4,5}", re.IGNORECASE),
    re.compile(r"\b(?:in\s+)?proceedings\s+of\b|\badvances\s+in\s+neural\b", re.IGNORECASE),
    re.compile(r"\bet\s+al\.", re.IGNORECASE),
    re.compile(r"\bpp\.\s*\d+\s*[-–]\s*\d+|\bpages\s+\d+\s*[-–]\s*\d+", re.IGNORECASE),
    re.compile(r"(?:^|\s)\[\d{1,3}\]\s+[A-Z]"),
    re.compile(r"(?:19|20)\d{2}[a-z]?\."),
)


class CorpusVerificationError(RuntimeError):
    """Raised when corpus manifest SHA-256 or page-count checks fail."""


class DatasetValidationError(ValueError):
    """Raised when the benchmark dataset fails schema or manifest consistency checks."""


@dataclass(frozen=True)
class ChunkMeta:
    """Collision-safe sidecar metadata bound to a specific ParsedChunk instance."""

    document_id: str
    global_idx: int
    global_chunk_key: str
    pdf_page: int
    section: str
    is_table: bool
    norm_text: str


# ---------------------------------------------------------------------------
# Normalization & Anchor Matching
# ---------------------------------------------------------------------------


def _fold_ascii_latin_combining_marks(text: str) -> str:
    """
    Decomposes via NFD and strips Unicode combining marks (category `Mn`) only
    when attached to an ASCII Latin base character (`A-Z` or `a-z`), then
    recomposes remaining sequences via NFC so Greek letters and non-Latin
    combining marks remain intact.
    """
    decomposed = unicodedata.normalize("NFD", text)
    out: List[str] = []
    last_base: Optional[str] = None

    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat == "Mn":
            if last_base is not None and (
                ("A" <= last_base <= "Z") or ("a" <= last_base <= "z")
            ):
                continue
            out.append(ch)
        else:
            out.append(ch)
            if not cat.startswith("M"):
                last_base = ch

    return unicodedata.normalize("NFC", "".join(out))


def normalize_for_eval(text: str) -> str:
    """
    Conservative text normalization shared identically across parsed chunks
    and gold match anchors. Preserves decimals, negative signs, percentages,
    Greek symbols, and mathematical notation while handling PDF artifacts.
    """
    if not text:
        return ""

    s = text.replace("\u00ad", "")
    s = _LINE_HYPHEN_WRAP_RE.sub(r"\1\2", s)

    for src, dst in _LIGATURE_MAP.items():
        s = s.replace(src, dst)
    for src, dst in _PUNCT_MAP.items():
        s = s.replace(src, dst)

    s = _MD_SEPARATOR_ROW_RE.sub(" ", s)
    s = s.replace("|", " ")

    # Explicitly handle PyMuPDF's separated diaeresis artifacts (e.g. Nystr¨omformer)
    s = _SEPARATED_DIAERESIS_BETWEEN_ALPHA_RE.sub(r"\1\2", s)
    s = _LEADING_SEPARATED_DIAERESIS_RE.sub(r"\1", s)
    s = _SPACED_COMBINING_DIAERESIS_RE.sub("", s)

    s = _fold_ascii_latin_combining_marks(s)
    return re.sub(r"\s+", " ", s).strip()


def anchor_matches_text(anchor_norm: str, text_norm: str) -> bool:
    """
    Checks whether `anchor_norm` matches `text_norm`, enforcing numeric-boundary
    protection whenever the anchor begins or ends with an ASCII digit.

    For example, `"1.21"` matches `"gain of 1.21."` or `"1.21%"` cleanly, while
    refusing false prefix/suffix hits inside `"1.215"`, `"11.21"`, `"1.210"`,
    or `"1.21.5"`.
    """
    if not anchor_norm or not text_norm:
        return False

    starts_digit = anchor_norm[0].isdigit()
    ends_digit = anchor_norm[-1].isdigit()

    if not starts_digit and not ends_digit:
        return anchor_norm in text_norm

    prefix = r"(?<!\d)(?<!\d\.)" if starts_digit else ""
    suffix = r"(?!\d)(?!\.\d)" if ends_digit else ""
    pattern = prefix + re.escape(anchor_norm) + suffix
    return re.search(pattern, text_norm) is not None


def is_heuristic_bibliography(text: str) -> bool:
    """Checks structural bibliography density as a secondary diagnostic."""
    hits = sum(1 for pat in _BIB_PATTERNS if pat.search(text or ""))
    return hits >= 2


# ---------------------------------------------------------------------------
# Verification & Loading
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(65536)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_and_load_corpus_manifest(
    manifest_path: Path,
    split: str,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], float]:
    """
    Verifies SHA-256 checksums and PyMuPDF page counts for every document in the
    selected split against `manifest_path`.
    """
    t0 = time.perf_counter()
    if not manifest_path.exists():
        raise CorpusVerificationError(f"Corpus manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_docs = [d for d in manifest.get("documents", []) if d.get("split") == split]
    if not split_docs:
        raise CorpusVerificationError(
            f"No documents found for split '{split}' in {manifest_path}"
        )

    verified_docs: Dict[str, Dict[str, Any]] = {}
    for entry in split_docs:
        doc_id = entry["document_id"]
        rel_or_abs = Path(entry["path"])
        pdf_path = rel_or_abs if rel_or_abs.is_absolute() else (ROOT_DIR / rel_or_abs)
        if not pdf_path.exists():
            raise CorpusVerificationError(
                f"Corpus PDF missing for '{doc_id}': {pdf_path}"
            )

        actual_sha = _sha256_file(pdf_path)
        expected_sha = entry.get("sha256")
        if actual_sha != expected_sha:
            raise CorpusVerificationError(
                f"SHA-256 mismatch for '{doc_id}' ({pdf_path}): "
                f"expected {expected_sha}, got {actual_sha}"
            )

        with pymupdf.open(str(pdf_path)) as doc:
            actual_pages = len(doc)
        expected_pages = int(entry["pages"])
        if actual_pages != expected_pages:
            raise CorpusVerificationError(
                f"Page count mismatch for '{doc_id}' ({pdf_path}): "
                f"expected {expected_pages}, got {actual_pages}"
            )

        verified_docs[doc_id] = {
            **entry,
            "resolved_path": str(pdf_path),
            "verified_sha256": actual_sha,
            "verified_pages": actual_pages,
            "verified": True,
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return manifest, verified_docs, elapsed_ms


def load_and_validate_dataset(
    dataset_path: Path,
    split: str,
    verified_docs: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    """Loads a retrieval benchmark JSON dataset and validates schema integrity."""
    if not dataset_path.exists():
        raise DatasetValidationError(f"Dataset file not found: {dataset_path}")

    dataset_sha = _sha256_file(dataset_path)
    data = json.loads(dataset_path.read_text(encoding="utf-8"))

    for key in ("dataset_version", "split", "corpus_manifest", "questions"):
        if key not in data:
            raise DatasetValidationError(f"Dataset missing top-level field '{key}'")

    if data["split"] != split:
        raise DatasetValidationError(
            f"Dataset split '{data['split']}' does not match requested split '{split}'"
        )

    questions = data["questions"]
    if not isinstance(questions, list) or not questions:
        raise DatasetValidationError("Dataset 'questions' must be a non-empty list")

    seen_qids: Set[str] = set()
    seen_ev_ids: Set[str] = set()

    for q in questions:
        for req_q_key in (
            "question_id",
            "question",
            "category",
            "answerable",
            "unanswerable_type",
            "expected_answer",
            "gold_evidence",
            "absence_verification",
            "annotation_notes",
        ):
            if req_q_key not in q:
                raise DatasetValidationError(
                    f"Question missing field '{req_q_key}': {q.get('question_id')}"
                )

        qid = q["question_id"]
        if qid in seen_qids:
            raise DatasetValidationError(f"Duplicate question_id: {qid}")
        seen_qids.add(qid)

        if not isinstance(q["answerable"], bool):
            raise DatasetValidationError(f"{qid}: 'answerable' must be boolean")

        evs = q["gold_evidence"]
        if not isinstance(evs, list):
            raise DatasetValidationError(f"{qid}: 'gold_evidence' must be a list")

        if q["answerable"]:
            if not any(ev.get("requirement") == "required" for ev in evs):
                raise DatasetValidationError(
                    f"{qid}: answerable question has no required gold evidence"
                )
        else:
            if len(evs) != 0:
                raise DatasetValidationError(
                    f"{qid}: unanswerable question must have empty gold_evidence"
                )
            if q["unanswerable_type"] not in ("on_topic_near_miss", "off_topic"):
                raise DatasetValidationError(
                    f"{qid}: invalid unanswerable_type '{q['unanswerable_type']}'"
                )

        for ev in evs:
            for req_ev_key in (
                "evidence_id",
                "fact_group",
                "requirement",
                "document_id",
                "pdf_page",
                "section_or_table",
                "quote_or_cells",
                "supported_claim",
                "match_anchors",
            ):
                if req_ev_key not in ev:
                    raise DatasetValidationError(
                        f"{qid}: evidence missing '{req_ev_key}'"
                    )

            ev_id = ev["evidence_id"]
            if ev_id in seen_ev_ids:
                raise DatasetValidationError(f"Duplicate evidence_id: {ev_id}")
            seen_ev_ids.add(ev_id)

            if ev["requirement"] not in ("required", "optional"):
                raise DatasetValidationError(
                    f"{ev_id}: invalid requirement '{ev['requirement']}'"
                )
            if not str(ev["fact_group"]).strip():
                raise DatasetValidationError(f"{ev_id}: empty fact_group")

            doc_id = ev["document_id"]
            if doc_id not in verified_docs:
                raise DatasetValidationError(
                    f"{ev_id}: document_id '{doc_id}' not in verified split corpus "
                    f"{sorted(verified_docs.keys())}"
                )
            page = ev["pdf_page"]
            max_page = verified_docs[doc_id]["verified_pages"]
            if not isinstance(page, int) or not (1 <= page <= max_page):
                raise DatasetValidationError(
                    f"{ev_id}: pdf_page {page} out of range 1..{max_page} for '{doc_id}'"
                )

            anchors = ev["match_anchors"]
            if not isinstance(anchors, list) or not anchors or any(
                not isinstance(a, str) or not a.strip() for a in anchors
            ):
                raise DatasetValidationError(
                    f"{ev_id}: match_anchors must be a non-empty list of strings"
                )

    return data, dataset_sha


# ---------------------------------------------------------------------------
# Corpus Indexing & Sidecar Registry
# ---------------------------------------------------------------------------


def _read_process_memory_mb() -> Optional[Dict[str, float]]:
    """Reads VmRSS and VmHWM (MiB) from /proc/self/status when available."""
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    out: Dict[str, float] = {}
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, val = line.split(":", 1)
                parts = val.strip().split()
                if parts:
                    out[key] = round(int(parts[0]) / 1024.0, 2)
    except OSError:
        return None
    return out or None


def build_corpus_index(
    verified_docs: Dict[str, Dict[str, Any]],
    max_chunk_chars: int = 1800,
    overlap_chars: int = 150,
    parser_fn=None,
    exclude_references: bool = True,
    retriever_type: str = "lexical",
    dense_embedder: Any = None,
    dense_window_config: Any = None,
    dense_cache: Any = None,
    bm25_weight: float = 1.0,
    tfidf_weight: float = 1.0,
    dense_weight: float = 1.0,
    rrf_constant: float = 60.0,
    candidate_depth: int = 30,
    hybrid_use_query_instruction: bool = True,
    hybrid_lexical_retriever: Any = None,
    hybrid_dense_retriever: Any = None,
    rerank_model: Optional[str] = None,
    rerank_batch_size: Optional[int] = None,
    rerank_expected_model_sha256: Optional[str] = None,
    rerank_expected_tokenizer_sha256: Optional[str] = None,
    cross_encoder: Any = None,
    evidence_selector_config: Any = None,
    relevance_gate_config: Any = None,
) -> Tuple[
    List[ParsedChunk],
    Dict[int, ChunkMeta],
    Any,
    Dict[str, Any],
]:
    """
    Parses corpus documents in manifest order, builds a collision-safe sidecar
    registry keyed by `id(chunk)`, and constructs the requested retriever
    (`HybridChunkRetriever` for `'lexical'`, `DenseChunkRetriever` for `'dense'`,
    `LexicalDenseHybridRetriever` for `'hybrid'`, or `RerankedChunkRetriever` for `'reranked'`).
    """
    if retriever_type not in ("lexical", "dense", "hybrid", "reranked"):
        raise ValueError(
            f"Unsupported retriever_type {retriever_type!r}; expected 'lexical', 'dense', 'hybrid', or 'reranked'."
        )
    if parser_fn is None:
        parser_fn = parse_pdf_to_chunks
    all_chunks: List[ParsedChunk] = []
    sidecar_by_id: Dict[int, ChunkMeta] = {}
    parse_per_doc_ms: Dict[str, float] = {}
    chunk_counts_per_doc: Dict[str, int] = {}

    t_parse_start = time.perf_counter()
    for doc_id, info in verified_docs.items():
        t_doc = time.perf_counter()
        parsed: ParsedDocument = parser_fn(
            info["resolved_path"],
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
        )
        parse_per_doc_ms[doc_id] = (time.perf_counter() - t_doc) * 1000.0
        chunk_counts_per_doc[doc_id] = len(parsed.chunks)

        for local_idx, chunk in enumerate(parsed.chunks):
            global_idx = len(all_chunks)
            all_chunks.append(chunk)
            sidecar_by_id[id(chunk)] = ChunkMeta(
                document_id=doc_id,
                global_idx=global_idx,
                global_chunk_key=f"{doc_id}::{chunk.chunk_id}#{local_idx}",
                pdf_page=int(chunk.page_number),
                section=chunk.section,
                is_table=bool(chunk.is_table),
                norm_text=normalize_for_eval(chunk.text),
            )

    pdf_parse_total_ms = (time.perf_counter() - t_parse_start) * 1000.0

    t_idx = time.perf_counter()
    if retriever_type == "dense":
        from utils.dense_retriever import DenseChunkRetriever

        retriever = DenseChunkRetriever(
            all_chunks,
            embedder=dense_embedder,
            window_config=dense_window_config,
            embedding_cache=dense_cache,
            exclude_references=exclude_references,
        )
    elif retriever_type == "hybrid":
        from utils.hybrid_retriever import LexicalDenseHybridRetriever

        retriever = LexicalDenseHybridRetriever(
            all_chunks,
            bm25_weight=bm25_weight,
            tfidf_weight=tfidf_weight,
            dense_weight=dense_weight,
            rrf_constant=rrf_constant,
            candidate_depth=candidate_depth,
            exclude_references=exclude_references,
            use_query_instruction=hybrid_use_query_instruction,
            lexical_retriever=hybrid_lexical_retriever,
            dense_retriever=hybrid_dense_retriever,
            embedder=dense_embedder,
            window_config=dense_window_config,
            embedding_cache=dense_cache,
        )
    elif retriever_type == "reranked":
        from utils.hybrid_retriever import LexicalDenseHybridRetriever
        from utils.reranker import (
            DEFAULT_RERANKER_BATCH_SIZE,
            DEFAULT_RERANKER_MODEL,
            FastEmbedCrossEncoder,
            RerankedChunkRetriever,
            VALIDATED_RERANKER_REVISION,
        )

        eff_rerank_model = rerank_model or DEFAULT_RERANKER_MODEL
        eff_rerank_bs = (
            DEFAULT_RERANKER_BATCH_SIZE
            if rerank_batch_size is None
            else int(rerank_batch_size)
        )
        if cross_encoder is not None:
            reranker_obj = cross_encoder
        else:
            ce_kwargs: Dict[str, Any] = {
                "model_name": eff_rerank_model,
                "default_batch_size": eff_rerank_bs,
                "expected_model_sha256": rerank_expected_model_sha256,
                "expected_tokenizer_sha256": rerank_expected_tokenizer_sha256,
                "local_files_only": True,
            }
            if eff_rerank_model != DEFAULT_RERANKER_MODEL:
                ce_kwargs["hf_repo"] = eff_rerank_model
                ce_kwargs["revision"] = ""
            else:
                ce_kwargs["revision"] = VALIDATED_RERANKER_REVISION
            reranker_obj = FastEmbedCrossEncoder(**ce_kwargs)

        stage1_hybrid = LexicalDenseHybridRetriever(
            all_chunks,
            bm25_weight=bm25_weight,
            tfidf_weight=tfidf_weight,
            dense_weight=dense_weight,
            rrf_constant=rrf_constant,
            candidate_depth=candidate_depth,
            exclude_references=exclude_references,
            use_query_instruction=hybrid_use_query_instruction,
            lexical_retriever=hybrid_lexical_retriever,
            dense_retriever=hybrid_dense_retriever,
            embedder=dense_embedder,
            window_config=dense_window_config,
            embedding_cache=dense_cache,
        )
        from utils.evidence_selector import canonical_document_key

        doc_metadata_by_key: Dict[str, Dict[str, Optional[str]]] = {}
        for chunk in all_chunks:
            d_key = canonical_document_key(chunk)
            meta = sidecar_by_id[id(chunk)]
            if d_key not in doc_metadata_by_key:
                doc_metadata_by_key[d_key] = {
                    "doc_id": meta.document_id,
                    "filename_stem": Path(verified_docs[meta.document_id]["resolved_path"]).stem,
                }

        retriever = RerankedChunkRetriever(
            all_chunks,
            hybrid_retriever=stage1_hybrid,
            reranker=reranker_obj,
            batch_size=eff_rerank_bs,
            evidence_selector=evidence_selector_config,
            doc_metadata_by_key=doc_metadata_by_key,
            relevance_gate=relevance_gate_config,
        )
    else:
        retriever = HybridChunkRetriever(
            all_chunks, exclude_references=exclude_references
        )
    index_build_ms = (time.perf_counter() - t_idx) * 1000.0

    eligible_chunk_ids = {id(chunk) for chunk in retriever.chunks}
    indexed_counts_per_doc: Dict[str, int] = {doc_id: 0 for doc_id in verified_docs}
    excluded_counts_per_doc: Dict[str, int] = {doc_id: 0 for doc_id in verified_docs}
    for chunk in all_chunks:
        meta = sidecar_by_id[id(chunk)]
        if id(chunk) in eligible_chunk_ids:
            indexed_counts_per_doc[meta.document_id] += 1
        else:
            excluded_counts_per_doc[meta.document_id] += 1

    timing_and_counts: Dict[str, Any] = {
        "retriever_type": retriever_type,
        "pdf_parse_total_ms": pdf_parse_total_ms,
        "pdf_parse_per_doc_ms": parse_per_doc_ms,
        "index_build_ms": index_build_ms,
        "total_chunks": len(all_chunks),
        "chunks_per_doc": chunk_counts_per_doc,
        "exclude_references": bool(retriever.exclude_references),
        "total_parsed_chunks": retriever.total_parsed_chunks,
        "indexed_chunks": retriever.indexed_chunks,
        "excluded_references_chunks": retriever.excluded_references_chunks,
        "indexed_chunks_per_doc": indexed_counts_per_doc,
        "excluded_chunks_per_doc": excluded_counts_per_doc,
    }
    if retriever_type == "dense" and hasattr(retriever, "get_index_stats"):
        timing_and_counts["dense_stats"] = retriever.get_index_stats()
    elif retriever_type == "hybrid" and hasattr(retriever, "get_index_stats"):
        timing_and_counts["hybrid_stats"] = retriever.get_index_stats()
    elif retriever_type == "reranked" and hasattr(retriever, "get_index_stats"):
        timing_and_counts["rerank_stats"] = retriever.get_index_stats()
    return all_chunks, sidecar_by_id, retriever, timing_and_counts


def resolve_hit_meta(
    chunk: ParsedChunk, sidecar_by_id: Dict[int, ChunkMeta]
) -> ChunkMeta:
    """Resolves a returned ParsedChunk instance via the identity sidecar registry."""
    meta = sidecar_by_id.get(id(chunk))
    if meta is None:
        raise KeyError(
            f"Returned chunk instance {chunk.chunk_id!r} could not be resolved in sidecar registry."
        )
    return meta


# ---------------------------------------------------------------------------
# Parser Evidence Coverage Ceiling
# ---------------------------------------------------------------------------


def evaluate_evidence_against_metas(
    ev: Dict[str, Any],
    metas: Sequence[ChunkMeta],
) -> Dict[str, Any]:
    """
    Checks which normalized `match_anchors` of evidence item `ev` appear across
    the supplied `ChunkMeta` collection on matching `(document_id, pdf_page)`.
    """
    anchors = ev["match_anchors"]
    doc_id = ev["document_id"]
    pdf_page = int(ev["pdf_page"])

    matching_page_metas = [
        m for m in metas if m.document_id == doc_id and m.pdf_page == pdf_page
    ]

    matched_anchors: List[str] = []
    missing_anchors: List[str] = []
    for anchor in anchors:
        a_norm = normalize_for_eval(anchor)
        if any(anchor_matches_text(a_norm, m.norm_text) for m in matching_page_metas):
            matched_anchors.append(anchor)
        else:
            missing_anchors.append(anchor)

    total = len(anchors)
    hit_count = len(matched_anchors)
    strict_match = total > 0 and hit_count == total
    any_match = hit_count >= 1
    ratio = hit_count / total if total else 0.0

    return {
        "evidence_id": ev["evidence_id"],
        "fact_group": ev["fact_group"],
        "requirement": ev["requirement"],
        "document_id": doc_id,
        "pdf_page": pdf_page,
        "page_hit": len(matching_page_metas) > 0,
        "strict_match": strict_match,
        "any_match": any_match,
        "anchor_ratio": ratio,
        "matched_anchor_count": hit_count,
        "total_anchor_count": total,
        "missing_anchors": missing_anchors,
    }


def _evaluate_fact_groups(
    required_evs: Sequence[Dict[str, Any]],
    ev_results_by_id: Dict[str, Dict[str, Any]],
    match_key: str = "strict_match",
) -> Tuple[int, int, Dict[str, bool]]:
    """
    OR semantics within the same required `fact_group`; AND semantics across
    distinct required `fact_group`s. Optional evidence is excluded.
    """
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for ev in required_evs:
        by_group.setdefault(ev["fact_group"], []).append(ev)

    group_status: Dict[str, bool] = {}
    for fg, group_evs in by_group.items():
        group_status[fg] = any(
            ev_results_by_id[ev["evidence_id"]][match_key] for ev in group_evs
        )

    covered = sum(1 for ok in group_status.values() if ok)
    return covered, len(by_group), group_status


def compute_parser_evidence_ceiling(
    questions: Sequence[Dict[str, Any]],
    sidecar_by_id: Dict[int, ChunkMeta],
) -> Dict[str, Any]:
    """
    Checks before ranking whether each required evidence item's anchors are
    present anywhere in parsed chunks of its matching document and physical page.
    """
    all_metas = list(sidecar_by_id.values())

    req_ev_avail = 0
    req_ev_total = 0
    req_fg_avail = 0
    req_fg_total = 0
    q_complete_avail = 0
    answerable_count = 0
    missing_by_question: List[Dict[str, Any]] = []

    for q in questions:
        if not q["answerable"]:
            continue
        answerable_count += 1
        req_evs = [ev for ev in q["gold_evidence"] if ev["requirement"] == "required"]

        ev_res_map: Dict[str, Dict[str, Any]] = {}
        q_missing_evs: List[Dict[str, Any]] = []
        for ev in req_evs:
            res = evaluate_evidence_against_metas(ev, all_metas)
            ev_res_map[ev["evidence_id"]] = res
            req_ev_total += 1
            if res["strict_match"]:
                req_ev_avail += 1
            else:
                q_missing_evs.append({
                    "evidence_id": ev["evidence_id"],
                    "fact_group": ev["fact_group"],
                    "document_id": ev["document_id"],
                    "pdf_page": ev["pdf_page"],
                    "page_chunks_present": res["page_hit"],
                    "missing_anchors": res["missing_anchors"],
                })

        fg_cov, fg_tot, _ = _evaluate_fact_groups(req_evs, ev_res_map, "strict_match")
        req_fg_avail += fg_cov
        req_fg_total += fg_tot
        if fg_tot > 0 and fg_cov == fg_tot:
            q_complete_avail += 1

        if q_missing_evs:
            missing_by_question.append({
                "question_id": q["question_id"],
                "category": q["category"],
                "missing_evidence": q_missing_evs,
            })

    return {
        "answerable_questions": answerable_count,
        "required_evidence_available": req_ev_avail,
        "required_evidence_total": req_ev_total,
        "required_evidence_availability_rate": (
            req_ev_avail / req_ev_total if req_ev_total else 0.0
        ),
        "required_fact_groups_available": req_fg_avail,
        "required_fact_groups_total": req_fg_total,
        "required_fact_group_availability_rate": (
            req_fg_avail / req_fg_total if req_fg_total else 0.0
        ),
        "questions_completely_available": q_complete_avail,
        "question_complete_availability_rate": (
            q_complete_avail / answerable_count if answerable_count else 0.0
        ),
        "missing_by_question": missing_by_question,
    }


# ---------------------------------------------------------------------------
# Per-Question Retrieval Metric Computation
# ---------------------------------------------------------------------------


def _score_summary(scores: Sequence[float]) -> Dict[str, Any]:
    if not scores:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "max": None,
        }
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
    }


def _latency_summary(latencies_ms: Sequence[float]) -> Dict[str, Optional[float]]:
    if not latencies_ms:
        return {"min": None, "median": None, "mean": None, "p95": None, "max": None}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def evaluate_hits_for_question(
    q: Dict[str, Any],
    hits_by_k: Dict[int, List[Tuple[ParsedChunk, float]]],
    sidecar_by_id: Dict[int, ChunkMeta],
    anchor_match_mode: str = "all",
    k_values: Sequence[int] = (6, 10),
) -> Dict[str, Any]:
    """
    Computes all metrics for a single question from pre-fetched retriever hits.
    Preserves both raw numerators/denominators and fractional scores.
    """
    gold_evs = q["gold_evidence"]
    req_evs = [ev for ev in gold_evs if ev["requirement"] == "required"]
    opt_evs = [ev for ev in gold_evs if ev["requirement"] == "optional"]
    req_pages: Set[Tuple[str, int]] = {
        (ev["document_id"], int(ev["pdf_page"])) for ev in req_evs
    }
    all_pages: Set[Tuple[str, int]] = {
        (ev["document_id"], int(ev["pdf_page"])) for ev in gold_evs
    }
    req_docs: Set[str] = {ev["document_id"] for ev in req_evs}

    match_key = "strict_match" if anchor_match_mode == "all" else "any_match"

    per_k_results: Dict[int, Dict[str, Any]] = {}
    for k in k_values:
        hits = hits_by_k[k]
        hit_metas = [resolve_hit_meta(chunk, sidecar_by_id) for chunk, _ in hits]
        hit_scores = [float(score) for _, score in hits]
        retrieved_pages = {(m.document_id, m.pdf_page) for m in hit_metas}

        duplicate_page_hits = max(0, len(hit_metas) - len(retrieved_pages))
        parser_ref_hits = sum(1 for m in hit_metas if m.section == "References")
        heuristic_bib_hits = sum(
            1 for chunk, _ in hits if is_heuristic_bibliography(chunk.text)
        )

        # Page MRR@k: first rank whose (document_id, pdf_page) matches a required page
        page_mrr = 0.0
        for rank, meta in enumerate(hit_metas, start=1):
            if (meta.document_id, meta.pdf_page) in req_pages:
                page_mrr = 1.0 / rank
                break

        # Evidence matching over union of retrieved chunks in top-k
        ev_res_map: Dict[str, Dict[str, Any]] = {}
        for ev in req_evs:
            ev_res_map[ev["evidence_id"]] = evaluate_evidence_against_metas(
                ev, hit_metas
            )

        opt_res_map: Dict[str, Dict[str, Any]] = {}
        for ev in opt_evs:
            opt_res_map[ev["evidence_id"]] = evaluate_evidence_against_metas(
                ev, hit_metas
            )

        # Prefix reciprocal ranks over top-k:
        #   1) strict_first_complete_ev_rr: smallest rank r where prefix 1..r strictly
        #      completes all anchors of at least one required evidence item
        #   2) any_first_anchor_rr: smallest rank r matching >= 1 anchor of a required item
        strict_ev_mrr = 0.0
        any_ev_mrr = 0.0
        if req_evs:
            for r in range(1, len(hit_metas) + 1):
                prefix_metas = hit_metas[:r]
                if any_ev_mrr == 0.0 and any(
                    evaluate_evidence_against_metas(ev, prefix_metas)["any_match"]
                    for ev in req_evs
                ):
                    any_ev_mrr = 1.0 / r
                if strict_ev_mrr == 0.0 and any(
                    evaluate_evidence_against_metas(ev, prefix_metas)["strict_match"]
                    for ev in req_evs
                ):
                    strict_ev_mrr = 1.0 / r
                if any_ev_mrr > 0.0 and strict_ev_mrr > 0.0:
                    break

        fg_cov_strict, fg_tot, _ = _evaluate_fact_groups(
            req_evs, ev_res_map, "strict_match"
        )
        fg_cov_any, _, _ = _evaluate_fact_groups(req_evs, ev_res_map, "any_match")
        fg_cov_primary = fg_cov_strict if anchor_match_mode == "all" else fg_cov_any

        req_page_hits = len(retrieved_pages & req_pages)
        all_page_hits = len(retrieved_pages & all_pages)
        strict_ev_hits = sum(1 for r in ev_res_map.values() if r["strict_match"])
        any_ev_hits = sum(1 for r in ev_res_map.values() if r["any_match"])
        anchor_ratio_mean = (
            sum(r["anchor_ratio"] for r in ev_res_map.values()) / len(req_evs)
            if req_evs
            else None
        )
        opt_ev_hits = sum(1 for r in opt_res_map.values() if r[match_key])

        # Multi-paper diagnostics when required evidence spans >= 2 documents
        both_docs_any_req_page = None
        both_docs_complete_fg = None
        if len(req_docs) >= 2:
            docs_with_page = {doc for (doc, _) in (retrieved_pages & req_pages)}
            both_docs_any_req_page = docs_with_page == req_docs

            docs_complete = True
            for d_id in req_docs:
                doc_evs = [ev for ev in req_evs if ev["document_id"] == d_id]
                d_cov, d_tot, _ = _evaluate_fact_groups(doc_evs, ev_res_map, match_key)
                if d_tot == 0 or d_cov != d_tot:
                    docs_complete = False
                    break
            both_docs_complete_fg = docs_complete and (fg_tot > 0 and fg_cov_primary == fg_tot)

        # Annotate per-hit metadata for JSON inspection
        serialized_hits = []
        for rank, ((chunk, score), meta) in enumerate(zip(hits, hit_metas), start=1):
            matched_req_strict = [
                ev["evidence_id"]
                for ev in req_evs
                if evaluate_evidence_against_metas(ev, [meta])["strict_match"]
            ]
            matched_req_any = [
                ev["evidence_id"]
                for ev in req_evs
                if evaluate_evidence_against_metas(ev, [meta])["any_match"]
            ]
            serialized_hits.append({
                "rank": rank,
                "document_id": meta.document_id,
                "global_chunk_key": meta.global_chunk_key,
                "chunk_id": chunk.chunk_id,
                "pdf_page": meta.pdf_page,
                "section": meta.section,
                "is_table": meta.is_table,
                "score": float(score),
                "matched_req_ev_strict_single_chunk": matched_req_strict,
                "matched_req_ev_any_single_chunk": matched_req_any,
            })

        per_k_results[k] = {
            "k": k,
            "returned_count": len(hits),
            "empty_hits": len(hits) == 0,
            "top1_score": hit_scores[0] if hit_scores else None,
            "topk_scores": hit_scores,
            "duplicate_page_hits": duplicate_page_hits,
            "parser_tagged_references_hits": parser_ref_hits,
            "heuristic_bibliography_hits": heuristic_bib_hits,
            "hits": serialized_hits,
            # Numerators & denominators for answerable queries (None when unanswerable)
            "req_page_hits": req_page_hits if q["answerable"] else None,
            "req_page_total": len(req_pages) if q["answerable"] else None,
            "page_recall": (
                (req_page_hits / len(req_pages)) if (q["answerable"] and req_pages) else None
            ),
            "all_page_hits": all_page_hits if q["answerable"] else None,
            "all_page_total": len(all_pages) if q["answerable"] else None,
            "strict_ev_hits": strict_ev_hits if q["answerable"] else None,
            "any_ev_hits": any_ev_hits if q["answerable"] else None,
            "req_ev_total": len(req_evs) if q["answerable"] else None,
            "strict_ev_recall": (
                (strict_ev_hits / len(req_evs)) if (q["answerable"] and req_evs) else None
            ),
            "any_ev_recall": (
                (any_ev_hits / len(req_evs)) if (q["answerable"] and req_evs) else None
            ),
            "anchor_ratio_mean": anchor_ratio_mean if q["answerable"] else None,
            "page_mrr": page_mrr if q["answerable"] else None,
            "strict_ev_mrr": strict_ev_mrr if q["answerable"] else None,
            "any_ev_mrr": any_ev_mrr if q["answerable"] else None,
            "req_fg_covered": fg_cov_primary if q["answerable"] else None,
            "req_fg_covered_strict": fg_cov_strict if q["answerable"] else None,
            "req_fg_total": fg_tot if q["answerable"] else None,
            "req_fg_coverage": (
                (fg_cov_primary / fg_tot) if (q["answerable"] and fg_tot) else None
            ),
            "complete_evidence_covered": (
                (fg_cov_primary == fg_tot and fg_tot > 0) if q["answerable"] else None
            ),
            "opt_ev_hits": opt_ev_hits if q["answerable"] else None,
            "opt_ev_total": len(opt_evs) if q["answerable"] else None,
            "both_docs_any_req_page": both_docs_any_req_page,
            "both_docs_complete_fg": both_docs_complete_fg,
            "is_multi_paper": len(req_docs) >= 2,
        }

    return {
        "question_id": q["question_id"],
        "category": q["category"],
        "answerable": q["answerable"],
        "unanswerable_type": q["unanswerable_type"],
        "required_docs": sorted(req_docs),
        "by_k": per_k_results,
    }


def _aggregate_answerable_block(
    q_records: Sequence[Dict[str, Any]], k: int
) -> Dict[str, Any]:
    ans = [r for r in q_records if r["answerable"]]
    if not ans:
        return {"question_count": 0}

    def _mean(field: str) -> Optional[float]:
        vals = [r["by_k"][k][field] for r in ans if r["by_k"][k][field] is not None]
        return float(sum(vals) / len(vals)) if vals else None

    def _bool_rate(field: str) -> Optional[float]:
        vals = [1.0 if r["by_k"][k][field] else 0.0 for r in ans if r["by_k"][k][field] is not None]
        return float(sum(vals) / len(vals)) if vals else None

    multi = [r for r in ans if r["by_k"][k]["is_multi_paper"]]
    multi_any_page = (
        sum(1.0 for r in multi if r["by_k"][k]["both_docs_any_req_page"]) / len(multi)
        if multi
        else None
    )
    multi_complete = (
        sum(1.0 for r in multi if r["by_k"][k]["both_docs_complete_fg"]) / len(multi)
        if multi
        else None
    )

    total_req_evs = sum(r["by_k"][k]["req_ev_total"] or 0 for r in ans)
    total_strict_ev_hits = sum(r["by_k"][k]["strict_ev_hits"] or 0 for r in ans)
    total_req_pages = sum(r["by_k"][k]["req_page_total"] or 0 for r in ans)
    total_req_page_hits = sum(r["by_k"][k]["req_page_hits"] or 0 for r in ans)
    total_returned = sum(r["by_k"][k]["returned_count"] for r in ans)
    total_dup_pages = sum(r["by_k"][k]["duplicate_page_hits"] for r in ans)

    return {
        "question_count": len(ans),
        "page_recall_macro": _mean("page_recall"),
        "page_recall_micro": (
            total_req_page_hits / total_req_pages if total_req_pages else None
        ),
        "strict_evidence_anchor_recall_macro": _mean("strict_ev_recall"),
        "strict_evidence_anchor_recall_micro": (
            total_strict_ev_hits / total_req_evs if total_req_evs else None
        ),
        "any_anchor_recall_macro": _mean("any_ev_recall"),
        "anchor_coverage_ratio_macro": _mean("anchor_ratio_mean"),
        "page_mrr": _mean("page_mrr"),
        "strict_evidence_mrr": _mean("strict_ev_mrr"),
        "any_anchor_mrr": _mean("any_ev_mrr"),
        "required_fact_group_coverage_macro": _mean("req_fg_coverage"),
        "complete_evidence_coverage_rate": _bool_rate("complete_evidence_covered"),
        "multi_paper_question_count": len(multi),
        "multi_paper_both_docs_any_req_page_rate": multi_any_page,
        "multi_paper_complete_evidence_rate": multi_complete,
        "duplicate_page_hits_total": total_dup_pages,
        "duplicate_page_rate_over_returned": (
            total_dup_pages / total_returned if total_returned else 0.0
        ),
        "duplicate_page_hits_mean_per_query": total_dup_pages / len(ans),
    }


def compute_gate_confusion_matrix(
    q_records: Sequence[Dict[str, Any]], k: int
) -> Dict[str, Any]:
    """
    Computes binary abstention / rejection confusion-matrix metrics treating
    unanswerable queries as the positive class and empty retrieved results
    (`returned_count == 0`) as a gate rejection.

    Handles undefined precision, recall, and F1 explicitly as `None` without
    division by zero.
    """
    ans = [r for r in q_records if r["answerable"]]
    unans = [r for r in q_records if not r["answerable"]]
    near_miss = [
        r for r in unans if r.get("unanswerable_type") == "on_topic_near_miss"
    ]
    off_topic = [r for r in unans if r.get("unanswerable_type") == "off_topic"]

    tp = sum(1 for r in unans if r["by_k"][k]["empty_hits"])
    fn = len(unans) - tp
    fp = sum(1 for r in ans if r["by_k"][k]["empty_hits"])
    tn = len(ans) - fp

    total = len(q_records)
    undefined_notes: List[str] = []

    if (tp + fp) > 0:
        precision: Optional[float] = float(tp / (tp + fp))
    else:
        precision = None
        undefined_notes.append("abstention_precision undefined (tp + fp == 0)")

    if (tp + fn) > 0:
        recall: Optional[float] = float(tp / (tp + fn))
    else:
        recall = None
        undefined_notes.append("abstention_recall undefined (tp + fn == 0)")

    f1_denom = (2 * tp) + fp + fn
    if f1_denom > 0:
        f1: Optional[float] = float((2 * tp) / f1_denom)
    else:
        f1 = None
        undefined_notes.append("abstention_f1 undefined (2 * tp + fp + fn == 0)")

    nm_rej = sum(1 for r in near_miss if r["by_k"][k]["empty_hits"])
    ot_rej = sum(1 for r in off_topic if r["by_k"][k]["empty_hits"])

    return {
        "positive_class": "unanswerable_rejected",
        "tp_unanswerable_rejected": tp,
        "fp_answerable_rejected": fp,
        "tn_answerable_retained": tn,
        "fn_unanswerable_retained": fn,
        "total_queries": total,
        "answerable_total": len(ans),
        "unanswerable_total": len(unans),
        "abstention_precision": precision,
        "abstention_recall": recall,
        "abstention_f1": f1,
        "answerable_retention_rate": float(tn / len(ans)) if ans else None,
        "answerable_false_rejection_rate": float(fp / len(ans)) if ans else None,
        "overall_rejection_rate": float((tp + fp) / total) if total else None,
        "undefined_metrics": undefined_notes,
        "cohorts": {
            "answerable": {
                "total": len(ans),
                "retained": tn,
                "rejected": fp,
                "retention_rate": float(tn / len(ans)) if ans else None,
                "false_rejection_rate": float(fp / len(ans)) if ans else None,
            },
            "on_topic_near_miss": {
                "total": len(near_miss),
                "rejected": nm_rej,
                "retained": len(near_miss) - nm_rej,
                "rejection_rate": float(nm_rej / len(near_miss)) if near_miss else None,
            },
            "off_topic": {
                "total": len(off_topic),
                "rejected": ot_rej,
                "retained": len(off_topic) - ot_rej,
                "rejection_rate": float(ot_rej / len(off_topic)) if off_topic else None,
            },
        },
    }


def _aggregate_gate_and_contamination(
    q_records: Sequence[Dict[str, Any]], k: int
) -> Dict[str, Any]:
    cohorts = {
        "answerable": [r for r in q_records if r["answerable"]],
        "on_topic_near_miss": [
            r
            for r in q_records
            if not r["answerable"] and r["unanswerable_type"] == "on_topic_near_miss"
        ],
        "off_topic": [
            r
            for r in q_records
            if not r["answerable"] and r["unanswerable_type"] == "off_topic"
        ],
    }

    gate_stats: Dict[str, Any] = {}
    for name, items in cohorts.items():
        if not items:
            gate_stats[name] = {"question_count": 0}
            continue
        empty_n = sum(1 for r in items if r["by_k"][k]["empty_hits"])
        ret_counts = [r["by_k"][k]["returned_count"] for r in items]
        top1_scores = [
            r["by_k"][k]["top1_score"]
            for r in items
            if r["by_k"][k]["top1_score"] is not None
        ]
        all_topk_scores = [s for r in items for s in r["by_k"][k]["topk_scores"]]
        gate_stats[name] = {
            "question_count": len(items),
            "empty_hit_count": empty_n,
            "empty_hit_rate": empty_n / len(items),
            "mean_returned_hits": sum(ret_counts) / len(items),
            "returned_hit_counts": ret_counts,
            "gated_top1_scores": _score_summary(top1_scores),
            "gated_topk_scores": _score_summary(all_topk_scores),
        }

    # Contamination metrics (all questions + answerable-only)
    all_returned = sum(r["by_k"][k]["returned_count"] for r in q_records)
    all_ref = sum(r["by_k"][k]["parser_tagged_references_hits"] for r in q_records)
    all_bib = sum(r["by_k"][k]["heuristic_bibliography_hits"] for r in q_records)

    ans = cohorts["answerable"]
    ans_returned = sum(r["by_k"][k]["returned_count"] for r in ans)
    ans_ref = sum(r["by_k"][k]["parser_tagged_references_hits"] for r in ans)
    ans_bib = sum(r["by_k"][k]["heuristic_bibliography_hits"] for r in ans)

    contamination = {
        "all_queries": {
            "total_returned_chunks": all_returned,
            "parser_tagged_references_hits": all_ref,
            "parser_tagged_references_rate": all_ref / all_returned if all_returned else 0.0,
            "heuristic_bibliography_hits": all_bib,
            "heuristic_bibliography_rate": all_bib / all_returned if all_returned else 0.0,
            "queries_with_any_parser_ref_hit": sum(
                1 for r in q_records if r["by_k"][k]["parser_tagged_references_hits"] > 0
            ),
        },
        "answerable_queries": {
            "total_returned_chunks": ans_returned,
            "parser_tagged_references_hits": ans_ref,
            "parser_tagged_references_rate": ans_ref / ans_returned if ans_returned else 0.0,
            "heuristic_bibliography_hits": ans_bib,
            "heuristic_bibliography_rate": ans_bib / ans_returned if ans_returned else 0.0,
        },
        "note": (
            "Heuristic bibliography classification is secondary to parser "
            "section=='References' because dense Related Work discussions can "
            "trigger false positives and short citation tails can cause false negatives."
        ),
    }

    return {
        "retrieval_gate_by_cohort": gate_stats,
        "gate_confusion_matrix": compute_gate_confusion_matrix(q_records, k),
        "contamination": contamination,
    }


# ---------------------------------------------------------------------------
# End-to-End Evaluation Runner
# ---------------------------------------------------------------------------


def check_topk_prefix_consistency(
    hits_small: List[Tuple[ParsedChunk, float]],
    hits_large: List[Tuple[ParsedChunk, float]],
    small_k: int = 6,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """
    Verifies whether `retrieve(q, top_k=small_k)` matches the first `small_k`
    items of an independent `retrieve(q, top_k=large_k)` call in both object
    identity order and floating-point score.
    """
    prefix = hits_large[:small_k]
    if len(hits_small) != len(prefix):
        return {
            "consistent": False,
            "reason": f"Length mismatch: top_{small_k}={len(hits_small)}, prefix={len(prefix)}",
        }

    for idx, ((c_s, s_s), (c_l, s_l)) in enumerate(zip(hits_small, prefix)):
        if id(c_s) != id(c_l):
            return {
                "consistent": False,
                "reason": f"Identity mismatch at rank {idx + 1}: {c_s.chunk_id} != {c_l.chunk_id}",
            }
        if not math.isclose(float(s_s), float(s_l), rel_tol=0.0, abs_tol=tol):
            return {
                "consistent": False,
                "reason": f"Score mismatch at rank {idx + 1}: {s_s} != {s_l}",
            }

    return {"consistent": True, "reason": None}


def _collect_git_metadata() -> Dict[str, Any]:
    def _run_git(args: List[str]) -> Optional[str]:
        try:
            res = subprocess.run(
                ["git", *args],
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return res.stdout.strip() if res.returncode == 0 else None
        except Exception:
            return None

    sha = _run_git(["rev-parse", "HEAD"])
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status_raw = _run_git(["status", "--short"])
    status_lines = [line for line in (status_raw or "").splitlines() if line.strip()]
    is_dirty = len(status_lines) > 0
    return {
        "commit_sha": sha,
        "commit_sha_note": (
            "Reflects pre-edit HEAD base commit; working tree has uncommitted changes."
            if is_dirty
            else "Clean HEAD commit."
        ),
        "branch": branch,
        "is_dirty": is_dirty,
        "git_dirty": is_dirty,
        "modified_files": status_lines,
        "status_short": status_lines,
    }


def _collect_runtime_metadata() -> Dict[str, Any]:
    pkg_names = [
        "pymupdf",
        "numpy",
        "rank-bm25",
        "pydantic",
        "google-genai",
        "streamlit",
        "fastembed",
        "onnxruntime",
        "tokenizers",
        "huggingface-hub",
    ]
    versions: Dict[str, Optional[str]] = {}
    for name in pkg_names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
    }


def _resolve_dense_query_instruction_flag(mode: str) -> Optional[bool]:
    if mode == "default":
        return None
    if mode == "enabled":
        return True
    if mode == "disabled":
        return False
    raise ValueError(
        f"Invalid dense_query_instruction {mode!r}; expected 'default', 'enabled', or 'disabled'."
    )


def _compute_hybrid_candidate_pool_diagnostics(
    questions: Sequence[Dict[str, Any]],
    retriever: Any,
    sidecar_by_id: Dict[int, ChunkMeta],
    raw_hits_by_qid: Dict[str, Dict[int, List[Tuple[ParsedChunk, float]]]],
    *,
    anchor_match_mode: str,
    eff_use_query_instruction: bool,
    k_values: Sequence[int],
) -> Dict[str, Any]:
    """
    Separately measures pre-truncation candidate-pool membership and gold
    evidence availability across the union of active signals (`weight > 0.0`).
    For `dense_weight == 0.0`, dense retrieval is never queried so neural models
    stay uninitialized.
    """
    eff_depth = min(int(retriever.candidate_depth), len(retriever.chunks))
    per_q_pool: List[Dict[str, Any]] = []

    req_ev_in_pool = 0
    req_ev_total = 0
    req_fg_in_pool = 0
    req_fg_total = 0
    q_complete_in_pool = 0
    ans_count = 0
    multi_count = 0
    multi_complete_in_pool = 0

    union_sizes: List[int] = []
    bm25_sizes: List[int] = []
    tfidf_sizes: List[int] = []
    dense_sizes: List[int] = []
    uniq_bm25_sizes: List[int] = []
    uniq_tfidf_sizes: List[int] = []
    uniq_dense_sizes: List[int] = []
    ov_bm25_tfidf: List[int] = []
    ov_bm25_dense: List[int] = []
    ov_tfidf_dense: List[int] = []
    ov_all3: List[int] = []

    evidence_status_counts: Dict[str, Dict[str, int]] = {
        f"@{k}": {"in_topk": 0, "in_pool_outside_topk": 0, "missing_from_pool": 0}
        for k in k_values
    }
    evidence_gap_details: List[Dict[str, Any]] = []

    for q in questions:
        qid = q["question_id"]
        q_text = q["question"]

        bm25_ids: Set[int] = set()
        tfidf_ids: Set[int] = set()
        dense_ids: Set[int] = set()

        if q_text.strip() and retriever.chunks:
            if retriever.bm25_weight > 0.0 and retriever.lexical_retriever is not None:
                for ch, sc in retriever.lexical_retriever.retrieve_bm25(
                    q_text, top_k=eff_depth
                ):
                    if float(sc) > 0.0:
                        bm25_ids.add(id(ch))
            if retriever.tfidf_weight > 0.0 and retriever.lexical_retriever is not None:
                for ch, sc in retriever.lexical_retriever.retrieve_tfidf(
                    q_text, top_k=eff_depth
                ):
                    if float(sc) > 0.0:
                        tfidf_ids.add(id(ch))
            if retriever.dense_weight > 0.0 and retriever.dense_retriever is not None:
                for dh in retriever.dense_retriever.retrieve_with_diagnostics(
                    q_text,
                    top_k=eff_depth,
                    use_query_instruction=eff_use_query_instruction,
                ):
                    dense_ids.add(id(dh.chunk))

        union_ids = bm25_ids | tfidf_ids | dense_ids
        union_metas = [sidecar_by_id[cid] for cid in union_ids if cid in sidecar_by_id]
        union_keys = sorted(m.global_chunk_key for m in union_metas)

        u_cnt = len(union_ids)
        ub = len(bm25_ids - tfidf_ids - dense_ids)
        ut = len(tfidf_ids - bm25_ids - dense_ids)
        ud = len(dense_ids - bm25_ids - tfidf_ids)
        bt = len(bm25_ids & tfidf_ids)
        bd = len(bm25_ids & dense_ids)
        td_cnt = len(tfidf_ids & dense_ids)
        all3 = len(bm25_ids & tfidf_ids & dense_ids)

        union_sizes.append(u_cnt)
        bm25_sizes.append(len(bm25_ids))
        tfidf_sizes.append(len(tfidf_ids))
        dense_sizes.append(len(dense_ids))
        uniq_bm25_sizes.append(ub)
        uniq_tfidf_sizes.append(ut)
        uniq_dense_sizes.append(ud)
        ov_bm25_tfidf.append(bt)
        ov_bm25_dense.append(bd)
        ov_tfidf_dense.append(td_cnt)
        ov_all3.append(all3)

        pool_q_rec: Dict[str, Any] = {
            "question_id": qid,
            "answerable": bool(q["answerable"]),
            "union_count": u_cnt,
            "bm25_count": len(bm25_ids),
            "tfidf_count": len(tfidf_ids),
            "dense_count": len(dense_ids),
            "unique_bm25": ub,
            "unique_tfidf": ut,
            "unique_dense": ud,
            "overlap_bm25_tfidf": bt,
            "overlap_bm25_dense": bd,
            "overlap_tfidf_dense": td_cnt,
            "overlap_all_three": all3,
            "union_chunk_keys_sha256": hashlib.sha256(
                "|".join(union_keys).encode("utf-8")
            ).hexdigest(),
        }

        if q["answerable"]:
            ans_count += 1
            req_evs = [ev for ev in q["gold_evidence"] if ev["requirement"] == "required"]
            match_key = "strict_match" if anchor_match_mode == "all" else "any_match"

            pool_ev_res: Dict[str, Dict[str, Any]] = {}
            for ev in req_evs:
                res_p = evaluate_evidence_against_metas(ev, union_metas)
                pool_ev_res[ev["evidence_id"]] = res_p
                req_ev_total += 1
                in_pool = bool(res_p["strict_match"])
                if in_pool:
                    req_ev_in_pool += 1

                per_ev_k_status: Dict[str, str] = {}
                for k in k_values:
                    k_metas = [sidecar_by_id[id(ch)] for ch, _ in raw_hits_by_qid[qid][k]]
                    in_k = bool(evaluate_evidence_against_metas(ev, k_metas)["strict_match"])
                    if in_k:
                        status = "in_topk"
                    elif in_pool:
                        status = "in_pool_outside_topk"
                    else:
                        status = "missing_from_pool"
                    evidence_status_counts[f"@{k}"][status] += 1
                    per_ev_k_status[f"@{k}"] = status

                if any(st != "in_topk" for st in per_ev_k_status.values()):
                    evidence_gap_details.append(
                        {
                            "question_id": qid,
                            "evidence_id": ev["evidence_id"],
                            "document_id": ev["document_id"],
                            "pdf_page": ev["pdf_page"],
                            "in_pool": in_pool,
                            "status_by_k": per_ev_k_status,
                        }
                    )

            fg_cov, fg_tot, _ = _evaluate_fact_groups(req_evs, pool_ev_res, match_key)
            req_fg_in_pool += fg_cov
            req_fg_total += fg_tot
            q_comp = fg_tot > 0 and fg_cov == fg_tot
            if q_comp:
                q_complete_in_pool += 1

            req_docs = {ev["document_id"] for ev in req_evs}
            is_multi = len(req_docs) >= 2
            multi_comp = False
            if is_multi:
                multi_count += 1
                docs_ok = True
                for d_id in req_docs:
                    d_evs = [ev for ev in req_evs if ev["document_id"] == d_id]
                    dc, dt, _ = _evaluate_fact_groups(d_evs, pool_ev_res, match_key)
                    if dt == 0 or dc != dt:
                        docs_ok = False
                        break
                multi_comp = docs_ok and q_comp
                if multi_comp:
                    multi_complete_in_pool += 1

            pool_q_rec["req_ev_in_pool"] = sum(
                1 for r in pool_ev_res.values() if r["strict_match"]
            )
            pool_q_rec["req_ev_total"] = len(req_evs)
            pool_q_rec["req_fg_in_pool"] = fg_cov
            pool_q_rec["req_fg_total"] = fg_tot
            pool_q_rec["complete_in_pool"] = q_comp
            pool_q_rec["multi_paper_complete_in_pool"] = multi_comp if is_multi else None

        per_q_pool.append(pool_q_rec)

    def _mean(vals: Sequence[int]) -> float:
        return float(sum(vals) / len(vals)) if vals else 0.0

    union_digest = hashlib.sha256(
        "\n".join(
            f"{r['question_id']}:{r['union_chunk_keys_sha256']}" for r in per_q_pool
        ).encode("utf-8")
    ).hexdigest()

    return {
        "effective_candidate_depth": eff_depth,
        "corpus_union_signature_sha256": union_digest,
        "mean_counts_all_queries": {
            "unique_candidates": _mean(union_sizes),
            "bm25": _mean(bm25_sizes),
            "tfidf": _mean(tfidf_sizes),
            "dense": _mean(dense_sizes),
            "unique_to_bm25": _mean(uniq_bm25_sizes),
            "unique_to_tfidf": _mean(uniq_tfidf_sizes),
            "unique_to_dense": _mean(uniq_dense_sizes),
            "overlap_bm25_tfidf": _mean(ov_bm25_tfidf),
            "overlap_bm25_dense": _mean(ov_bm25_dense),
            "overlap_tfidf_dense": _mean(ov_tfidf_dense),
            "overlap_all_three": _mean(ov_all3),
        },
        "answerable_pool_evidence_availability": {
            "answerable_questions": ans_count,
            "strict_req_ev_in_pool": req_ev_in_pool,
            "strict_req_ev_total": req_ev_total,
            "strict_req_ev_rate": req_ev_in_pool / req_ev_total if req_ev_total else 0.0,
            "req_fg_in_pool": req_fg_in_pool,
            "req_fg_total": req_fg_total,
            "req_fg_rate": req_fg_in_pool / req_fg_total if req_fg_total else 0.0,
            "questions_complete_in_pool": q_complete_in_pool,
            "question_complete_rate": q_complete_in_pool / ans_count if ans_count else 0.0,
            "multi_paper_questions": multi_count,
            "multi_paper_complete_in_pool": multi_complete_in_pool,
            "multi_paper_complete_rate": (
                multi_complete_in_pool / multi_count if multi_count else None
            ),
        },
        "evidence_funnel_by_k": evidence_status_counts,
        "evidence_gaps_detail": evidence_gap_details,
        "per_question_pool": per_q_pool,
    }


def _compute_rerank_diagnostics(
    questions: Sequence[Dict[str, Any]],
    retriever: Any,
    sidecar_by_id: Dict[int, ChunkMeta],
    raw_hits_by_qid: Dict[str, Dict[int, List[Tuple[ParsedChunk, float]]]],
    per_question_records: List[Dict[str, Any]],
    *,
    anchor_match_mode: str,
    eff_use_query_instruction: bool,
    k_values: Sequence[int],
) -> Dict[str, Any]:
    """
    Runs a separate untimed post-pass for `--retriever reranked` to verify
    `retrieve()` vs `retrieve_with_diagnostics()` parity, measure isolated
    sub-stage timings (`stage1_pool_ms`, `window_prep_ms`, `ce_score_pairs_ms`,
    `parent_maxsim_rank_ms`), collect pair-expansion statistics, and check
    read-only window-level required gold evidence availability without mutating
    `ParsedChunk` objects or primary metrics.
    """
    from utils.reranker import (
        _QueryPairBudgetAdapter,
        _build_query_dependent_window_config,
        _expand_parent_windows,
    )

    max_k = max(k_values)
    parity_mismatches: List[str] = []
    stage1_latencies: List[float] = []
    window_prep_latencies: List[float] = []
    ce_score_latencies: List[float] = []
    maxsim_rank_latencies: List[float] = []
    gate_latencies: List[float] = []
    selection_latencies: List[float] = []

    candidate_parents_per_q: List[int] = []
    scored_pairs_per_q: List[int] = []
    expansion_mult_per_q: List[float] = []
    lexical_only_per_q: List[int] = []
    all_pair_tokens: List[int] = []
    total_reused_windows = 0
    total_adaptive_windows = 0
    total_lexical_only_windows = 0
    oversized_pairs_total = 0
    unique_parents_all_ok = True
    per_question_expansion: List[Dict[str, Any]] = []

    ans_req_ev_total = 0
    ans_req_ev_parent_pool = 0
    ans_req_ev_window_union = 0
    ans_req_ev_single_window = 0
    ans_req_ev_split_broken = 0
    split_broken_details: List[Dict[str, Any]] = []
    winning_win_avail_by_k: Dict[str, Dict[str, int]] = {
        f"@{k}": {"parent_topk_strict_ev": 0, "winning_window_topk_strict_ev": 0}
        for k in k_values
    }

    hybrid_ret = retriever.hybrid_retriever
    ce = retriever.reranker
    max_joint = int(ce.config.max_tokens)

    for idx, q in enumerate(questions):
        qid = q["question_id"]
        q_text = q["question"]
        cleaned_q = q_text.strip()

        gated_max = (
            retriever.retrieve_with_gate(q_text, top_k=max_k)
            if hasattr(retriever, "retrieve_with_gate")
            else None
        )
        diag_max = (
            gated_max.hits
            if gated_max is not None
            else retriever.retrieve_with_diagnostics(q_text, top_k=max_k)
        )
        for k_val in k_values:
            diag_k = diag_max[:k_val]
            primary_k = raw_hits_by_qid[qid][k_val]
            if len(diag_k) != len(primary_k) or any(
                id(dh.chunk) != id(ph[0])
                or not math.isclose(float(dh.score), float(ph[1]), rel_tol=0.0, abs_tol=1e-5)
                for dh, ph in zip(diag_k, primary_k)
            ):
                parity_mismatches.append(f"{qid}@{k_val}")

        if gated_max is not None:
            gd = gated_max.gate_decision
            per_question_records[idx]["relevance_gate"] = {
                "enabled": bool(gd.enabled),
                "passed": bool(gd.passed),
                "decision": gd.decision,
                "reason": gd.reason,
                "max_raw_logit": gd.max_raw_logit,
                "min_raw_logit": gd.min_raw_logit,
                "applied_threshold": gd.applied_threshold,
                "candidate_count": int(gd.candidate_count),
                "pre_gate_max_raw_logit": gd.max_raw_logit,
                "post_gate_returned_hits": {
                    f"@{k_v}": len(raw_hits_by_qid[qid][k_v]) for k_v in k_values
                },
            }
            from utils.relevance_gate import evaluate_relevance_gate

            t_g = time.perf_counter()
            _ = evaluate_relevance_gate(
                gated_max.raw_scored_pool, getattr(retriever, "relevance_gate", None)
            )
            gate_latencies.append((time.perf_counter() - t_g) * 1000.0)

        diag_hits_by_id = {id(dh.chunk): dh for dh in diag_max}
        per_question_records[idx]["rerank_diagnostics"] = [
            {
                "rank": r_idx + 1,
                "document_id": sidecar_by_id[id(dh.chunk)].document_id,
                "pdf_page": int(dh.chunk.page_number),
                "chunk_id": dh.chunk.chunk_id,
                "score": float(dh.score),
                "stage1_rrf_rank": dh.stage1_rrf_rank,
                "stage1_rrf_score": float(dh.stage1_rrf_score),
                "bm25_rank": dh.bm25_rank,
                "tfidf_rank": dh.tfidf_rank,
                "dense_rank": dh.dense_rank,
                "bm25_rrf": float(dh.bm25_rrf),
                "tfidf_rrf": float(dh.tfidf_rrf),
                "dense_rrf": float(dh.dense_rrf),
                "bm25_score": dh.bm25_score,
                "tfidf_score": dh.tfidf_score,
                "dense_score": dh.dense_score,
                "best_dense_window_id": dh.best_dense_window_id,
                "best_rerank_window_id": dh.best_rerank_window_id,
                "best_rerank_window_index": dh.best_rerank_window_index,
                "best_rerank_pair_token_count": dh.best_rerank_pair_token_count,
                "scored_window_count": dh.scored_window_count,
                "rerank_window_source": dh.rerank_window_source,
                "rerank_score": float(dh.rerank_score) if dh.rerank_score is not None else float(dh.score),
                "rerank_rank": dh.rerank_rank if dh.rerank_rank is not None else (r_idx + 1),
                "selection_rank": dh.selection_rank,
                "selection_score": dh.selection_score,
                "norm_relevance": dh.norm_relevance,
                "redundancy_penalty": dh.redundancy_penalty,
                "page_penalty": dh.page_penalty,
                "doc_coverage_bonus": dh.doc_coverage_bonus,
                "document_key": dh.document_key,
                "doc_scope_mode": dh.doc_scope_mode,
            }
            for r_idx, dh in enumerate(diag_max)
        ]
        if getattr(retriever, "evidence_selector", None) is not None and hasattr(
            retriever, "_scope_detector"
        ):
            scope_res = retriever._scope_detector.detect(q_text)
            per_question_records[idx]["doc_scope"] = {
                "mode": scope_res.mode,
                "matched_doc_keys": list(scope_res.matched_doc_keys),
                "coverage_target_keys": list(scope_res.coverage_target_keys),
                "matched_aliases": {
                    k: list(v) for k, v in scope_res.matched_aliases.items()
                },
                "source": scope_res.source,
            }

        # Isolated sub-stage timings + window-level gold check
        t_s1 = time.perf_counter()
        stage1_hits = (
            hybrid_ret.retrieve_candidate_pool(
                cleaned_q, use_query_instruction=eff_use_query_instruction
            )
            if cleaned_q
            else []
        )
        stage1_latencies.append((time.perf_counter() - t_s1) * 1000.0)

        t_wp = time.perf_counter()
        unique_candidates = []
        seen_pids: Set[int] = set()
        for s1_r, hit in enumerate(stage1_hits, start=1):
            pid = id(hit.chunk)
            if pid in seen_pids:
                unique_parents_all_ok = False
                continue
            seen_pids.add(pid)
            p_idx = retriever._parent_index_by_id.get(pid, hit.parent_index)
            unique_candidates.append((s1_r, p_idx, hit))

        exp_windows = []
        if unique_candidates:
            q_pair_overhead = ce.count_pair_tokens(cleaned_q, "")
            rem_budget = max_joint - q_pair_overhead
            pair_adapter = _QueryPairBudgetAdapter(ce, cleaned_q)
            acfg = _build_query_dependent_window_config(rem_budget)
            for s1_r, p_idx, hit in unique_candidates:
                exp_windows.extend(
                    _expand_parent_windows(
                        cleaned_q,
                        hit,
                        p_idx,
                        s1_r,
                        reranker=ce,
                        prebuilt_windows=retriever._prebuilt_windows_by_parent_id.get(
                            id(hit.chunk)
                        ),
                        pair_adapter=pair_adapter,
                        adaptive_window_config=acfg,
                    )
                )
        window_prep_latencies.append((time.perf_counter() - t_wp) * 1000.0)

        t_ce = time.perf_counter()
        pairs = [(cleaned_q, ew.window.text) for ew in exp_windows]
        ce_scores = (
            ce.score_pairs(pairs, batch_size=retriever.batch_size) if pairs else []
        )
        ce_score_latencies.append((time.perf_counter() - t_ce) * 1000.0)

        t_rk = time.perf_counter()
        pooled: Dict[int, Tuple[float, int, Any, int]] = {}
        for ew, raw_sc in zip(exp_windows, ce_scores):
            pid = id(ew.parent_chunk)
            sc = float(raw_sc)
            cur = pooled.get(pid)
            if cur is None or sc > cur[0] or (sc == cur[0] and ew.window.window_index < cur[3]):
                pooled[pid] = (
                    sc,
                    (cur[1] + 1 if cur is not None else 1),
                    ew,
                    ew.window.window_index,
                )
            else:
                pooled[pid] = (cur[0], cur[1] + 1, cur[2], cur[3])
        ranked_p = sorted(pooled.values(), key=lambda tup: (-tup[0], tup[2].parent_index))
        _ = ranked_p[:max_k]
        maxsim_rank_latencies.append((time.perf_counter() - t_rk) * 1000.0)

        if (
            getattr(retriever, "evidence_selector", None) is not None
            and ranked_p
            and (gated_max is None or gated_max.gate_decision.passed)
        ):
            from utils.evidence_selector import canonical_document_key, select_diverse_evidence
            from utils.reranker import RerankRetrievalHit

            pool_hits_diag = [
                RerankRetrievalHit(
                    chunk=ew.parent_chunk,
                    score=float(sc),
                    parent_index=int(ew.parent_index),
                    stage1_rrf_rank=int(ew.stage1_rrf_rank),
                    stage1_rrf_score=float(ew.hit.score),
                    bm25_rank=ew.hit.bm25_rank,
                    tfidf_rank=ew.hit.tfidf_rank,
                    dense_rank=ew.hit.dense_rank,
                    bm25_rrf=float(ew.hit.bm25_rrf),
                    tfidf_rrf=float(ew.hit.tfidf_rrf),
                    dense_rrf=float(ew.hit.dense_rrf),
                    bm25_score=ew.hit.bm25_score,
                    tfidf_score=ew.hit.tfidf_score,
                    dense_score=ew.hit.dense_score,
                    best_dense_window_id=ew.hit.best_window_id,
                    best_dense_window_index=ew.hit.best_window_index,
                    best_dense_window_text=ew.hit.best_window_text,
                    best_dense_window_token_count=ew.hit.best_window_token_count,
                    best_rerank_window_id=ew.window.window_id,
                    best_rerank_window_index=int(ew.window.window_index),
                    best_rerank_window_text=ew.window.text,
                    best_rerank_pair_token_count=int(ew.pair_token_count),
                    scored_window_count=int(cnt),
                    rerank_window_source=ew.window_source,
                    rerank_score=float(sc),
                    rerank_rank=r_i,
                    document_key=canonical_document_key(ew.parent_chunk),
                )
                for r_i, (sc, cnt, ew, _) in enumerate(ranked_p, start=1)
            ]
            t_sel = time.perf_counter()
            _ = select_diverse_evidence(
                cleaned_q,
                pool_hits_diag,
                top_k=max_k,
                config=retriever.evidence_selector,
                parent_vectors_by_id=getattr(retriever, "_parent_vectors_by_id", {}),
                scope_detector=getattr(retriever, "_scope_detector", None),
            )
            selection_latencies.append((time.perf_counter() - t_sel) * 1000.0)

        n_cands = len(unique_candidates)
        n_pairs = len(exp_windows)
        lex_only_cnt = sum(1 for _, _, h in unique_candidates if h.dense_rank is None)
        q_reused = sum(1 for ew in exp_windows if ew.window_source == "prebuilt_bge_reused")
        q_adapt = sum(1 for ew in exp_windows if ew.window_source == "adaptive_rewindowed")
        q_lexw = sum(1 for ew in exp_windows if ew.window_source == "lexical_only_windowed")
        q_ptoks = [ew.pair_token_count for ew in exp_windows]
        q_oversized = sum(1 for pt in q_ptoks if pt > max_joint)

        total_reused_windows += q_reused
        total_adaptive_windows += q_adapt
        total_lexical_only_windows += q_lexw
        oversized_pairs_total += q_oversized
        candidate_parents_per_q.append(n_cands)
        scored_pairs_per_q.append(n_pairs)
        expansion_mult_per_q.append(n_pairs / n_cands if n_cands else 0.0)
        lexical_only_per_q.append(lex_only_cnt)
        all_pair_tokens.extend(q_ptoks)

        per_question_expansion.append(
            {
                "question_id": qid,
                "candidate_parents": n_cands,
                "lexical_only_candidates": lex_only_cnt,
                "scored_pairs": n_pairs,
                "pair_expansion_multiplier": n_pairs / n_cands if n_cands else 0.0,
                "reused_bge_windows": q_reused,
                "adaptive_rewindowed": q_adapt,
                "lexical_only_windowed": q_lexw,
                "max_joint_tokens": max(q_ptoks) if q_ptoks else 0,
                "oversized_pairs": q_oversized,
            }
        )

        # Read-only window-level gold evidence check (never mutates ParsedChunk or primary metrics)
        if q["answerable"]:
            parent_pool_metas = [sidecar_by_id[id(h.chunk)] for _, _, h in unique_candidates]
            all_win_metas = [
                ChunkMeta(
                    document_id=sidecar_by_id[id(ew.parent_chunk)].document_id,
                    global_idx=i,
                    global_chunk_key=ew.window.window_id,
                    pdf_page=int(ew.parent_chunk.page_number),
                    section=ew.parent_chunk.section,
                    is_table=bool(ew.parent_chunk.is_table),
                    norm_text=normalize_for_eval(ew.window.text),
                )
                for i, ew in enumerate(exp_windows)
            ]
            req_evs = [ev for ev in q["gold_evidence"] if ev["requirement"] == "required"]
            for ev in req_evs:
                ans_req_ev_total += 1
                p_ok = bool(evaluate_evidence_against_metas(ev, parent_pool_metas)["strict_match"])
                w_union_ok = bool(evaluate_evidence_against_metas(ev, all_win_metas)["strict_match"])
                single_ok = any(
                    bool(evaluate_evidence_against_metas(ev, [wm])["strict_match"])
                    for wm in all_win_metas
                )
                if p_ok:
                    ans_req_ev_parent_pool += 1
                if w_union_ok:
                    ans_req_ev_window_union += 1
                if single_ok:
                    ans_req_ev_single_window += 1
                if p_ok and not w_union_ok:
                    ans_req_ev_split_broken += 1
                    split_broken_details.append(
                        {
                            "question_id": qid,
                            "evidence_id": ev["evidence_id"],
                            "document_id": ev["document_id"],
                            "pdf_page": ev["pdf_page"],
                        }
                    )

            for k_val in k_values:
                k_hits = raw_hits_by_qid[qid][k_val]
                k_parent_metas = [sidecar_by_id[id(ch)] for ch, _ in k_hits]
                k_win_metas = []
                for w_i, (ch, _) in enumerate(k_hits):
                    dh = diag_hits_by_id.get(id(ch))
                    w_txt = dh.best_rerank_window_text if dh is not None else ch.text
                    k_win_metas.append(
                        ChunkMeta(
                            document_id=sidecar_by_id[id(ch)].document_id,
                            global_idx=w_i,
                            global_chunk_key=dh.best_rerank_window_id if dh is not None else ch.chunk_id,
                            pdf_page=int(ch.page_number),
                            section=ch.section,
                            is_table=bool(ch.is_table),
                            norm_text=normalize_for_eval(w_txt),
                        )
                    )
                for ev in req_evs:
                    if evaluate_evidence_against_metas(ev, k_parent_metas)["strict_match"]:
                        winning_win_avail_by_k[f"@{k_val}"]["parent_topk_strict_ev"] += 1
                    if evaluate_evidence_against_metas(ev, k_win_metas)["strict_match"]:
                        winning_win_avail_by_k[f"@{k_val}"]["winning_window_topk_strict_ev"] += 1

    if parity_mismatches:
        raise AssertionError(
            f"Parity failure between reranked retrieve() and retrieve_with_diagnostics() for: {parity_mismatches}"
        )

    def _fmean(vals: Sequence[float]) -> float:
        return float(sum(vals) / len(vals)) if vals else 0.0

    rerank_summary = {
        "diagnostics_parity_verified": True,
        "unique_parents_verified": unique_parents_all_ok,
        "oversized_pairs_total": oversized_pairs_total,
        "candidate_parents_mean": _fmean(candidate_parents_per_q),
        "candidate_parents_min": min(candidate_parents_per_q) if candidate_parents_per_q else 0,
        "candidate_parents_max": max(candidate_parents_per_q) if candidate_parents_per_q else 0,
        "lexical_only_candidates_mean": _fmean(lexical_only_per_q),
        "scored_pairs_mean": _fmean(scored_pairs_per_q),
        "scored_pairs_min": min(scored_pairs_per_q) if scored_pairs_per_q else 0,
        "scored_pairs_max": max(scored_pairs_per_q) if scored_pairs_per_q else 0,
        "pair_expansion_multiplier_mean": _fmean(expansion_mult_per_q),
        "window_sources_total": {
            "prebuilt_bge_reused": total_reused_windows,
            "adaptive_rewindowed": total_adaptive_windows,
            "lexical_only_windowed": total_lexical_only_windows,
        },
        "pair_token_distribution": _score_summary([float(t) for t in all_pair_tokens]),
        "window_level_evidence_diagnostics": {
            "answerable_required_evidence_total": ans_req_ev_total,
            "parent_pool_strict_available": ans_req_ev_parent_pool,
            "ce_window_union_strict_available": ans_req_ev_window_union,
            "single_ce_window_strict_available": ans_req_ev_single_window,
            "broken_by_adaptive_window_split": ans_req_ev_split_broken,
            "split_broken_details": split_broken_details,
            "topk_parent_vs_winning_window_strict": winning_win_avail_by_k,
        },
        "per_question_expansion": per_question_expansion,
        "substage_latency_ms": {
            "stage1_hybrid_pool_ms": _latency_summary(stage1_latencies),
            "window_prep_ms": _latency_summary(window_prep_latencies),
            "ce_score_pairs_ms": _latency_summary(ce_score_latencies),
            "parent_maxsim_rank_ms": _latency_summary(maxsim_rank_latencies),
            "relevance_gate_ms": (
                _latency_summary(gate_latencies) if gate_latencies else None
            ),
            "evidence_selection_ms": (
                _latency_summary(selection_latencies) if selection_latencies else None
            ),
        },
    }
    return rerank_summary


def _resolve_evidence_selector_config(
    *,
    retriever_type: str,
    evidence_selector_config: Any = None,
    mmr_lambda: Optional[float] = None,
    page_redundancy_penalty: Optional[float] = None,
    doc_coverage_bonus: Optional[float] = None,
    disable_doc_scope: bool = False,
) -> Any:
    """Validates and builds optional post-reranking EvidenceSelectorConfig."""
    has_scalar = (
        mmr_lambda is not None
        or page_redundancy_penalty is not None
        or doc_coverage_bonus is not None
        or bool(disable_doc_scope)
    )
    if retriever_type != "reranked":
        if evidence_selector_config is not None or has_scalar:
            raise ValueError(
                "Evidence selector options (evidence_selector_config, mmr_lambda, "
                "page_redundancy_penalty, doc_coverage_bonus, disable_doc_scope) "
                "are only valid with retriever_type='reranked'."
            )
        return None
    if evidence_selector_config is not None and has_scalar:
        raise ValueError(
            "Pass either evidence_selector_config or individual selector parameters "
            "(mmr_lambda, page_redundancy_penalty, doc_coverage_bonus, disable_doc_scope), not both."
        )
    if evidence_selector_config is not None:
        return evidence_selector_config
    if not has_scalar:
        return None

    from utils.evidence_selector import (
        DEFAULT_DOC_COVERAGE_BONUS,
        DEFAULT_MMR_LAMBDA,
        DEFAULT_PAGE_REDUNDANCY_PENALTY,
        EvidenceSelectorConfig,
    )

    return EvidenceSelectorConfig(
        lambda_mmr=DEFAULT_MMR_LAMBDA if mmr_lambda is None else float(mmr_lambda),
        page_penalty=(
            DEFAULT_PAGE_REDUNDANCY_PENALTY
            if page_redundancy_penalty is None
            else float(page_redundancy_penalty)
        ),
        doc_coverage_bonus=(
            DEFAULT_DOC_COVERAGE_BONUS
            if doc_coverage_bonus is None
            else float(doc_coverage_bonus)
        ),
        enable_doc_scope_detection=not bool(disable_doc_scope),
    )


def _resolve_relevance_gate_config(
    *,
    retriever_type: str,
    relevance_gate_config: Any = None,
    relevance_threshold: Optional[float] = None,
) -> Any:
    """Validates and builds optional retrieval-level RelevanceGateConfig."""
    has_scalar = relevance_threshold is not None
    if retriever_type != "reranked":
        if relevance_gate_config is not None or has_scalar:
            raise ValueError(
                "Relevance gate options (relevance_gate_config, relevance_threshold) "
                "are only valid with retriever_type='reranked'."
            )
        return None
    if relevance_gate_config is not None and has_scalar:
        raise ValueError(
            "Pass either relevance_gate_config or relevance_threshold, not both."
        )
    from utils.relevance_gate import RelevanceGateConfig

    if relevance_gate_config is not None:
        if not isinstance(relevance_gate_config, RelevanceGateConfig):
            raise ValueError(
                "relevance_gate_config must be RelevanceGateConfig or None, got "
                f"{type(relevance_gate_config).__name__}."
            )
        return relevance_gate_config
    if not has_scalar:
        return None
    return RelevanceGateConfig(enabled=True, threshold=relevance_threshold)


def run_retrieval_evaluation(
    *,
    split: str = "dev",
    dataset_path: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    top_k_values: Sequence[int] = (6, 10),
    anchor_match_mode: str = "all",
    max_chunk_chars: int = 1800,
    overlap_chars: int = 150,
    exclude_references: bool = True,
    retriever_type: str = "lexical",
    dense_query_instruction: str = "default",
    bm25_weight: float = 1.0,
    tfidf_weight: float = 1.0,
    dense_weight: float = 1.0,
    rrf_constant: float = 60.0,
    candidate_depth: int = 30,
    hybrid_query_instruction: str = "enabled",
    include_ungated_diagnostics: bool = False,
    dense_embedder: Any = None,
    dense_window_config: Any = None,
    dense_cache: Any = None,
    hybrid_lexical_retriever: Any = None,
    hybrid_dense_retriever: Any = None,
    rerank_model: Optional[str] = None,
    rerank_batch_size: Optional[int] = None,
    rerank_expected_model_sha256: Optional[str] = None,
    rerank_expected_tokenizer_sha256: Optional[str] = None,
    cross_encoder: Any = None,
    evidence_selector_config: Any = None,
    mmr_lambda: Optional[float] = None,
    page_redundancy_penalty: Optional[float] = None,
    doc_coverage_bonus: Optional[float] = None,
    disable_doc_scope: bool = False,
    relevance_gate_config: Any = None,
    relevance_threshold: Optional[float] = None,
    parser_fn=None,
) -> Dict[str, Any]:
    """
    Runs end-to-end verification, corpus parsing/indexing, retrieval timing,
    metric aggregation, prefix consistency check, and optional diagnostics.
    """
    if retriever_type not in ("lexical", "dense", "hybrid", "reranked"):
        raise ValueError(
            f"Unsupported retriever_type {retriever_type!r}; expected 'lexical', 'dense', 'hybrid', or 'reranked'."
        )
    if dense_query_instruction not in ("default", "enabled", "disabled"):
        raise ValueError(
            f"Invalid dense_query_instruction {dense_query_instruction!r}; "
            f"expected 'default', 'enabled', or 'disabled'."
        )
    if hybrid_query_instruction not in ("enabled", "disabled"):
        raise ValueError(
            f"Invalid hybrid_query_instruction {hybrid_query_instruction!r}; "
            f"expected 'enabled' or 'disabled'."
        )
    if retriever_type != "dense" and dense_query_instruction != "default":
        raise ValueError(
            "dense_query_instruction ('enabled'/'disabled') is only valid with retriever_type='dense'."
        )
    if retriever_type != "reranked" and any(
        v is not None
        for v in (
            rerank_model,
            rerank_batch_size,
            rerank_expected_model_sha256,
            rerank_expected_tokenizer_sha256,
            cross_encoder,
        )
    ):
        raise ValueError(
            "Reranker options (rerank_model, rerank_batch_size, expected SHA-256 digests, cross_encoder) "
            "are only valid with retriever_type='reranked'."
        )

    resolved_selector_cfg = _resolve_evidence_selector_config(
        retriever_type=retriever_type,
        evidence_selector_config=evidence_selector_config,
        mmr_lambda=mmr_lambda,
        page_redundancy_penalty=page_redundancy_penalty,
        doc_coverage_bonus=doc_coverage_bonus,
        disable_doc_scope=disable_doc_scope,
    )
    resolved_gate_cfg = _resolve_relevance_gate_config(
        retriever_type=retriever_type,
        relevance_gate_config=relevance_gate_config,
        relevance_threshold=relevance_threshold,
    )

    dense_qi_override = _resolve_dense_query_instruction_flag(dense_query_instruction)
    hybrid_use_qi = hybrid_query_instruction == "enabled"

    k_values = tuple(sorted({int(k) for k in top_k_values}))
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError(f"top_k values must be positive integers; got {top_k_values}")

    if retriever_type in ("hybrid", "reranked"):
        from utils.hybrid_retriever import (
            _validate_positive_int,
            _validate_rrf_constant,
            _validate_weight,
        )

        bw = _validate_weight("bm25_weight", bm25_weight)
        tw = _validate_weight("tfidf_weight", tfidf_weight)
        dw = _validate_weight("dense_weight", dense_weight)
        if (bw + tw + dw) <= 0.0:
            raise ValueError("At least one hybrid weight must be > 0.0.")
        _ = _validate_rrf_constant(rrf_constant)
        cd = _validate_positive_int("candidate_depth", candidate_depth)
        if max(k_values) > cd:
            raise ValueError(
                f"max top_k ({max(k_values)}) cannot exceed candidate_depth ({cd})."
            )
    if retriever_type == "reranked" and rerank_batch_size is not None:
        if isinstance(rerank_batch_size, bool) or not isinstance(rerank_batch_size, int) or rerank_batch_size < 1:
            raise ValueError(
                f"rerank_batch_size must be a positive integer, got {rerank_batch_size!r}."
            )

    ds_path = dataset_path or DEFAULT_DATASET_PATHS.get(split)
    if ds_path is None:
        raise ValueError(f"Unsupported split '{split}' without --dataset path")

    _, verified_docs, verify_ms = verify_and_load_corpus_manifest(manifest_path, split)
    dataset, dataset_sha = load_and_validate_dataset(ds_path, split, verified_docs)
    questions = dataset["questions"]

    mem_before_index = _read_process_memory_mb()
    _, sidecar_by_id, retriever, corpus_info = build_corpus_index(
        verified_docs,
        max_chunk_chars=max_chunk_chars,
        overlap_chars=overlap_chars,
        parser_fn=parser_fn,
        exclude_references=exclude_references,
        retriever_type=retriever_type,
        dense_embedder=dense_embedder,
        dense_window_config=dense_window_config,
        dense_cache=dense_cache,
        bm25_weight=bm25_weight,
        tfidf_weight=tfidf_weight,
        dense_weight=dense_weight,
        rrf_constant=rrf_constant,
        candidate_depth=candidate_depth,
        hybrid_use_query_instruction=hybrid_use_qi,
        hybrid_lexical_retriever=hybrid_lexical_retriever,
        hybrid_dense_retriever=hybrid_dense_retriever,
        rerank_model=rerank_model,
        rerank_batch_size=rerank_batch_size,
        rerank_expected_model_sha256=rerank_expected_model_sha256,
        rerank_expected_tokenizer_sha256=rerank_expected_tokenizer_sha256,
        cross_encoder=cross_encoder,
        evidence_selector_config=resolved_selector_cfg,
        relevance_gate_config=resolved_gate_cfg,
    )
    mem_after_index = _read_process_memory_mb()

    parser_ceiling = compute_parser_evidence_ceiling(questions, sidecar_by_id)
    filtered_sidecar = {
        id(chunk): sidecar_by_id[id(chunk)]
        for chunk in retriever.chunks
        if id(chunk) in sidecar_by_id
    }
    filtered_ceiling = compute_parser_evidence_ceiling(questions, filtered_sidecar)
    parser_missing_ids = {
        ev["evidence_id"]
        for q_entry in parser_ceiling["missing_by_question"]
        for ev in q_entry["missing_evidence"]
    }
    removed_by_filter_evidence = [
        {"question_id": q_entry["question_id"], **ev}
        for q_entry in filtered_ceiling["missing_by_question"]
        for ev in q_entry["missing_evidence"]
        if ev["evidence_id"] not in parser_missing_ids
    ]

    # 1. Primary uninstrumented retrieve() timing pass
    latencies_by_k: Dict[int, List[float]] = {k: [] for k in k_values}
    raw_hits_by_qid: Dict[str, Dict[int, List[Tuple[ParsedChunk, float]]]] = {}
    retrieve_kwargs: Dict[str, Any] = {}
    if retriever_type == "dense":
        retrieve_kwargs["use_query_instruction"] = dense_qi_override
    elif retriever_type == "hybrid":
        retrieve_kwargs["use_query_instruction"] = hybrid_use_qi

    for q in questions:
        qid = q["question_id"]
        raw_hits_by_qid[qid] = {}
        for k in k_values:
            t0 = time.perf_counter()
            hits_k = retriever.retrieve(q["question"], top_k=k, **retrieve_kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_by_k[k].append(elapsed_ms)
            raw_hits_by_qid[qid][k] = hits_k
    mem_after_primary = _read_process_memory_mb()

    # 2. Evaluation matching, contamination, and prefix consistency (excluded from query latency)
    t_eval_start = time.perf_counter()
    per_question_records: List[Dict[str, Any]] = []
    prefix_mismatches: List[Dict[str, Any]] = []
    has_6_and_10 = (6 in k_values) and (10 in k_values)

    for idx, q in enumerate(questions):
        qid = q["question_id"]
        rec = evaluate_hits_for_question(
            q,
            raw_hits_by_qid[qid],
            sidecar_by_id,
            anchor_match_mode=anchor_match_mode,
            k_values=k_values,
        )
        for k in k_values:
            rec["by_k"][k]["query_latency_ms"] = latencies_by_k[k][idx]

        if has_6_and_10:
            chk = check_topk_prefix_consistency(
                raw_hits_by_qid[qid][6], raw_hits_by_qid[qid][10], small_k=6
            )
            rec["top6_equals_top10_prefix"] = chk["consistent"]
            if not chk["consistent"]:
                prefix_mismatches.append({"question_id": qid, "reason": chk["reason"]})

        per_question_records.append(rec)

    eval_matching_ms = (time.perf_counter() - t_eval_start) * 1000.0

    # 2b. Separate non-timed diagnostic parity pass + component breakdown
    dense_diag_summary: Optional[Dict[str, Any]] = None
    hybrid_diag_summary: Optional[Dict[str, Any]] = None
    rerank_diag_summary: Optional[Dict[str, Any]] = None
    candidate_pool_diag: Optional[Dict[str, Any]] = None

    if retriever_type == "dense" and hasattr(retriever, "retrieve_with_diagnostics"):
        max_k = max(k_values)
        query_embed_latencies: List[float] = []
        sim_rank_latencies: List[float] = []
        parity_mismatches: List[str] = []

        for idx, q in enumerate(questions):
            qid = q["question_id"]
            diag_hits = retriever.retrieve_with_diagnostics(
                q["question"], top_k=max_k, use_query_instruction=dense_qi_override
            )
            primary_hits = raw_hits_by_qid[qid][max_k]
            if len(diag_hits) != len(primary_hits) or any(
                id(dh.chunk) != id(ph[0])
                or not math.isclose(float(dh.score), float(ph[1]), rel_tol=0.0, abs_tol=1e-12)
                for dh, ph in zip(diag_hits, primary_hits)
            ):
                parity_mismatches.append(qid)

            per_question_records[idx]["dense_winning_windows"] = [
                {
                    "rank": r_idx + 1,
                    "document_id": sidecar_by_id[id(dh.chunk)].document_id,
                    "pdf_page": int(dh.chunk.page_number),
                    "chunk_id": dh.chunk.chunk_id,
                    "score": float(dh.score),
                    "best_window_id": dh.best_window_id,
                    "best_window_index": dh.best_window_index,
                    "best_window_token_count": dh.best_window_token_count,
                    "best_window_preview": dh.best_window_text[:200],
                }
                for r_idx, dh in enumerate(diag_hits)
            ]

            if getattr(retriever, "window_matrix", None) is not None and retriever.window_matrix.shape[0] > 0 and q["question"].strip():
                tq0 = time.perf_counter()
                q_vec = retriever.embedder.embed_query(
                    q["question"], use_query_instruction=dense_qi_override
                )
                tq_ms = (time.perf_counter() - tq0) * 1000.0
                query_embed_latencies.append(tq_ms)

                ts0 = time.perf_counter()
                raw_scores = retriever.window_matrix @ np.asarray(q_vec, dtype=np.float32)
                clipped = np.clip(raw_scores, -1.0, 1.0)
                n_p = len(retriever.chunks)
                p_scores = np.full(n_p, -np.inf, dtype=np.float64)
                for w_pos in range(len(retriever.windows)):
                    p_idx = int(retriever.window_parent_indices[w_pos])
                    sc = float(clipped[w_pos])
                    if sc > p_scores[p_idx]:
                        p_scores[p_idx] = sc
                _ = np.argsort(-p_scores, kind="stable")[:max_k]
                ts_ms = (time.perf_counter() - ts0) * 1000.0
                sim_rank_latencies.append(ts_ms)

        if parity_mismatches:
            raise AssertionError(
                f"Parity failure between retrieve() and retrieve_with_diagnostics() for: {parity_mismatches}"
            )
        dense_diag_summary = {
            "diagnostics_parity_verified": True,
            "warm_query_embedding_ms": _latency_summary(query_embed_latencies),
            "similarity_and_ranking_ms": _latency_summary(sim_rank_latencies),
        }

    elif retriever_type == "hybrid" and hasattr(retriever, "retrieve_with_diagnostics"):
        max_k = max(k_values)
        parity_mismatches_h: List[str] = []
        lex_cand_latencies: List[float] = []
        dense_cand_latencies: List[float] = []
        fusion_latencies: List[float] = []
        eff_depth = min(int(retriever.candidate_depth), len(retriever.chunks))

        for idx, q in enumerate(questions):
            qid = q["question_id"]
            for k_val in k_values:
                diag_k = retriever.retrieve_with_diagnostics(
                    q["question"], top_k=k_val, use_query_instruction=hybrid_use_qi
                )
                primary_k = raw_hits_by_qid[qid][k_val]
                if len(diag_k) != len(primary_k) or any(
                    id(dh.chunk) != id(ph[0])
                    or not math.isclose(float(dh.score), float(ph[1]), rel_tol=0.0, abs_tol=1e-12)
                    for dh, ph in zip(diag_k, primary_k)
                ):
                    parity_mismatches_h.append(f"{qid}@{k_val}")
                if k_val == max_k:
                    per_question_records[idx]["hybrid_diagnostics"] = [
                        {
                            "rank": r_idx + 1,
                            "document_id": sidecar_by_id[id(dh.chunk)].document_id,
                            "pdf_page": int(dh.chunk.page_number),
                            "chunk_id": dh.chunk.chunk_id,
                            "score": float(dh.score),
                            "bm25_rank": dh.bm25_rank,
                            "tfidf_rank": dh.tfidf_rank,
                            "dense_rank": dh.dense_rank,
                            "bm25_rrf": float(dh.bm25_rrf),
                            "tfidf_rrf": float(dh.tfidf_rrf),
                            "dense_rrf": float(dh.dense_rrf),
                            "bm25_score": dh.bm25_score,
                            "tfidf_score": dh.tfidf_score,
                            "dense_score": dh.dense_score,
                            "best_window_id": dh.best_window_id,
                            "best_window_index": dh.best_window_index,
                            "best_window_token_count": dh.best_window_token_count,
                        }
                        for r_idx, dh in enumerate(diag_k)
                    ]

            if retriever.chunks and q["question"].strip():
                tl0 = time.perf_counter()
                bm25_c, tfidf_c = [], []
                if retriever.bm25_weight > 0.0 and retriever.lexical_retriever is not None:
                    bm25_c = [
                        (retriever._resolve_parent_index(ch, "bm25"), float(sc))
                        for ch, sc in retriever.lexical_retriever.retrieve_bm25(
                            q["question"], top_k=eff_depth
                        )
                        if float(sc) > 0.0
                    ]
                if retriever.tfidf_weight > 0.0 and retriever.lexical_retriever is not None:
                    tfidf_c = [
                        (retriever._resolve_parent_index(ch, "tfidf"), float(sc))
                        for ch, sc in retriever.lexical_retriever.retrieve_tfidf(
                            q["question"], top_k=eff_depth
                        )
                        if float(sc) > 0.0
                    ]
                lex_cand_latencies.append((time.perf_counter() - tl0) * 1000.0)

                dense_c = []
                if retriever.dense_weight > 0.0 and retriever.dense_retriever is not None:
                    td0 = time.perf_counter()
                    d_hits = retriever.dense_retriever.retrieve_with_diagnostics(
                        q["question"],
                        top_k=eff_depth,
                        use_query_instruction=hybrid_use_qi,
                    )
                    dense_c = [
                        (retriever._resolve_parent_index(dh.chunk, "dense"), dh)
                        for dh in d_hits
                    ]
                    dense_cand_latencies.append((time.perf_counter() - td0) * 1000.0)

                tf0 = time.perf_counter()
                _ = retriever._fuse_weighted_rrf(bm25_c, tfidf_c, dense_c)
                fusion_latencies.append((time.perf_counter() - tf0) * 1000.0)

        if parity_mismatches_h:
            raise AssertionError(
                f"Parity failure between retrieve() and retrieve_with_diagnostics() for: {parity_mismatches_h}"
            )

        candidate_pool_diag = _compute_hybrid_candidate_pool_diagnostics(
            questions,
            retriever,
            sidecar_by_id,
            raw_hits_by_qid,
            anchor_match_mode=anchor_match_mode,
            eff_use_query_instruction=hybrid_use_qi,
            k_values=k_values,
        )
        hybrid_diag_summary = {
            "diagnostics_parity_verified": True,
            "lexical_candidates_ms": _latency_summary(lex_cand_latencies),
            "dense_candidates_ms": (
                _latency_summary(dense_cand_latencies) if dense_cand_latencies else None
            ),
            "rrf_fusion_ms": _latency_summary(fusion_latencies),
        }

    elif retriever_type == "reranked" and hasattr(retriever, "retrieve_with_diagnostics"):
        candidate_pool_diag = _compute_hybrid_candidate_pool_diagnostics(
            questions,
            retriever.hybrid_retriever,
            sidecar_by_id,
            raw_hits_by_qid,
            anchor_match_mode=anchor_match_mode,
            eff_use_query_instruction=hybrid_use_qi,
            k_values=k_values,
        )
        rerank_diag_summary = _compute_rerank_diagnostics(
            questions,
            retriever,
            sidecar_by_id,
            raw_hits_by_qid,
            per_question_records,
            anchor_match_mode=anchor_match_mode,
            eff_use_query_instruction=hybrid_use_qi,
            k_values=k_values,
        )

    # 3. Aggregate metrics & per-category breakdown
    aggregate_by_k: Dict[str, Any] = {}
    for k in k_values:
        ans_block = _aggregate_answerable_block(per_question_records, k)
        gate_contam = _aggregate_gate_and_contamination(per_question_records, k)

        by_cat: Dict[str, Any] = {}
        for cat in sorted({q["category"] for q in questions}):
            cat_recs = [r for r in per_question_records if r["category"] == cat]
            if cat == "unanswerable":
                empty_n = sum(1 for r in cat_recs if r["by_k"][k]["empty_hits"])
                by_cat[cat] = {
                    "question_count": len(cat_recs),
                    "empty_hit_count": empty_n,
                    "empty_hit_rate": empty_n / len(cat_recs) if cat_recs else 0.0,
                }
            else:
                by_cat[cat] = _aggregate_answerable_block(cat_recs, k)

        aggregate_by_k[f"@{k}"] = {
            **ans_block,
            **gate_contam,
            "by_category": by_cat,
        }

    # 4. Optional diagnostic ungated retrieval pass (lexical-only concept)
    ungated_diagnostics: Optional[Dict[str, Any]] = None
    ungated_elapsed_ms: Optional[float] = None
    if include_ungated_diagnostics and retriever_type == "lexical":
        t_ung = time.perf_counter()
        max_k = max(k_values)
        cohort_scores: Dict[str, List[float]] = {
            "answerable": [],
            "on_topic_near_miss": [],
            "off_topic": [],
        }
        cohort_topk: Dict[str, List[float]] = {
            "answerable": [],
            "on_topic_near_miss": [],
            "off_topic": [],
        }
        for q in questions:
            hits_u = retriever.retrieve(
                q["question"], top_k=max_k, min_overlap=0, min_tfidf=0.0
            )
            cohort_key = (
                "answerable" if q["answerable"] else str(q["unanswerable_type"])
            )
            if hits_u:
                cohort_scores[cohort_key].append(float(hits_u[0][1]))
                cohort_topk[cohort_key].extend(float(s) for _, s in hits_u)
        ungated_elapsed_ms = (time.perf_counter() - t_ung) * 1000.0
        ungated_diagnostics = {
            "max_k": max_k,
            "note": (
                "Diagnostic ungated calls (min_overlap=0, min_tfidf=0.0) are NOT "
                "baseline retrieval metrics. Note that HybridChunkRetriever still assigns "
                "up to 0.10 RRF positional tie-break weight even when raw BM25 and TF-IDF are zero."
            ),
            "timing_ms": ungated_elapsed_ms,
            "cohorts": {
                cname: {
                    "top1_scores": _score_summary(cohort_scores[cname]),
                    "topk_scores": _score_summary(cohort_topk[cname]),
                }
                for cname in ("answerable", "on_topic_near_miss", "off_topic")
            },
        }

    # Build retriever_config accurately for lexical vs dense
    first_k = k_values[0]
    first_query_cold_ms = latencies_by_k[first_k][0] if latencies_by_k[first_k] else None
    warm_latencies_by_k: Dict[str, Any] = {}
    for k in k_values:
        lats = latencies_by_k[k]
        # First call of k_values[0] (index 0) is cold-start; subsequent calls are warm
        warm_slice = lats[1:] if (k == first_k and len(lats) > 1) else list(lats)
        warm_latencies_by_k[f"@{k}"] = _latency_summary(warm_slice)

    if retriever_type == "dense":
        dstats = corpus_info.get("dense_stats", {})
        resolved_qi = (
            dstats.get("default_use_query_instruction", True)
            if dense_qi_override is None
            else bool(dense_qi_override)
        )
        retrieval_config: Dict[str, Any] = {
            "retriever_type": "dense",
            "retriever_class": "DenseChunkRetriever",
            "parser_function": "parse_pdf_to_chunks",
            "max_chunk_chars": max_chunk_chars,
            "overlap_chars": overlap_chars,
            "exclude_references": corpus_info["exclude_references"],
            "total_parsed_chunks": corpus_info["total_parsed_chunks"],
            "indexed_chunks": corpus_info["indexed_chunks"],
            "excluded_references_chunks": corpus_info["excluded_references_chunks"],
            "dense_query_instruction_mode": dense_query_instruction,
            "use_query_instruction_effective": resolved_qi,
            "min_score": None,
            "top_k_values": list(k_values),
            "anchor_match_mode": anchor_match_mode,
            "dense_stats": dstats,
        }
    elif retriever_type == "hybrid":
        hstats = corpus_info.get("hybrid_stats", {})
        retrieval_config = {
            "retriever_type": "hybrid",
            "retriever_class": "LexicalDenseHybridRetriever",
            "parser_function": "parse_pdf_to_chunks",
            "max_chunk_chars": max_chunk_chars,
            "overlap_chars": overlap_chars,
            "exclude_references": corpus_info["exclude_references"],
            "total_parsed_chunks": corpus_info["total_parsed_chunks"],
            "indexed_chunks": corpus_info["indexed_chunks"],
            "excluded_references_chunks": corpus_info["excluded_references_chunks"],
            "fusion_method": hstats.get("fusion_method", "weighted_rrf"),
            "weights": hstats.get(
                "weights",
                {
                    "bm25_weight": float(bm25_weight),
                    "tfidf_weight": float(tfidf_weight),
                    "dense_weight": float(dense_weight),
                },
            ),
            "signal_mass_share": hstats.get("signal_mass_share"),
            "rrf_constant": hstats.get("rrf_constant", float(rrf_constant)),
            "candidate_depth": hstats.get("candidate_depth", int(candidate_depth)),
            "hybrid_query_instruction_mode": hybrid_query_instruction,
            "use_query_instruction_effective": hybrid_use_qi,
            "min_score": None,
            "top_k_values": list(k_values),
            "anchor_match_mode": anchor_match_mode,
            "hybrid_stats": hstats,
        }
    elif retriever_type == "reranked":
        rstats = (
            retriever.get_index_stats()
            if hasattr(retriever, "get_index_stats")
            else corpus_info.get("rerank_stats", {})
        )
        hstats = (rstats or {}).get("stage1_hybrid_stats") or {}
        rmeta = (rstats or {}).get("reranker_metadata") or {}
        retrieval_config = {
            "retriever_type": "reranked",
            "retriever_class": "RerankedChunkRetriever",
            "parser_function": "parse_pdf_to_chunks",
            "max_chunk_chars": max_chunk_chars,
            "overlap_chars": overlap_chars,
            "exclude_references": corpus_info["exclude_references"],
            "total_parsed_chunks": corpus_info["total_parsed_chunks"],
            "indexed_chunks": corpus_info["indexed_chunks"],
            "excluded_references_chunks": corpus_info["excluded_references_chunks"],
            "stage1_fusion_method": hstats.get("fusion_method", "weighted_rrf"),
            "weights": hstats.get(
                "weights",
                {
                    "bm25_weight": float(bm25_weight),
                    "tfidf_weight": float(tfidf_weight),
                    "dense_weight": float(dense_weight),
                },
            ),
            "signal_mass_share": hstats.get("signal_mass_share"),
            "rrf_constant": hstats.get("rrf_constant", float(rrf_constant)),
            "candidate_depth": hstats.get("candidate_depth", int(candidate_depth)),
            "hybrid_query_instruction_mode": hybrid_query_instruction,
            "use_query_instruction_effective": hybrid_use_qi,
            "cross_encoder_uses_query_instruction": False,
            "batch_size": (rstats or {}).get("batch_size"),
            "min_passage_tokens": (rstats or {}).get("min_passage_tokens"),
            "reranker_metadata": rmeta,
            "rerank_stats": rstats,
            "evidence_selector": (
                (rstats or {}).get("evidence_selector")
                if resolved_selector_cfg is not None
                else None
            ),
            "relevance_gate": (
                (rstats or {}).get("relevance_gate")
                if resolved_gate_cfg is not None
                else None
            ),
            "min_score": None,
            "top_k_values": list(k_values),
            "anchor_match_mode": anchor_match_mode,
        }
    else:
        retrieval_config = {
            "retriever_type": "lexical",
            "retriever_class": "HybridChunkRetriever",
            "parser_function": "parse_pdf_to_chunks",
            "max_chunk_chars": max_chunk_chars,
            "overlap_chars": overlap_chars,
            "exclude_references": corpus_info["exclude_references"],
            "total_parsed_chunks": corpus_info["total_parsed_chunks"],
            "indexed_chunks": corpus_info["indexed_chunks"],
            "excluded_references_chunks": corpus_info["excluded_references_chunks"],
            "bm25": "BM25Okapi",
            "tfidf": "l2_normalized_smoothed_idf",
            "stop_words_count": len(_STOP_WORDS),
            "weights": {
                "bm25_norm": 0.45,
                "tfidf_norm": 0.45,
                "rrf_norm": 0.10,
                "tfidf_raw_bonus": 0.25,
            },
            "rrf_k": 60,
            "min_overlap": 1,
            "min_tfidf": 0.04,
            "top_k_values": list(k_values),
            "anchor_match_mode": anchor_match_mode,
        }

    timing_block: Dict[str, Any] = {
        "corpus_verify_ms": verify_ms,
        "pdf_parse_total_ms": corpus_info["pdf_parse_total_ms"],
        "pdf_parse_per_doc_ms": corpus_info["pdf_parse_per_doc_ms"],
        "index_build_ms": corpus_info["index_build_ms"],
        "evaluation_matching_ms": eval_matching_ms,
        "first_query_cold_ms": first_query_cold_ms,
        "query_latency_ms": {
            f"@{k}": _latency_summary(latencies_by_k[k]) for k in k_values
        },
        "warm_query_latency_ms": warm_latencies_by_k,
        "ungated_diagnostics_ms": ungated_elapsed_ms,
        "timing_methodology": (
            "Primary latencies time uninstrumented retriever.retrieve() calls per question "
            "and cutoff; first_query_cold_ms records the initial call (which triggers lazy "
            "ONNX load in dense mode), while warm_query_latency_ms excludes that cold call. "
            "Evaluation matching and dense component diagnostics run in separate post-passes."
        ),
    }
    if retriever_type == "dense":
        dstats = corpus_info.get("dense_stats", {})
        timing_block["window_generation_ms"] = dstats.get("window_generation_ms")
        timing_block["cache_lookup_ms"] = dstats.get("cache_lookup_ms")
        if dense_diag_summary is not None:
            timing_block["dense_component_breakdown"] = dense_diag_summary
    elif retriever_type == "hybrid":
        hstats = corpus_info.get("hybrid_stats", {})
        timing_block["lexical_index_build_ms"] = hstats.get("lexical_index_build_ms")
        timing_block["dense_index_build_ms"] = hstats.get("dense_index_build_ms")
        dstats = hstats.get("dense_stats") or {}
        if dstats:
            timing_block["window_generation_ms"] = dstats.get("window_generation_ms")
            timing_block["cache_lookup_ms"] = dstats.get("cache_lookup_ms")
        if hybrid_diag_summary is not None:
            timing_block["hybrid_component_breakdown"] = hybrid_diag_summary
    elif retriever_type == "reranked":
        rstats = (
            retriever.get_index_stats()
            if hasattr(retriever, "get_index_stats")
            else corpus_info.get("rerank_stats", {})
        )
        hstats = (rstats or {}).get("stage1_hybrid_stats") or {}
        timing_block["lexical_index_build_ms"] = hstats.get("lexical_index_build_ms")
        timing_block["dense_index_build_ms"] = hstats.get("dense_index_build_ms")
        dstats = hstats.get("dense_stats") or {}
        if dstats:
            timing_block["window_generation_ms"] = dstats.get("window_generation_ms")
            timing_block["cache_lookup_ms"] = dstats.get("cache_lookup_ms")
        if rerank_diag_summary is not None:
            timing_block["rerank_substage_breakdown"] = rerank_diag_summary.get("substage_latency_ms")
            timing_block["rerank_diagnostics_summary"] = {
                k: v for k, v in rerank_diag_summary.items() if k != "substage_latency_ms"
            }
        mem_after_diag = _read_process_memory_mb()
        timing_block["memory_mb"] = {
            "before_index_build": mem_before_index,
            "after_index_build": mem_after_index,
            "after_primary_eval": mem_after_primary,
            "after_diagnostics": mem_after_diag,
        }

    return {
        "schema_version": "1.2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": _collect_git_metadata(),
        "runtime_env": _collect_runtime_metadata(),
        "dataset": {
            "path": str(ds_path),
            "dataset_version": dataset["dataset_version"],
            "split": dataset["split"],
            "sha256": dataset_sha,
            "question_count": len(questions),
        },
        "corpus_hashes": {
            doc_id: {
                "path": info["path"],
                "sha256": info["verified_sha256"],
                "pages": info["verified_pages"],
                "verified": info["verified"],
                "chunks": corpus_info["chunks_per_doc"][doc_id],
                "indexed_chunks": corpus_info["indexed_chunks_per_doc"][doc_id],
                "excluded_references_chunks": corpus_info["excluded_chunks_per_doc"][doc_id],
            }
            for doc_id, info in verified_docs.items()
        },
        "retrieval_config": retrieval_config,
        "parser_evidence_ceiling": parser_ceiling,
        "filtered_corpus_evidence_ceiling": filtered_ceiling,
        "removed_by_filter_evidence": removed_by_filter_evidence,
        "candidate_pool_diagnostics": candidate_pool_diag,
        "timing_ms": timing_block,
        "invariants": {
            "checked_top6_vs_top10_prefix": has_6_and_10,
            "top6_equals_top10_prefix_all": (
                len(prefix_mismatches) == 0 if has_6_and_10 else None
            ),
            "mismatched_queries": prefix_mismatches,
        },
        "aggregate_metrics": aggregate_by_k,
        "ungated_diagnostics": ungated_diagnostics,
        "per_question": per_question_records,
    }


# ---------------------------------------------------------------------------
# Artifact Persistence & Console Formatting
# ---------------------------------------------------------------------------


def evaluate_shared_rerank_pool(
    *,
    configs: Sequence[Tuple[Any, ...]],
    split: str = "dev",
    dataset_path: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    top_k_values: Sequence[int] = (6, 10),
    anchor_match_mode: str = "all",
    max_chunk_chars: int = 1800,
    overlap_chars: int = 150,
    exclude_references: bool = True,
    bm25_weight: float = 1.0,
    tfidf_weight: float = 1.0,
    dense_weight: float = 3.0,
    rrf_constant: float = 60.0,
    candidate_depth: int = 30,
    hybrid_query_instruction: str = "enabled",
    dense_embedder: Any = None,
    dense_window_config: Any = None,
    dense_cache: Any = None,
    hybrid_lexical_retriever: Any = None,
    hybrid_dense_retriever: Any = None,
    rerank_model: Optional[str] = None,
    rerank_batch_size: Optional[int] = None,
    rerank_expected_model_sha256: Optional[str] = None,
    rerank_expected_tokenizer_sha256: Optional[str] = None,
    cross_encoder: Any = None,
    parser_fn=None,
) -> Dict[str, Dict[str, Any]]:
    """
    Executes ONE fresh Stage-1 H3 + Stage-2 cross-encoder scoring pass per query
    using `RerankedChunkRetriever.retrieve_scored_pool()`, then applies each named
    `(label, Optional[EvidenceSelectorConfig])` configuration over that identical
    scored parent pool without repeating MiniLM ONNX inference.

    Returns a mapping `label -> full evaluation report` compatible with
    `save_report_json()` and `format_console_report()`.
    """
    if not configs:
        raise ValueError("configs must be non-empty.")
    if hybrid_query_instruction not in ("enabled", "disabled"):
        raise ValueError(
            f"Invalid hybrid_query_instruction {hybrid_query_instruction!r}; "
            f"expected 'enabled' or 'disabled'."
        )
    hybrid_use_qi = hybrid_query_instruction == "enabled"
    k_values = tuple(sorted({int(k) for k in top_k_values}))
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError(f"top_k values must be positive integers; got {top_k_values}")

    from utils.evidence_selector import select_diverse_evidence
    from utils.hybrid_retriever import (
        _validate_positive_int,
        _validate_rrf_constant,
        _validate_weight,
    )
    from utils.relevance_gate import evaluate_relevance_gate

    bw = _validate_weight("bm25_weight", bm25_weight)
    tw = _validate_weight("tfidf_weight", tfidf_weight)
    dw = _validate_weight("dense_weight", dense_weight)
    if (bw + tw + dw) <= 0.0:
        raise ValueError("At least one hybrid weight must be > 0.0.")
    _ = _validate_rrf_constant(rrf_constant)
    cd = _validate_positive_int("candidate_depth", candidate_depth)
    if max(k_values) > cd:
        raise ValueError(
            f"max top_k ({max(k_values)}) cannot exceed candidate_depth ({cd})."
        )
    if rerank_batch_size is not None:
        if (
            isinstance(rerank_batch_size, bool)
            or not isinstance(rerank_batch_size, int)
            or rerank_batch_size < 1
        ):
            raise ValueError(
                f"rerank_batch_size must be a positive integer, got {rerank_batch_size!r}."
            )

    ds_path = dataset_path or DEFAULT_DATASET_PATHS.get(split)
    if ds_path is None:
        raise ValueError(f"Unsupported split '{split}' without --dataset path")

    _, verified_docs, verify_ms = verify_and_load_corpus_manifest(manifest_path, split)
    dataset, dataset_sha = load_and_validate_dataset(ds_path, split, verified_docs)
    questions = dataset["questions"]

    mem_before_index = _read_process_memory_mb()
    _, sidecar_by_id, retriever, corpus_info = build_corpus_index(
        verified_docs,
        max_chunk_chars=max_chunk_chars,
        overlap_chars=overlap_chars,
        parser_fn=parser_fn,
        exclude_references=exclude_references,
        retriever_type="reranked",
        dense_embedder=dense_embedder,
        dense_window_config=dense_window_config,
        dense_cache=dense_cache,
        bm25_weight=bm25_weight,
        tfidf_weight=tfidf_weight,
        dense_weight=dense_weight,
        rrf_constant=rrf_constant,
        candidate_depth=candidate_depth,
        hybrid_use_query_instruction=hybrid_use_qi,
        hybrid_lexical_retriever=hybrid_lexical_retriever,
        hybrid_dense_retriever=hybrid_dense_retriever,
        rerank_model=rerank_model,
        rerank_batch_size=rerank_batch_size,
        rerank_expected_model_sha256=rerank_expected_model_sha256,
        rerank_expected_tokenizer_sha256=rerank_expected_tokenizer_sha256,
        cross_encoder=cross_encoder,
        evidence_selector_config=None,
    )
    mem_after_index = _read_process_memory_mb()

    parser_ceiling = compute_parser_evidence_ceiling(questions, sidecar_by_id)
    filtered_sidecar = {
        id(chunk): sidecar_by_id[id(chunk)]
        for chunk in retriever.chunks
        if id(chunk) in sidecar_by_id
    }
    filtered_ceiling = compute_parser_evidence_ceiling(questions, filtered_sidecar)
    parser_missing_ids = {
        ev["evidence_id"]
        for q_entry in parser_ceiling["missing_by_question"]
        for ev in q_entry["missing_evidence"]
    }
    removed_by_filter_evidence = [
        {"question_id": q_entry["question_id"], **ev}
        for q_entry in filtered_ceiling["missing_by_question"]
        for ev in q_entry["missing_evidence"]
        if ev["evidence_id"] not in parser_missing_ids
    ]

    # Single shared Stage-1 + Stage-2 CE pass over all questions
    scored_pool_by_qid: Dict[str, List[Any]] = {}
    pool_latency_by_qid: Dict[str, float] = {}
    for q in questions:
        qid = q["question_id"]
        t0 = time.perf_counter()
        scored_pool_by_qid[qid] = retriever.retrieve_scored_pool(q["question"])
        pool_latency_by_qid[qid] = (time.perf_counter() - t0) * 1000.0
    mem_after_pool = _read_process_memory_mb()

    git_meta = _collect_git_metadata()
    runtime_meta = _collect_runtime_metadata()
    corpus_hashes_block = {
        doc_id: {
            "path": info["path"],
            "sha256": info["verified_sha256"],
            "pages": info["verified_pages"],
            "verified": info["verified"],
            "chunks": corpus_info["chunks_per_doc"][doc_id],
            "indexed_chunks": corpus_info["indexed_chunks_per_doc"][doc_id],
            "excluded_references_chunks": corpus_info["excluded_chunks_per_doc"][doc_id],
        }
        for doc_id, info in verified_docs.items()
    }

    rstats_base = retriever.get_index_stats()
    hstats_base = rstats_base.get("stage1_hybrid_stats") or {}
    rmeta_base = rstats_base.get("reranker_metadata") or {}
    has_6_and_10 = (6 in k_values) and (10 in k_values)

    reports_by_label: Dict[str, Dict[str, Any]] = {}
    for cfg_entry in configs:
        if len(cfg_entry) == 2:
            label, sel_cfg = cfg_entry
            gate_cfg = None
        elif len(cfg_entry) == 3:
            label, sel_cfg, gate_cfg = cfg_entry
        else:
            raise ValueError(
                f"Each config entry must be (label, selector_cfg) or (label, selector_cfg, gate_cfg), got length {len(cfg_entry)}."
            )
        latencies_by_k: Dict[int, List[float]] = {k: [] for k in k_values}
        gate_overhead_by_k: Dict[int, List[float]] = {k: [] for k in k_values}
        selector_overhead_by_k: Dict[int, List[float]] = {k: [] for k in k_values}
        raw_hits_by_qid: Dict[str, Dict[int, List[Tuple[ParsedChunk, float]]]] = {}
        selected_hits_by_qid: Dict[str, List[Any]] = {}
        scope_by_qid: Dict[str, Any] = {}
        gate_decision_by_qid: Dict[str, Any] = {}

        max_k = max(k_values)
        for q in questions:
            qid = q["question_id"]
            pool = scored_pool_by_qid[qid]
            pool_ms = pool_latency_by_qid[qid]
            raw_hits_by_qid[qid] = {}

            for k in k_values:
                t_gate0 = time.perf_counter()
                gate_dec = evaluate_relevance_gate(pool, gate_cfg)
                gate_ms = (time.perf_counter() - t_gate0) * 1000.0
                if k == max_k:
                    gate_decision_by_qid[qid] = gate_dec

                t_sel0 = time.perf_counter()
                if not gate_dec.passed:
                    chosen_k = []
                    if k == max_k:
                        scope_by_qid[qid] = None
                elif sel_cfg is None or not pool:
                    chosen_k = list(pool[:k])
                    if sel_cfg is not None and not pool and k == max_k:
                        scope_by_qid[qid] = None
                else:
                    chosen_k, scope_res = select_diverse_evidence(
                        q["question"],
                        pool,
                        top_k=k,
                        config=sel_cfg,
                        parent_vectors_by_id=retriever._parent_vectors_by_id,
                        scope_detector=retriever._scope_detector,
                    )
                    if k == max_k:
                        scope_by_qid[qid] = scope_res
                sel_ms = (time.perf_counter() - t_sel0) * 1000.0
                gate_overhead_by_k[k].append(gate_ms)
                selector_overhead_by_k[k].append(sel_ms)
                latencies_by_k[k].append(pool_ms + gate_ms + sel_ms)
                raw_hits_by_qid[qid][k] = [
                    (
                        h.chunk,
                        float(h.rerank_score if h.rerank_score is not None else h.score),
                    )
                    for h in chosen_k
                ]
                if k == max_k:
                    selected_hits_by_qid[qid] = chosen_k

        t_eval_start = time.perf_counter()
        per_question_records: List[Dict[str, Any]] = []
        prefix_mismatches: List[Dict[str, Any]] = []
        for idx, q in enumerate(questions):
            qid = q["question_id"]
            rec = evaluate_hits_for_question(
                q,
                raw_hits_by_qid[qid],
                sidecar_by_id,
                anchor_match_mode=anchor_match_mode,
                k_values=k_values,
            )
            for k in k_values:
                rec["by_k"][k]["query_latency_ms"] = latencies_by_k[k][idx]
                rec["by_k"][k]["gate_overhead_ms"] = gate_overhead_by_k[k][idx]
                rec["by_k"][k]["selector_overhead_ms"] = selector_overhead_by_k[k][idx]

            gd = gate_decision_by_qid[qid]
            rec["relevance_gate"] = {
                "enabled": bool(gd.enabled),
                "passed": bool(gd.passed),
                "decision": gd.decision,
                "reason": gd.reason,
                "max_raw_logit": gd.max_raw_logit,
                "min_raw_logit": gd.min_raw_logit,
                "applied_threshold": gd.applied_threshold,
                "candidate_count": int(gd.candidate_count),
                "pre_gate_max_raw_logit": gd.max_raw_logit,
                "post_gate_returned_hits": {
                    f"@{k_v}": len(raw_hits_by_qid[qid][k_v]) for k_v in k_values
                },
            }

            if has_6_and_10:
                chk = check_topk_prefix_consistency(
                    raw_hits_by_qid[qid][6], raw_hits_by_qid[qid][10], small_k=6
                )
                rec["top6_equals_top10_prefix"] = chk["consistent"]
                if not chk["consistent"]:
                    prefix_mismatches.append({"question_id": qid, "reason": chk["reason"]})

            diag_max = selected_hits_by_qid.get(qid, [])
            rec["rerank_diagnostics"] = [
                {
                    "rank": r_idx + 1,
                    "document_id": sidecar_by_id[id(dh.chunk)].document_id,
                    "pdf_page": int(dh.chunk.page_number),
                    "chunk_id": dh.chunk.chunk_id,
                    "score": float(
                        dh.rerank_score if dh.rerank_score is not None else dh.score
                    ),
                    "rerank_score": float(
                        dh.rerank_score if dh.rerank_score is not None else dh.score
                    ),
                    "rerank_rank": dh.rerank_rank if dh.rerank_rank is not None else (r_idx + 1),
                    "selection_rank": dh.selection_rank,
                    "selection_score": dh.selection_score,
                    "norm_relevance": dh.norm_relevance,
                    "redundancy_penalty": dh.redundancy_penalty,
                    "page_penalty": dh.page_penalty,
                    "doc_coverage_bonus": dh.doc_coverage_bonus,
                    "document_key": dh.document_key,
                    "doc_scope_mode": dh.doc_scope_mode,
                    "stage1_rrf_rank": dh.stage1_rrf_rank,
                    "stage1_rrf_score": float(dh.stage1_rrf_score),
                    "bm25_rank": dh.bm25_rank,
                    "tfidf_rank": dh.tfidf_rank,
                    "dense_rank": dh.dense_rank,
                    "bm25_rrf": float(dh.bm25_rrf),
                    "tfidf_rrf": float(dh.tfidf_rrf),
                    "dense_rrf": float(dh.dense_rrf),
                    "bm25_score": dh.bm25_score,
                    "tfidf_score": dh.tfidf_score,
                    "dense_score": dh.dense_score,
                    "best_dense_window_id": dh.best_dense_window_id,
                    "best_rerank_window_id": dh.best_rerank_window_id,
                    "best_rerank_window_index": dh.best_rerank_window_index,
                    "best_rerank_pair_token_count": dh.best_rerank_pair_token_count,
                    "scored_window_count": dh.scored_window_count,
                    "rerank_window_source": dh.rerank_window_source,
                }
                for r_idx, dh in enumerate(diag_max)
            ]
            if sel_cfg is not None and gate_decision_by_qid[qid].passed:
                sc_res = scope_by_qid.get(qid)
                if sc_res is None:
                    sc_res = retriever._scope_detector.detect(q["question"])
                rec["doc_scope"] = {
                    "mode": sc_res.mode,
                    "matched_doc_keys": list(sc_res.matched_doc_keys),
                    "coverage_target_keys": list(sc_res.coverage_target_keys),
                    "matched_aliases": {
                        k_doc: list(v_al) for k_doc, v_al in sc_res.matched_aliases.items()
                    },
                    "source": sc_res.source,
                }
            per_question_records.append(rec)

        eval_matching_ms = (time.perf_counter() - t_eval_start) * 1000.0
        candidate_pool_diag = _compute_hybrid_candidate_pool_diagnostics(
            questions,
            retriever.hybrid_retriever,
            sidecar_by_id,
            raw_hits_by_qid,
            anchor_match_mode=anchor_match_mode,
            eff_use_query_instruction=hybrid_use_qi,
            k_values=k_values,
        )

        aggregate_by_k: Dict[str, Any] = {}
        for k in k_values:
            ans_block = _aggregate_answerable_block(per_question_records, k)
            gate_contam = _aggregate_gate_and_contamination(per_question_records, k)
            by_cat: Dict[str, Any] = {}
            for cat in sorted({q["category"] for q in questions}):
                cat_recs = [r for r in per_question_records if r["category"] == cat]
                if cat == "unanswerable":
                    empty_n = sum(1 for r in cat_recs if r["by_k"][k]["empty_hits"])
                    by_cat[cat] = {
                        "question_count": len(cat_recs),
                        "empty_hit_count": empty_n,
                        "empty_hit_rate": empty_n / len(cat_recs) if cat_recs else 0.0,
                    }
                else:
                    by_cat[cat] = _aggregate_answerable_block(cat_recs, k)
            aggregate_by_k[f"@{k}"] = {**ans_block, **gate_contam, "by_category": by_cat}

        first_k = k_values[0]
        first_query_cold_ms = (
            latencies_by_k[first_k][0] if latencies_by_k[first_k] else None
        )
        warm_latencies_by_k: Dict[str, Any] = {}
        for k in k_values:
            lats = latencies_by_k[k]
            warm_slice = lats[1:] if (k == first_k and len(lats) > 1) else list(lats)
            warm_latencies_by_k[f"@{k}"] = _latency_summary(warm_slice)

        sel_cfg_dict = (
            {
                "enabled": True,
                "lambda_mmr": float(sel_cfg.lambda_mmr),
                "page_penalty": float(sel_cfg.page_penalty),
                "doc_coverage_bonus": float(sel_cfg.doc_coverage_bonus),
                "enable_doc_scope_detection": bool(sel_cfg.enable_doc_scope_detection),
            }
            if sel_cfg is not None
            else None
        )
        gate_cfg_dict = (
            {
                "enabled": bool(gate_cfg.enabled),
                "threshold": float(gate_cfg.threshold),
            }
            if gate_cfg is not None
            else None
        )
        rstats_cfg = dict(rstats_base)
        rstats_cfg["evidence_selector"] = sel_cfg_dict
        rstats_cfg["relevance_gate"] = gate_cfg_dict or {"enabled": False}

        dstats = hstats_base.get("dense_stats") or {}
        retrieval_config = {
            "retriever_type": "reranked",
            "retriever_class": "RerankedChunkRetriever",
            "parser_function": "parse_pdf_to_chunks",
            "max_chunk_chars": max_chunk_chars,
            "overlap_chars": overlap_chars,
            "exclude_references": corpus_info["exclude_references"],
            "total_parsed_chunks": corpus_info["total_parsed_chunks"],
            "indexed_chunks": corpus_info["indexed_chunks"],
            "excluded_references_chunks": corpus_info["excluded_references_chunks"],
            "stage1_fusion_method": hstats_base.get("fusion_method", "weighted_rrf"),
            "weights": hstats_base.get(
                "weights",
                {
                    "bm25_weight": float(bm25_weight),
                    "tfidf_weight": float(tfidf_weight),
                    "dense_weight": float(dense_weight),
                },
            ),
            "signal_mass_share": hstats_base.get("signal_mass_share"),
            "rrf_constant": hstats_base.get("rrf_constant", float(rrf_constant)),
            "candidate_depth": hstats_base.get("candidate_depth", int(candidate_depth)),
            "hybrid_query_instruction_mode": hybrid_query_instruction,
            "use_query_instruction_effective": hybrid_use_qi,
            "cross_encoder_uses_query_instruction": False,
            "batch_size": rstats_base.get("batch_size"),
            "min_passage_tokens": rstats_base.get("min_passage_tokens"),
            "reranker_metadata": rmeta_base,
            "rerank_stats": rstats_cfg,
            "evidence_selector": sel_cfg_dict,
            "relevance_gate": gate_cfg_dict,
            "min_score": None,
            "top_k_values": list(k_values),
            "anchor_match_mode": anchor_match_mode,
            "shared_scored_pool_ablation": True,
            "ablation_label": label,
        }

        timing_block = {
            "corpus_verify_ms": verify_ms,
            "pdf_parse_total_ms": corpus_info["pdf_parse_total_ms"],
            "pdf_parse_per_doc_ms": corpus_info["pdf_parse_per_doc_ms"],
            "index_build_ms": corpus_info["index_build_ms"],
            "evaluation_matching_ms": eval_matching_ms,
            "first_query_cold_ms": first_query_cold_ms,
            "query_latency_ms": {
                f"@{k}": _latency_summary(latencies_by_k[k]) for k in k_values
            },
            "warm_query_latency_ms": warm_latencies_by_k,
            "gate_overhead_ms": {
                f"@{k}": _latency_summary(gate_overhead_by_k[k]) for k in k_values
            },
            "selector_overhead_ms": {
                f"@{k}": _latency_summary(selector_overhead_by_k[k]) for k in k_values
            },
            "ungated_diagnostics_ms": None,
            "lexical_index_build_ms": hstats_base.get("lexical_index_build_ms"),
            "dense_index_build_ms": hstats_base.get("dense_index_build_ms"),
            "window_generation_ms": dstats.get("window_generation_ms"),
            "cache_lookup_ms": dstats.get("cache_lookup_ms"),
            "memory_mb": {
                "before_index_build": mem_before_index,
                "after_index_build": mem_after_index,
                "after_shared_pool_eval": mem_after_pool,
            },
            "timing_methodology": (
                "Shared Stage-1+Stage-2 pool latency timed once across all questions using "
                "retrieve_scored_pool(), summed with isolated select_diverse_evidence() "
                "selector overhead per configuration."
            ),
        }

        reports_by_label[label] = {
            "schema_version": "1.2",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git": git_meta,
            "runtime_env": runtime_meta,
            "dataset": {
                "path": str(ds_path),
                "dataset_version": dataset["dataset_version"],
                "split": dataset["split"],
                "sha256": dataset_sha,
                "question_count": len(questions),
            },
            "corpus_hashes": corpus_hashes_block,
            "retrieval_config": retrieval_config,
            "parser_evidence_ceiling": parser_ceiling,
            "filtered_corpus_evidence_ceiling": filtered_ceiling,
            "removed_by_filter_evidence": removed_by_filter_evidence,
            "candidate_pool_diagnostics": candidate_pool_diag,
            "timing_ms": timing_block,
            "invariants": {
                "checked_top6_vs_top10_prefix": has_6_and_10,
                "top6_equals_top10_prefix_all": (
                    len(prefix_mismatches) == 0 if has_6_and_10 else None
                ),
                "mismatched_queries": prefix_mismatches,
            },
            "aggregate_metrics": aggregate_by_k,
            "ungated_diagnostics": None,
            "per_question": per_question_records,
        }

    return reports_by_label


def _default_external_artifact_dir() -> Path:
    cache_dir = Path.home() / ".cache" / "papertrail-ai" / "eval_runs"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir
    except OSError:
        tmp_dir = Path(tempfile.gettempdir()) / "papertrail_eval_runs"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir


def save_report_json(
    report: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> Path:
    """
    Writes `report` cleanly to disk without silently overwriting any existing file.
    Raises `FileExistsError` if an explicit `output_path` already exists.
    """
    if output_path is not None:
        resolved = output_path.expanduser().resolve()
        if resolved.exists():
            raise FileExistsError(
                f"Refusing to silently overwrite existing artifact: {resolved}"
            )
        resolved.parent.mkdir(parents=True, exist_ok=True)
        target = resolved
    else:
        out_dir = _default_external_artifact_dir()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        sha = (report["git"].get("commit_sha") or "nogit")[:7]
        split = report["dataset"]["split"]
        rcfg = report.get("retrieval_config", {})
        rtype = rcfg.get("retriever_type", "lexical")
        if rtype == "dense":
            qi_mode = rcfg.get("dense_query_instruction_mode", "default")
            slug_map = {
                "enabled": "dense_prefixed",
                "disabled": "dense_unprefixed",
                "default": "dense_default",
            }
            mode_slug = slug_map.get(qi_mode, f"dense_{qi_mode}")
        elif rtype in ("hybrid", "reranked"):
            w = rcfg.get("weights", {})
            def _num_slug(v: Any) -> str:
                return f"{float(v):g}".replace(".", "p")
            bw_s = _num_slug(w.get("bm25_weight", 1.0))
            tw_s = _num_slug(w.get("tfidf_weight", 1.0))
            dw_s = _num_slug(w.get("dense_weight", 1.0))
            if rtype == "reranked":
                bs_val = rcfg.get("batch_size") or 8
                mode_slug = f"reranked_b{bw_s}_t{tw_s}_d{dw_s}_bs{bs_val}"
                esel = rcfg.get("evidence_selector")
                if isinstance(esel, dict) and esel.get("enabled", True):
                    lam_s = _num_slug(esel.get("lambda_mmr", 0.75))
                    pp_s = _num_slug(esel.get("page_penalty", 0.15))
                    dc_s = _num_slug(esel.get("doc_coverage_bonus", 0.25))
                    ds_suffix = "" if esel.get("enable_doc_scope_detection", True) else "_nods"
                    mode_slug += f"_mmr{lam_s}_pp{pp_s}_dc{dc_s}{ds_suffix}"
                rg = rcfg.get("relevance_gate")
                if isinstance(rg, dict) and rg.get("enabled", True):
                    thr_s = _num_slug(rg.get("threshold", -3.0)).replace("-", "m")
                    mode_slug += f"_rg{thr_s}"
            else:
                mode_slug = f"hybrid_b{bw_s}_t{tw_s}_d{dw_s}"
        else:
            mode_slug = "lexical"
        candidate = out_dir / f"{split}_{ts}_{sha}_{mode_slug}.json"
        counter = 1
        while candidate.exists():
            candidate = out_dir / f"{split}_{ts}_{sha}_{mode_slug}_{counter}.json"
            counter += 1
        target = candidate

    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return target


def _fmt(val: Optional[float], digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "n/a"


def format_console_report(report: Dict[str, Any]) -> str:
    """Renders a concise, readable terminal report from an evaluation payload."""
    lines: List[str] = []
    ds = report["dataset"]
    lines.append(
        f"PaperTrail AI Retrieval Benchmark | split={ds['split']} | "
        f"version={ds['dataset_version']} | questions={ds['question_count']}"
    )
    lines.append(f"Dataset SHA-256: {ds['sha256'][:16]}...")
    for doc_id, info in report["corpus_hashes"].items():
        lines.append(
            f"Corpus [{doc_id}]: pages={info['pages']}, chunks={info['chunks']}, "
            f"sha256={info['sha256'][:16]}..., verified={info['verified']}"
        )

    rcfg = report["retrieval_config"]
    lines.append(
        f"Retriever: {rcfg.get('retriever_class')} (type={rcfg.get('retriever_type', 'lexical')})"
        + (
            f" | query_instruction={rcfg.get('use_query_instruction_effective')} "
            f"(mode={rcfg.get('dense_query_instruction_mode')})"
            if rcfg.get("retriever_type") == "dense"
            else (
                f" | weights={rcfg.get('weights')} k_rrf={rcfg.get('rrf_constant')} "
                f"depth={rcfg.get('candidate_depth')} qi={rcfg.get('use_query_instruction_effective')}"
                + (
                    f" | reranker={rcfg.get('reranker_metadata', {}).get('model_name')} bs={rcfg.get('batch_size')}"
                    if rcfg.get("retriever_type") == "reranked"
                    else ""
                )
                if rcfg.get("retriever_type") in ("hybrid", "reranked")
                else ""
            )
        )
    )
    lines.append(
        f"\nIndex coverage (exclude_references={rcfg.get('exclude_references', True)}): "
        f"parsed={rcfg.get('total_parsed_chunks')}, "
        f"indexed={rcfg.get('indexed_chunks')}, "
        f"excluded_references={rcfg.get('excluded_references_chunks')}"
    )
    if rcfg.get("retriever_type") == "dense" and rcfg.get("dense_stats"):
        ds_info = rcfg["dense_stats"]
        cs = ds_info.get("cache_stats", {})
        lines.append(
            f"Dense index: windows={ds_info.get('total_windows')} "
            f"(prose={ds_info.get('prose_windows')}, table={ds_info.get('table_windows')}) | "
            f"matrix={ds_info.get('matrix_shape')} {ds_info.get('matrix_dtype')} | "
            f"cache_hits={cs.get('hits')}/{ds_info.get('total_windows')}, "
            f"inference_calls={cs.get('inference_calls')}"
        )
    elif rcfg.get("retriever_type") == "hybrid" and rcfg.get("hybrid_stats"):
        hs = rcfg["hybrid_stats"]
        ds_info = hs.get("dense_stats")
        if ds_info:
            cs = ds_info.get("cache_stats", {})
            mm = ds_info.get("model_metadata", {})
            lines.append(
                f"Hybrid dense component: model_initialized={mm.get('model_initialized')}, "
                f"windows={ds_info.get('total_windows')}, cache_hits={cs.get('hits')}/{ds_info.get('total_windows')}, "
                f"inference_calls={cs.get('inference_calls')}"
            )
        else:
            lines.append("Hybrid dense component: disabled (dense_weight=0.0, model_initialized=False)")
    elif rcfg.get("retriever_type") == "reranked" and rcfg.get("rerank_stats"):
        rs = rcfg["rerank_stats"]
        rm = rs.get("reranker_metadata", {})
        ds_info = (rs.get("stage1_hybrid_stats") or {}).get("dense_stats") or {}
        cs = ds_info.get("cache_stats", {})
        lines.append(
            f"Cross-encoder: model={rm.get('model_name')} (initialized={rm.get('model_initialized')}), "
            f"batch_size={rs.get('batch_size')}, bge_cache_hits={cs.get('hits')}/{ds_info.get('total_windows')}"
        )
        esel = rcfg.get("evidence_selector")
        if isinstance(esel, dict) and esel.get("enabled", True):
            lines.append(
                f"Evidence selector: lambda_mmr={esel.get('lambda_mmr')}, "
                f"page_penalty={esel.get('page_penalty')}, "
                f"doc_bonus={esel.get('doc_coverage_bonus')}, "
                f"doc_scope={esel.get('enable_doc_scope_detection')}"
            )
        rg = rcfg.get("relevance_gate")
        if isinstance(rg, dict) and rg.get("enabled", True):
            lines.append(
                f"Relevance gate: enabled=True, threshold={rg.get('threshold')}"
            )

    ceil = report["parser_evidence_ceiling"]
    lines.append("\n--- Parser Evidence Coverage Ceiling (Pre-Ranking) ---")
    lines.append(
        f"Required evidence available: {ceil['required_evidence_available']}/"
        f"{ceil['required_evidence_total']} ({_fmt(ceil['required_evidence_availability_rate'])})"
    )
    lines.append(
        f"Required fact groups available: {ceil['required_fact_groups_available']}/"
        f"{ceil['required_fact_groups_total']} ({_fmt(ceil['required_fact_group_availability_rate'])})"
    )
    lines.append(
        f"Questions 100% available: {ceil['questions_completely_available']}/"
        f"{ceil['answerable_questions']} ({_fmt(ceil['question_complete_availability_rate'])})"
    )
    fceil = report.get("filtered_corpus_evidence_ceiling")
    if fceil is not None:
        lines.append("\n--- Filtered Retrieval-Corpus Evidence Coverage ---")
        lines.append(
            f"Required evidence available: {fceil['required_evidence_available']}/"
            f"{fceil['required_evidence_total']} ({_fmt(fceil['required_evidence_availability_rate'])})"
        )
        lines.append(
            f"Required fact groups available: {fceil['required_fact_groups_available']}/"
            f"{fceil['required_fact_groups_total']} ({_fmt(fceil['required_fact_group_availability_rate'])})"
        )
        removed = report.get("removed_by_filter_evidence", [])
        lines.append(f"Removed by References filter: {len(removed)}")

    lines.append("\n--- Answerable Retrieval Metrics ---")
    for k_key, blk in report["aggregate_metrics"].items():
        lines.append(
            f"[{k_key}] PageRecall={_fmt(blk.get('page_recall_macro'))} | "
            f"StrictAnchorRecall={_fmt(blk.get('strict_evidence_anchor_recall_macro'))} | "
            f"AnyAnchorRecall={_fmt(blk.get('any_anchor_recall_macro'))} | "
            f"ReqFGCov={_fmt(blk.get('required_fact_group_coverage_macro'))} | "
            f"CompleteEv={_fmt(blk.get('complete_evidence_coverage_rate'))} | "
            f"PageMRR={_fmt(blk.get('page_mrr'))} | StrictEvMRR={_fmt(blk.get('strict_evidence_mrr'))}"
        )
        if blk.get("multi_paper_question_count"):
            lines.append(
                f"  Multi-paper ({blk['multi_paper_question_count']} Qs): "
                f"BothDocsAnyPage={_fmt(blk.get('multi_paper_both_docs_any_req_page_rate'))} | "
                f"BothDocsComplete={_fmt(blk.get('multi_paper_complete_evidence_rate'))}"
            )

        lines.append("  Retrieval-Gate Metrics by Cohort:")
        for cname, stats in blk["retrieval_gate_by_cohort"].items():
            if stats["question_count"] == 0:
                continue
            top1_med = stats["gated_top1_scores"]["median"]
            top1_str = f"{top1_med:.3f}" if top1_med is not None else "n/a"
            lines.append(
                f"    {cname} (n={stats['question_count']}): "
                f"EmptyHitRate={stats['empty_hit_rate']:.3f}, "
                f"MeanHits={stats['mean_returned_hits']:.2f}, "
                f"Top1ScoreMedian={top1_str}"
            )
        cm = blk.get("gate_confusion_matrix")
        if cm:
            lines.append(
                f"  Confusion matrix: TP={cm['tp_unanswerable_rejected']} FP={cm['fp_answerable_rejected']} "
                f"TN={cm['tn_answerable_retained']} FN={cm['fn_unanswerable_retained']} | "
                f"P={_fmt(cm.get('abstention_precision'))} R={_fmt(cm.get('abstention_recall'))} "
                f"F1={_fmt(cm.get('abstention_f1'))} | AnsRet={_fmt(cm.get('answerable_retention_rate'))}"
            )

        contam = blk["contamination"]["all_queries"]
        lines.append(
            f"  Contamination (all Qs): ParserRefsRate={contam['parser_tagged_references_rate']:.3f} "
            f"({contam['parser_tagged_references_hits']}/{contam['total_returned_chunks']}), "
            f"HeuristicBibRate={contam['heuristic_bibliography_rate']:.3f}"
        )

    inv = report["invariants"]
    lines.append("\n--- Runtime & Consistency ---")
    t = report["timing_ms"]
    lines.append(
        f"Verify={t['corpus_verify_ms']:.1f}ms | Parse={t['pdf_parse_total_ms']:.1f}ms | "
        f"Index={t['index_build_ms']:.1f}ms | EvalMatch={t['evaluation_matching_ms']:.1f}ms"
    )
    for k_key, lstats in t["query_latency_ms"].items():
        lines.append(
            f"Query latency {k_key}: median={lstats['median']:.2f}ms, "
            f"p95={lstats['p95']:.2f}ms, max={lstats['max']:.2f}ms"
        )
    if inv["checked_top6_vs_top10_prefix"]:
        lines.append(f"Top-6 == Top-10[:6] prefix consistent: {inv['top6_equals_top10_prefix_all']}")

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PaperTrail AI Retrieval Evaluator")
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="Benchmark split to evaluate (default: dev)",
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Override dataset JSON path")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Corpus manifest JSON path",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=[6, 10],
        help="Retrieval cutoffs k to evaluate (default: 6 10)",
    )
    parser.add_argument(
        "--anchor-match-mode",
        choices=("all", "any"),
        default="all",
        help="Primary anchor rule for fact-group/complete coverage (default: all)",
    )
    parser.add_argument("--max-chunk-chars", type=int, default=1800)
    parser.add_argument("--overlap-chars", type=int, default=150)
    parser.add_argument(
        "--retriever",
        choices=("lexical", "dense", "hybrid", "reranked"),
        default="lexical",
        help="Retriever implementation to evaluate (default: lexical)",
    )
    parser.add_argument(
        "--dense-query-instruction",
        choices=("default", "enabled", "disabled"),
        default="default",
        help="Dense query instruction mode (default: configured default; only for --retriever dense)",
    )
    parser.add_argument(
        "--bm25-weight",
        type=float,
        default=None,
        help="BM25 RRF weight (default: 1.0; only for --retriever hybrid/reranked)",
    )
    parser.add_argument(
        "--tfidf-weight",
        type=float,
        default=None,
        help="TF-IDF RRF weight (default: 1.0; only for --retriever hybrid/reranked)",
    )
    parser.add_argument(
        "--dense-weight",
        type=float,
        default=None,
        help="Dense RRF weight (default: 1.0 for hybrid, 3.0 for reranked)",
    )
    parser.add_argument(
        "--rrf-constant",
        type=float,
        default=None,
        help="RRF smoothing constant k > 0 (default: 60.0; only for --retriever hybrid/reranked)",
    )
    parser.add_argument(
        "--candidate-depth",
        type=int,
        default=None,
        help="Per-signal candidate depth >= max(top-k) (default: 30; only for --retriever hybrid/reranked)",
    )
    parser.add_argument(
        "--hybrid-query-instruction",
        choices=("enabled", "disabled"),
        default=None,
        help="Hybrid Stage-1 dense query instruction mode (default: enabled; only for --retriever hybrid/reranked)",
    )
    parser.add_argument(
        "--rerank-model",
        type=str,
        default=None,
        help="Cross-encoder model name (default: Xenova/ms-marco-MiniLM-L-6-v2; only for --retriever reranked)",
    )
    parser.add_argument(
        "--rerank-batch-size",
        type=int,
        default=None,
        help="Cross-encoder inference batch size (default: 8; only for --retriever reranked)",
    )
    parser.add_argument(
        "--rerank-expected-model-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest for cross-encoder ONNX file (--retriever reranked only)",
    )
    parser.add_argument(
        "--rerank-expected-tokenizer-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest for cross-encoder tokenizer.json (--retriever reranked only)",
    )
    parser.add_argument(
        "--mmr-lambda",
        type=float,
        default=None,
        help="Post-reranking MMR trade-off lambda in [0, 1] (--retriever reranked only)",
    )
    parser.add_argument(
        "--page-redundancy-penalty",
        type=float,
        default=None,
        help="Post-reranking soft page redundancy penalty >= 0 (--retriever reranked only)",
    )
    parser.add_argument(
        "--doc-coverage-bonus",
        type=float,
        default=None,
        help="Post-reranking soft document coverage bonus >= 0 (--retriever reranked only)",
    )
    parser.add_argument(
        "--disable-doc-scope",
        action="store_true",
        help="Disable query-aware document scope detection when evidence selector is active (--retriever reranked only)",
    )
    parser.add_argument(
        "--relevance-threshold",
        type=float,
        default=None,
        help="Optional query-level raw cross-encoder logit gate threshold (--retriever reranked only)",
    )
    parser.add_argument(
        "--no-exclude-references",
        dest="exclude_references",
        action="store_false",
        default=True,
        help="Retain parser-tagged References chunks in the retrieval index (diagnostic ablation)",
    )
    parser.add_argument(
        "--include-ungated-diagnostics",
        action="store_true",
        help="Also collect optional ungated score diagnostics separately from baseline metrics",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Write structured JSON artifact to external cache directory (~/.cache/papertrail-ai/eval_runs)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write structured JSON artifact to explicit file path (fails if file already exists)",
    )
    parser.add_argument(
        "--unit-tests",
        action="store_true",
        help="Run deterministic synthetic unit test suite instead of corpus evaluation",
    )
    args = parser.parse_args(argv)

    if args.unit_tests:
        import unittest

        suite = unittest.defaultTestLoader.discover(
            start_dir=str(Path(__file__).resolve().parent),
            pattern="test_retrieval_benchmark.py",
        )
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        return 0 if result.wasSuccessful() else 1

    if args.retriever != "dense" and args.dense_query_instruction != "default":
        parser.error("--dense-query-instruction can only be used with --retriever dense")

    hybrid_flags = (
        args.bm25_weight,
        args.tfidf_weight,
        args.dense_weight,
        args.rrf_constant,
        args.candidate_depth,
        args.hybrid_query_instruction,
    )
    if args.retriever not in ("hybrid", "reranked") and any(v is not None for v in hybrid_flags):
        parser.error(
            "Hybrid options (--bm25-weight, --tfidf-weight, --dense-weight, "
            "--rrf-constant, --candidate-depth, --hybrid-query-instruction) can only be used with --retriever hybrid or reranked"
        )

    rerank_flags = (
        args.rerank_model,
        args.rerank_batch_size,
        args.rerank_expected_model_sha256,
        args.rerank_expected_tokenizer_sha256,
    )
    if args.retriever != "reranked" and any(v is not None for v in rerank_flags):
        parser.error(
            "Reranker options (--rerank-model, --rerank-batch-size, "
            "--rerank-expected-model-sha256, --rerank-expected-tokenizer-sha256) "
            "can only be used with --retriever reranked"
        )

    selector_flags_set = (
        args.mmr_lambda is not None
        or args.page_redundancy_penalty is not None
        or args.doc_coverage_bonus is not None
        or bool(args.disable_doc_scope)
    )
    if args.retriever != "reranked" and selector_flags_set:
        parser.error(
            "Evidence selector options (--mmr-lambda, --page-redundancy-penalty, "
            "--doc-coverage-bonus, --disable-doc-scope) can only be used with --retriever reranked"
        )
    if args.retriever != "reranked" and args.relevance_threshold is not None:
        parser.error(
            "--relevance-threshold can only be used with --retriever reranked"
        )

    default_dw = 3.0 if args.retriever == "reranked" else 1.0
    report = run_retrieval_evaluation(
        split=args.split,
        dataset_path=args.dataset,
        manifest_path=args.manifest,
        top_k_values=args.top_k,
        anchor_match_mode=args.anchor_match_mode,
        max_chunk_chars=args.max_chunk_chars,
        overlap_chars=args.overlap_chars,
        exclude_references=args.exclude_references,
        retriever_type=args.retriever,
        dense_query_instruction=args.dense_query_instruction,
        bm25_weight=1.0 if args.bm25_weight is None else args.bm25_weight,
        tfidf_weight=1.0 if args.tfidf_weight is None else args.tfidf_weight,
        dense_weight=default_dw if args.dense_weight is None else args.dense_weight,
        rrf_constant=60.0 if args.rrf_constant is None else args.rrf_constant,
        candidate_depth=30 if args.candidate_depth is None else args.candidate_depth,
        hybrid_query_instruction=(
            "enabled" if args.hybrid_query_instruction is None else args.hybrid_query_instruction
        ),
        rerank_model=args.rerank_model,
        rerank_batch_size=args.rerank_batch_size,
        rerank_expected_model_sha256=args.rerank_expected_model_sha256,
        rerank_expected_tokenizer_sha256=args.rerank_expected_tokenizer_sha256,
        mmr_lambda=args.mmr_lambda,
        page_redundancy_penalty=args.page_redundancy_penalty,
        doc_coverage_bonus=args.doc_coverage_bonus,
        disable_doc_scope=bool(args.disable_doc_scope),
        relevance_threshold=args.relevance_threshold,
        include_ungated_diagnostics=args.include_ungated_diagnostics,
    )
    print(format_console_report(report))

    if args.save_json or args.output is not None:
        out_path = save_report_json(report, output_path=args.output)
        print(f"\nSaved JSON report to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
