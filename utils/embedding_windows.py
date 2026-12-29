"""
Evidence-preserving, token-aware windowing for PaperTrail AI dense retrieval.

Splits oversized `ParsedChunk` passages (> 450 content tokens by default) into
ordered `EmbeddingWindow` records fitting strictly within the embedder's 512-token
budget (targeting <= 420 content tokens + special tokens) while preserving exact
parent chunk provenance, mathematical prose, and Markdown table column-to-cell
associations. Uses only the public `BaseTextEmbedder.count_tokens()` interface.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from utils.embeddings import BaseTextEmbedder
from utils.pdf_parser import ParsedChunk


WINDOWING_SCHEMA_VERSION = "1.0"
DEFAULT_DIRECT_MAX_CONTENT_TOKENS = 450
DEFAULT_TARGET_WINDOW_CONTENT_TOKENS = 420
DEFAULT_OVERLAP_CONTENT_TOKENS = 50


class WindowingError(ValueError):
    """Base error for invalid windowing configuration or unpartitionable content."""


class TableWindowingError(WindowingError):
    """Raised when a table cannot be safely partitioned without dropping cell context."""


@dataclass(frozen=True)
class WindowConfig:
    """Configuration controlling evidence-preserving passage windowing."""

    direct_max_content_tokens: int = DEFAULT_DIRECT_MAX_CONTENT_TOKENS
    target_window_content_tokens: int = DEFAULT_TARGET_WINDOW_CONTENT_TOKENS
    overlap_content_tokens: int = DEFAULT_OVERLAP_CONTENT_TOKENS
    schema_version: str = WINDOWING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, val in (
            ("direct_max_content_tokens", self.direct_max_content_tokens),
            ("target_window_content_tokens", self.target_window_content_tokens),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise WindowingError(f"{name} must be a positive integer, got {val!r}.")
        if (
            isinstance(self.overlap_content_tokens, bool)
            or not isinstance(self.overlap_content_tokens, int)
            or self.overlap_content_tokens < 0
        ):
            raise WindowingError(
                f"overlap_content_tokens must be a non-negative integer, got {self.overlap_content_tokens!r}."
            )
        if self.overlap_content_tokens >= self.target_window_content_tokens:
            raise WindowingError(
                f"overlap_content_tokens ({self.overlap_content_tokens}) must be smaller than "
                f"target_window_content_tokens ({self.target_window_content_tokens})."
            )

    def to_cache_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "direct_max_content_tokens": self.direct_max_content_tokens,
            "target_window_content_tokens": self.target_window_content_tokens,
            "overlap_content_tokens": self.overlap_content_tokens,
        }


@dataclass(frozen=True)
class EmbeddingWindow:
    """
    A single embeddable passage window mapped back to its parent `ParsedChunk`.

    Multiple windows from one chunk never alter or duplicate parent citation
    provenance; they exist solely so dense encoding respects token limits and
    supports parent-level MaxSim pooling.
    """

    window_id: str
    parent_chunk_id: str
    doc_sha256: str
    paper_title: str
    page_number: int
    section: str
    is_table: bool
    window_index: int
    text: str
    token_count: int
    parent_chunk: ParsedChunk


_HEADING_PREFIX_RE = re.compile(r"^\s*(##\s+[^\n]+)\n+(.*)$", re.DOTALL)
_TABLE_SEP_RE = re.compile(r"^\|\s*[-:]+\s*(?:\|\s*[-:]+\s*)*\|?$")
_SCORE_CELL_RE = re.compile(r"\d+\.\d+|\b\d{3,}\b")


def _make_window_id(chunk: ParsedChunk, window_index: int) -> str:
    base = chunk.chunk_id
    if chunk.doc_sha256 and not base.startswith(chunk.doc_sha256[:12]):
        base = f"{chunk.doc_sha256[:12]}_{base}"
    return f"{base}__w{window_index}"


def _count_passage_tokens(embedder: BaseTextEmbedder, text: str) -> int:
    return int(embedder.count_tokens(text, is_query=False))


def _special_token_overhead(embedder: BaseTextEmbedder) -> int:
    return max(0, _count_passage_tokens(embedder, ""))


def _validate_budgets(
    embedder: BaseTextEmbedder,
    cfg: WindowConfig,
) -> Tuple[int, int, int]:
    """Return `(direct_max_total, target_max_total, hard_max_total)` token limits."""
    model_max = int(embedder.config.max_tokens)
    overhead = _special_token_overhead(embedder)
    direct_total = cfg.direct_max_content_tokens + overhead
    target_total = cfg.target_window_content_tokens + overhead
    if direct_total > model_max:
        raise WindowingError(
            f"direct_max_content_tokens ({cfg.direct_max_content_tokens}) + special-token "
            f"overhead ({overhead}) = {direct_total} exceeds model max_tokens ({model_max})."
        )
    if target_total > model_max:
        raise WindowingError(
            f"target_window_content_tokens ({cfg.target_window_content_tokens}) + special-token "
            f"overhead ({overhead}) = {target_total} exceeds model max_tokens ({model_max})."
        )
    return direct_total, target_total, model_max


def _binary_search_fit(
    pieces: Sequence[str],
    joiner: str,
    prefix: str,
    max_total_tokens: int,
    embedder: BaseTextEmbedder,
) -> int:
    """Return largest count `k` in `[0, len(pieces)]` whose text fits within `max_total_tokens`."""
    lo, hi = 1, len(pieces)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = f"{prefix}{joiner.join(pieces[:mid])}"
        if _count_passage_tokens(embedder, candidate) <= max_total_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _split_unit_to_fit(
    unit: str,
    prefix: str,
    max_total_tokens: int,
    embedder: BaseTextEmbedder,
) -> List[str]:
    """
    Split an oversized prose unit (e.g., long sentence or unbroken token) into
    sub-pieces where `prefix + piece` fits strictly within `max_total_tokens`.
    Preserves all non-whitespace characters cleanly with guaranteed progress.
    """
    if _count_passage_tokens(embedder, f"{prefix}{unit}") <= max_total_tokens:
        return [unit]

    words = re.findall(r"\S+\s*", unit)
    if not words:
        return []

    out: List[str] = []
    pos = 0
    while pos < len(words):
        k = _binary_search_fit(words[pos:], "", prefix, max_total_tokens, embedder)
        if k > 0:
            chunk = "".join(words[pos : pos + k]).strip()
            if chunk:
                out.append(chunk)
            pos += k
            continue

        # Single unbroken token exceeds remaining token budget: binary-search characters.
        giant_tok = words[pos].strip()
        char_pos = 0
        while char_pos < len(giant_tok):
            char_k = _binary_search_fit(
                list(giant_tok[char_pos:]), "", prefix, max_total_tokens, embedder
            )
            if char_k <= 0:
                raise WindowingError(
                    f"Cannot fit even 1 character inside token budget {max_total_tokens} "
                    f"with prefix length {_count_passage_tokens(embedder, prefix)}."
                )
            out.append(giant_tok[char_pos : char_pos + char_k])
            char_pos += char_k
        pos += 1

    return out


def _extract_prose_units(
    body: str,
    prefix: str,
    target_max_total: int,
    embedder: BaseTextEmbedder,
) -> List[str]:
    """
    Break prose into paragraph/sentence units, splitting oversized sentences at
    word or token boundaries via `count_tokens()` without altering math/prose text.
    """
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    units: List[str] = []
    for para in paragraphs:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"])", para)
            if s.strip()
        ]
        if not sentences:
            sentences = [para]
        for sent in sentences:
            if _count_passage_tokens(embedder, f"{prefix}{sent}") <= target_max_total:
                units.append(sent)
                continue
            # Try line boundaries first for equation blocks before word splitting.
            lines = [ln.strip() for ln in sent.splitlines() if ln.strip()]
            if len(lines) > 1:
                for ln in lines:
                    units.extend(
                        _split_unit_to_fit(ln, prefix, target_max_total, embedder)
                    )
            else:
                units.extend(_split_unit_to_fit(sent, prefix, target_max_total, embedder))
    return units


def _extract_tail_overlap(
    prev_body: str,
    overlap_content_tokens: int,
    overhead: int,
    embedder: BaseTextEmbedder,
) -> str:
    """Select a word-safe trailing overlap snippet of up to `overlap_content_tokens`."""
    if overlap_content_tokens <= 0 or not prev_body.strip():
        return ""
    words = prev_body.split()
    if not words:
        return ""
    max_overlap_total = overlap_content_tokens + overhead
    # Binary-search suffix length from the right edge of prev_body.
    lo, hi = 1, len(words)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[-mid:])
        if _count_passage_tokens(embedder, cand) <= max_overlap_total:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best == 0:
        return ""
    return " ".join(words[-best:])


def _window_prose_chunk(
    chunk: ParsedChunk,
    embedder: BaseTextEmbedder,
    cfg: WindowConfig,
    target_max_total: int,
    overhead: int,
) -> List[str]:
    """Partition an oversized prose chunk into token-bounded overlapping windows."""
    m = _HEADING_PREFIX_RE.match(chunk.text)
    if m:
        heading_line = m.group(1).strip()
        heading_prefix = f"{heading_line}\n"
        body = m.group(2).strip()
        # Only repeat heading if it takes at most half the window budget (and leaves room for body).
        min_body_room = min(64, max(4, (target_max_total - overhead) // 2))
        if (
            _count_passage_tokens(embedder, heading_prefix) - overhead
            > max(0, (target_max_total - overhead) - min_body_room)
        ):
            heading_prefix = ""
            body = chunk.text.strip()
    else:
        heading_prefix = ""
        body = chunk.text.strip()

    units = _extract_prose_units(body, heading_prefix, target_max_total, embedder)
    if not units:
        return [chunk.text]

    windows: List[str] = []
    idx = 0
    prev_tail = ""
    while idx < len(units):
        # Guarantee at least the next unvisited primary unit is included.
        cand_prefix = f"{heading_prefix}{prev_tail} " if prev_tail else heading_prefix
        if (
            prev_tail
            and _count_passage_tokens(embedder, f"{cand_prefix}{units[idx]}")
            > target_max_total
        ):
            cand_prefix = heading_prefix

        k = _binary_search_fit(units[idx:], " ", cand_prefix, target_max_total, embedder)
        if k <= 0:
            # Should never happen because every unit was sized against heading_prefix.
            k = 1
        window_body = " ".join(units[idx : idx + k]).strip()
        full_body = f"{prev_tail} {window_body}".strip() if (prev_tail and cand_prefix != heading_prefix) else window_body
        full_text = f"{heading_prefix}{full_body}".strip()
        windows.append(full_text)

        idx += k
        if idx < len(units):
            prev_tail = _extract_tail_overlap(
                window_body, cfg.overlap_content_tokens, overhead, embedder
            )

    return windows


def _is_secondary_table_header(row_line: str) -> bool:
    """
    Detect sub-header rows immediately following `| --- |` in multi-level academic
    tables (e.g., `| Model | | R-1 | R-2 | R-L |` or `| | Ans Sup | Joint | ... |`).
    """
    stripped = row_line.strip()
    if not stripped.startswith("|"):
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    non_empty = [c for c in cells if c]
    if len(non_empty) < 2:
        return False
    if any(_SCORE_CELL_RE.search(c) for c in non_empty):
        return False
    return True


def _parse_markdown_table_blocks(text: str) -> Optional[Tuple[List[str], List[str], List[str]]]:
    """
    Split a table chunk into `(context_and_headers, data_rows, trailing_lines)`.
    Returns None if no valid Markdown table (`| ... |` + `| --- |`) is present.
    """
    lines = text.splitlines()
    sep_idx: Optional[int] = None
    for i, line in enumerate(lines):
        if i >= 1 and _TABLE_SEP_RE.match(line.strip()) and lines[i - 1].strip().startswith("|"):
            sep_idx = i
            break
    if sep_idx is None:
        return None

    # Include any contiguous pre-separator pipe header rows plus preamble/caption lines,
    # ensuring at least one data row remains after any secondary sub-header.
    header_end = sep_idx + 1
    while (
        header_end + 1 < len(lines)
        and lines[header_end + 1].strip().startswith("|")
        and _is_secondary_table_header(lines[header_end])
    ):
        header_end += 1

    header_lines = [ln.rstrip() for ln in lines[:header_end] if ln.strip()]
    data_rows: List[str] = []
    trailing_lines: List[str] = []
    in_rows = True
    for ln in lines[header_end:]:
        s = ln.strip()
        if not s:
            continue
        if in_rows and s.startswith("|"):
            if not _TABLE_SEP_RE.match(s):
                data_rows.append(ln.rstrip())
        else:
            in_rows = False
            trailing_lines.append(ln.rstrip())
    return header_lines, data_rows, trailing_lines


def _split_wide_table_row_by_columns(
    header_lines: List[str],
    row_line: str,
    target_max_total: int,
    hard_max_total: int,
    embedder: BaseTextEmbedder,
) -> List[str]:
    """
    Fallback for a single oversized Markdown row whose columns align with the
    table's leaf column headers: partition columns into groups keeping row label
    (column 0) + paired headers + cell values intact.
    """
    pipe_headers = [ln for ln in header_lines if ln.strip().startswith("|") and not _TABLE_SEP_RE.match(ln.strip())]
    preamble = [ln for ln in header_lines if not ln.strip().startswith("|")]
    if not pipe_headers:
        raise TableWindowingError(
            "Single oversized table row cannot be safely partitioned without Markdown column headers."
        )

    leaf_header_cells = [c.strip() for c in pipe_headers[-1].strip().strip("|").split("|")]
    row_cells = [c.strip() for c in row_line.strip().strip("|").split("|")]
    if len(leaf_header_cells) != len(row_cells) or len(row_cells) < 2:
        raise TableWindowingError(
            f"Single oversized table row ({_count_passage_tokens(embedder, row_line)} tokens) "
            f"has {len(row_cells)} cells vs {len(leaf_header_cells)} header columns and "
            f"cannot be partitioned without breaking column-to-cell associations."
        )

    row_label_hdr = leaf_header_cells[0] or "Row"
    row_label_val = row_cells[0]
    col_pairs = list(zip(leaf_header_cells[1:], row_cells[1:]))
    pre_text = "\n".join(preamble)

    sub_windows: List[str] = []
    pos = 0
    while pos < len(col_pairs):
        # Pack as many (column_header, cell_value) pairs with the row label as fit target_max_total.
        chosen = 0
        for take in range(1, len(col_pairs) - pos + 1):
            sub_hdrs = [row_label_hdr] + [h or f"col_{pos + j + 1}" for j, (h, _) in enumerate(col_pairs[pos : pos + take])]
            sub_vals = [row_label_val] + [v for _, v in col_pairs[pos : pos + take]]
            sep_row = "| " + " | ".join(["---"] * len(sub_hdrs)) + " |"
            cand_lines = ([pre_text] if pre_text else []) + [
                "| " + " | ".join(sub_hdrs) + " |",
                sep_row,
                "| " + " | ".join(sub_vals) + " |",
            ]
            cand_text = "\n".join(cand_lines)
            limit = target_max_total if take > 1 else hard_max_total
            if _count_passage_tokens(embedder, cand_text) <= limit:
                chosen = take
            else:
                break

        if chosen == 0:
            raise TableWindowingError(
                f"Oversized cell in table row '{row_label_val[:40]}' exceeds hard token "
                f"limit ({hard_max_total} tokens) even when paired alone with its column header."
            )

        sub_hdrs = [row_label_hdr] + [h or f"col_{pos + j + 1}" for j, (h, _) in enumerate(col_pairs[pos : pos + chosen])]
        sub_vals = [row_label_val] + [v for _, v in col_pairs[pos : pos + chosen]]
        sep_row = "| " + " | ".join(["---"] * len(sub_hdrs)) + " |"
        cand_lines = ([pre_text] if pre_text else []) + [
            "| " + " | ".join(sub_hdrs) + " |",
            sep_row,
            "| " + " | ".join(sub_vals) + " |",
        ]
        sub_windows.append("\n".join(cand_lines))
        pos += chosen

    return sub_windows


def _window_table_chunk(
    chunk: ParsedChunk,
    embedder: BaseTextEmbedder,
    cfg: WindowConfig,
    target_max_total: int,
    hard_max_total: int,
) -> List[str]:
    """
    Partition an oversized Markdown table chunk into row-group windows that
    preserve captions, section headings, column headers, and row-cell integrity.
    """
    parsed = _parse_markdown_table_blocks(chunk.text)
    if parsed is None:
        if "|" in chunk.text:
            raise TableWindowingError(
                f"Table chunk '{chunk.chunk_id}' (page {chunk.page_number}) contains pipe-delimited "
                f"rows without a valid Markdown header separator and cannot be safely windowed."
            )
        return _window_prose_chunk(
            chunk, embedder, cfg, target_max_total, _special_token_overhead(embedder)
        )

    header_lines, data_rows, trailing_lines = parsed
    header_block = "\n".join(header_lines)
    header_tokens = _count_passage_tokens(embedder, header_block)

    if not data_rows:
        if header_tokens <= hard_max_total:
            return [chunk.text]
        raise TableWindowingError(
            f"Table chunk '{chunk.chunk_id}' (page {chunk.page_number}) header/caption alone "
            f"is {header_tokens} tokens (limit {hard_max_total}) and cannot be safely split."
        )

    if header_tokens >= hard_max_total:
        raise TableWindowingError(
            f"Table chunk '{chunk.chunk_id}' (page {chunk.page_number}) repeated header/caption "
            f"is {header_tokens} tokens and leaves no budget inside {hard_max_total} tokens."
        )

    windows: List[str] = []
    idx = 0
    while idx < len(data_rows):
        best_k = 0
        for take in range(1, len(data_rows) - idx + 1):
            candidate = header_block + "\n" + "\n".join(data_rows[idx : idx + take])
            if _count_passage_tokens(embedder, candidate) <= target_max_total:
                best_k = take
            else:
                break

        if best_k > 0:
            windows.append(header_block + "\n" + "\n".join(data_rows[idx : idx + best_k]))
            idx += best_k
            continue

        # Single row exceeded target_max_total: keep intact if <= hard_max_total (512).
        single_row_text = header_block + "\n" + data_rows[idx]
        if _count_passage_tokens(embedder, single_row_text) <= hard_max_total:
            windows.append(single_row_text)
            idx += 1
            continue

        # Otherwise split only across aligned columns with repeated headers & row label.
        windows.extend(
            _split_wide_table_row_by_columns(
                header_lines,
                data_rows[idx],
                target_max_total=target_max_total,
                hard_max_total=hard_max_total,
                embedder=embedder,
            )
        )
        idx += 1

    # Preserve trailing non-table notes uniformly across all row-partitioning paths.
    if trailing_lines:
        tail_text = "\n".join(trailing_lines)
        if windows:
            combined = windows[-1] + "\n" + tail_text
            if _count_passage_tokens(embedder, combined) <= target_max_total:
                windows[-1] = combined
                return windows

        tail_chunk = ParsedChunk(
            chunk_id=chunk.chunk_id,
            paper_title=chunk.paper_title,
            section=chunk.section,
            page_number=chunk.page_number,
            text=tail_text,
            is_table=False,
            doc_sha256=chunk.doc_sha256,
        )
        windows.extend(
            _window_prose_chunk(
                tail_chunk,
                embedder,
                cfg,
                target_max_total,
                _special_token_overhead(embedder),
            )
        )

    return windows


def build_embedding_windows(
    chunks: Sequence[ParsedChunk],
    embedder: BaseTextEmbedder,
    config: Optional[WindowConfig] = None,
) -> List[EmbeddingWindow]:
    """
    Convert an ordered sequence of `ParsedChunk` objects into token-safe
    `EmbeddingWindow` records using only `embedder.count_tokens()` and
    `embedder.config`.

    Original `ParsedChunk` objects and their text are never mutated.
    """
    cfg = config or WindowConfig()
    direct_max_total, target_max_total, hard_max_total = _validate_budgets(embedder, cfg)
    overhead = _special_token_overhead(embedder)

    all_windows: List[EmbeddingWindow] = []
    for chunk in chunks:
        if not isinstance(chunk, ParsedChunk):
            raise WindowingError(f"Expected ParsedChunk, got {type(chunk).__name__}.")
        if not chunk.text or not chunk.text.strip():
            raise WindowingError(
                f"Chunk '{chunk.chunk_id}' (page {chunk.page_number}) has empty text."
            )

        tok_len = _count_passage_tokens(embedder, chunk.text)
        if tok_len <= direct_max_total:
            win_texts = [chunk.text]
        elif chunk.is_table:
            win_texts = _window_table_chunk(
                chunk, embedder, cfg, target_max_total, hard_max_total
            )
        else:
            win_texts = _window_prose_chunk(
                chunk, embedder, cfg, target_max_total, overhead
            )

        for w_idx, w_text in enumerate(win_texts):
            if not w_text or not w_text.strip():
                raise WindowingError(
                    f"Empty window generated for chunk '{chunk.chunk_id}' at index {w_idx}."
                )
            w_tokens = _count_passage_tokens(embedder, w_text)
            if w_tokens > hard_max_total:
                raise WindowingError(
                    f"Generated window {w_idx} for chunk '{chunk.chunk_id}' has {w_tokens} "
                    f"tokens, exceeding hard limit {hard_max_total}."
                )
            all_windows.append(
                EmbeddingWindow(
                    window_id=_make_window_id(chunk, w_idx),
                    parent_chunk_id=chunk.chunk_id,
                    doc_sha256=chunk.doc_sha256,
                    paper_title=chunk.paper_title,
                    page_number=int(chunk.page_number),
                    section=chunk.section,
                    is_table=bool(chunk.is_table),
                    window_index=w_idx,
                    text=w_text,
                    token_count=w_tokens,
                    parent_chunk=chunk,
                )
            )

    return all_windows
