"""
Provenance-preserving PDF Parser utility for PaperTrail AI.

Uses PyMuPDF (fitz) to handle single- and two-column academic layouts, preserve
table content, detect section boundaries, and emit structured chunks tagged with
paper_title, section, and page_number.
"""

import hashlib
import os
import re
from typing import List, Optional, Tuple

import pymupdf
from pydantic import BaseModel, Field


class ParsedChunk(BaseModel):
    """A single provenance-tagged text or table chunk extracted from a PDF."""

    chunk_id: str
    paper_title: str
    section: str
    page_number: int
    text: str
    is_table: bool = False
    doc_sha256: str = ""


class ParsedDocument(BaseModel):
    """Full structured parse result for one PDF document."""

    paper_title: str
    doc_sha256: str = ""
    authors: List[str] = Field(default_factory=list)
    page_count: int = 0
    chunks: List[ParsedChunk] = Field(default_factory=list)
    full_text: str = ""
    warnings: List[str] = Field(default_factory=list)


# Ordered from most specific to general; normalizes raw headings into canonical labels
_SECTION_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?abstract\b', re.IGNORECASE), "Abstract"),
    (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?(?:introduction|background|motivation|overview)\b', re.IGNORECASE), "Introduction"),
    (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?(?:related\s+work|prior\s+work|literature\s+review)\b', re.IGNORECASE), "Related Work"),
    (re.compile(
        r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
        r'(?:methodology|methods?|approach|framework|model\s+architecture|architecture|'
        r'system\s+design|system\s+overview|proposed\s+(?:method|approach|model)|'
        r'pre.?training(?:\s+(?:procedure|details))?|training\s+(?:details|procedure|setup)|'
        r'fine.?tuning(?:\s+details)?|experimental\s+(?:setup|design)|'
        r'implementation(?:\s+details)?|data\s+(?:collection|preprocessing)|'
        r'datasets?|model\s+(?:details|description)|technical\s+(?:approach|details)|materials?\s+and\s+methods?)\b',
        re.IGNORECASE,
    ), "Methodology"),
    (re.compile(
        r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
        r'(?:key\s+findings|findings|experiments?(?:\s+and\s+results?)?|experimental\s+results?|'
        r'results?(?:\s+and\s+discussion)?|evaluation|evaluations?|performance(?:\s+analysis)?|'
        r'benchmarks?(?:\s+results?)?|quantitative\s+results?|qualitative\s+results?|'
        r'ablation(?:\s+stud(?:y|ies))?|observations?|main\s+results?|comparisons?)\b',
        re.IGNORECASE,
    ), "Results & Findings"),
    (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?(?:discussion|analysis|analyses|error\s+analysis)\b', re.IGNORECASE), "Discussion"),
    (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?(?:limitations?(?:\s+and\s+future\s+work)?|broader\s+impact|ethics\s+statement)\b', re.IGNORECASE), "Limitations"),
    (re.compile(
        r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
        r'(?:conclusions?(?:\s+and\s+future\s+work)?|summary|future\s+(?:work|direction)s?|'
        r'contributions?|takeaways?|concluding\s+remarks)\b',
        re.IGNORECASE,
    ), "Conclusion"),
    (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?(?:acknowledg(?:e)?ments?|funding|declarations?)\b', re.IGNORECASE), "Acknowledgments"),
    (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?(?:references|bibliography|works?\s+cited)\b', re.IGNORECASE), "References"),
    (re.compile(r'^\s*(?:appendix|appendices|supplementary(?:\s+material)?)\b', re.IGNORECASE), "Appendix"),
    (re.compile(r'^.+[-–—:]\s*appendi(?:x|ces)\s*$', re.IGNORECASE), "Appendix"),
]

_APPENDIX_SUB_MARKER_RE = re.compile(r'^\s*([A-Z])(?:\.(\d+))*\s+(\S.*)$')
_SPLIT_SECTION_MARKER_RE = re.compile(r'^\s*(?:[\d]+(?:\.\d+)*|[IVX]+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?\s*$')
_CITATION_ENTRY_RE = re.compile(
    r'(?:^\s*\[\d{1,3}\]\s+|\b(?:19|20)\d{2}[a-z]?\.\s|\b(?:arXiv\s+preprint|In\s+(?:Proceedings|Advances))\b|\bet\s+al\.)',
    re.IGNORECASE,
)
_TRAILING_WEAK_WORD_RE = re.compile(r'\b(?:of|for|in|to|the|a|an|with|and|from|that|how|on|at|by)$', re.IGNORECASE)

_HEADER_FOOTER_NOISE = re.compile(
    r'^(?:\d{1,4}|page\s+\d+(?:\s+of\s+\d+)?|preprint\.?\s*under\s+review\.?|'
    r'arxiv:\s*\d{4}\.\d{4,5}(?:v\d+)?(?:\s*\[[^\]]+\])?.*)$',
    re.IGNORECASE,
)

_GENERIC_PDF_TITLES = re.compile(
    r'^(?:untitled|microsoft\s+word|document\d*|arxiv:|latex|paper|manuscript)',
    re.IGNORECASE,
)


_LIGATURES = (
    ("\ufb00", "ff"),
    ("\ufb01", "fi"),
    ("\ufb02", "fl"),
    ("\ufb03", "ffi"),
    ("\ufb04", "ffl"),
)


def _compute_file_sha256(pdf_path: str) -> str:
    """Computes the lowercase 64-character hex SHA-256 digest of a PDF file."""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _clean_text(text: str) -> str:
    """
    Normalizes Unicode ligatures, soft hyphens, conservative line-wrap
    dehyphenation, and excess whitespace while preserving compound hyphens,
    acronyms, scientific notation, and numerical values.

    Dehyphenation rules:
    1. Rejoin lowercase word continuations (`([A-Za-z])-\\n([a-z])` -> `\\1\\2`).
    2. Rejoin short TitleCase prefixes broken before CamelCase tails
       (`\\b([A-Z][a-z]{1,2})-\\n([A-Z][a-z]{2,})` -> `\\1\\2`, e.g., `Py-\\nTorch` -> `PyTorch`),
       while preserving multi-capital / longer compounds (`RoBERTa-\\nLarge`, `BigBird-\\nPegasus`).
    3. Rejoin remaining alphanumeric line-wrap hyphens WITH the hyphen kept
       (`([A-Za-z0-9])-\\n([A-Za-z0-9])` -> `\\1-\\2`, e.g., `UTF-\\n8` -> `UTF-8`),
       leaving space-preceded binary minus operators untouched.
    """
    text = text.replace("\u00ad", "")
    for src, dst in _LIGATURES:
        text = text.replace(src, dst)
    # 1. Lowercase continuation wraps (optional trailing/leading spaces on line wrap)
    text = re.sub(r'([A-Za-z])-\s*\n\s*([a-z])', r'\1\2', text)
    # 2. Short TitleCase prefix broken before CamelCase continuation (e.g. Py-\nTorch)
    text = re.sub(r'\b([A-Z][a-z]{1,2})-\s*\n\s*([A-Z][a-z]{2,})', r'\1\2', text)
    # 3. Remaining alphanumeric compound/acronym/numeric wraps: keep the hyphen, drop newline
    text = re.sub(r'([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])', r'\1-\2', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _detect_heading_section(
    line: str,
    is_prominent: bool = False,
    in_paragraph_continuation: bool = False,
) -> Optional[str]:
    """
    Maps a candidate heading line to a canonical section name if structural
    and typographic evidence supports treating it as a section heading.
    """
    raw = line.strip()
    if not raw or len(raw) > 95 or len(raw.split()) > 12:
        return None

    # Never treat bibliography entries (e.g. "[4] ... appendix ... 2020.") as headings
    if _CITATION_ENTRY_RE.search(raw) or re.search(r'\[\d+\]', raw):
        return None

    # Reject internal sentence splits or unmatched closing parens (wrapped prose)
    body_for_punct = re.sub(r'^\s*(?:[\dIVX]+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?\s+', '', raw)
    if re.search(r'[.!?]\s+[A-Za-z0-9]', body_for_punct):
        return None
    if re.match(r'^[^\(]*\)', raw):
        return None

    # Allow bold/prominent short run-in headings ending in ".", reject commas/semicolons
    stripped = raw.rstrip(":")
    if stripped.endswith((",", ";", "-")):
        return None
    if stripped.endswith("."):
        has_num = bool(re.match(r'^(?:[\d]+(?:\.\d+)*\.?|[A-Z]\.\d+\.?)\s+\S', stripped))
        if has_num or (is_prominent and len(stripped.split()) <= 6):
            stripped = stripped[:-1].strip()
        else:
            return None

    # Mid-paragraph wrapped continuations are not headings unless numbered and prominent
    is_numbered = bool(re.match(r'^\s*(?:[\d]+(?:\.\d+)*|[A-Z](?:\.\d+)+)\.?\s+\S', stripped))
    if in_paragraph_continuation and not (is_numbered and is_prominent):
        return None

    # Unprominent unnumbered lines starting lowercase or ending mid-clause are wrapped prose
    words = stripped.split()
    if not is_prominent and not is_numbered:
        if stripped and stripped[0].islower():
            return None
        if len(words) > 5 or _TRAILING_WEAK_WORD_RE.search(stripped):
            return None

    for pattern, canonical in _SECTION_PATTERNS:
        if pattern.match(stripped):
            if len(words) > 6 and not is_prominent and not is_numbered:
                return None
            return canonical
    return None


def _is_appendix_letter_heading(line: str, is_prominent: bool, seen_end_matter: bool) -> bool:
    """
    Detects structurally supported lettered Appendix headings such as
    `A Universal Approximators`, `A.1 Notation`, `C Limitations`, or
    `D Implementation details` once end matter (Conclusion/References) is reached.
    """
    if not (seen_end_matter and is_prominent):
        return False
    raw = line.strip()
    if not raw or len(raw) > 95 or len(raw.split()) > 12:
        return False
    if _CITATION_ENTRY_RE.search(raw) or re.search(r'\[\d+\]', raw):
        return False
    if raw.endswith((",", ";", "-")):
        return False
    # Exclude single-letter initials like "A. Smith" inside author lists
    if re.match(r'^[A-Z]\.\s+[A-Z][a-z]+,\s', raw):
        return False
    m = _APPENDIX_SUB_MARKER_RE.match(raw)
    if not m:
        return False
    letter, _sub, rest = m.groups()
    # Guard against diagram labels (e.g. "A G", "x y") and full sentences starting with article "A "
    if not re.search(r'[A-Za-z]{3,}', rest):
        return False
    if letter == "A" and m.group(2) is None and len(rest.split()) > 6:
        return False
    return bool(rest and rest[0].isupper())


def _extract_title_from_first_page(doc: pymupdf.Document, pdf_path: str) -> str:
    """
    Recovers the paper title using font-size prominence on page 1, falling back
    to PDF metadata or filename when unavailable.
    """
    meta_title = (doc.metadata or {}).get("title", "").strip()

    if len(doc) > 0:
        page = doc[0]
        page_dict = page.get_text("dict")
        page_height = page.rect.height or 792.0
        candidates: List[Tuple[float, float, str]] = []

        for block in page_dict.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            bbox = block.get("bbox", (0, 0, 0, 0))
            # Title usually resides in the top 45% of page 1
            if bbox[1] > page_height * 0.45:
                continue

            block_lines = []
            max_font = 0.0
            for line in block.get("lines", []):
                line_text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
                if not line_text or _HEADER_FOOTER_NOISE.match(line_text):
                    continue
                if re.match(r'^(?:published\s+as|preprint|accepted\s+at|proceedings\s+of)\b', line_text, re.IGNORECASE):
                    continue
                line_max_font = max(
                    (span.get("size", 0.0) for span in line.get("spans", []) if span.get("text", "").strip()),
                    default=0.0,
                )
                max_font = max(max_font, line_max_font)
                block_lines.append(line_text)

            joined = _clean_text(" ".join(block_lines))
            if (
                joined
                and len(joined) >= 8
                and not _detect_heading_section(joined, is_prominent=True)
                and "@" not in joined
            ):
                candidates.append((max_font, bbox[1], joined))

        if candidates:
            # Highest font size, tie-broken by higher position on the page
            candidates.sort(key=lambda item: (-round(item[0], 1), item[1]))
            best_font = candidates[0][0]
            # Merge consecutive title blocks sharing the largest font tier (e.g., wrapped 2-line title)
            top_blocks = [
                c[2] for c in sorted(candidates, key=lambda item: item[1])
                if c[0] >= best_font - 0.6
            ]
            # Stop before author-like lines if included in same font tier
            title_parts = []
            for part in top_blocks:
                if len(part) > 220:
                    continue
                title_parts.append(part)
                if len(" ".join(title_parts)) > 200:
                    break
            if title_parts:
                candidate_title = " ".join(title_parts).strip()
                if len(candidate_title) >= 8:
                    return candidate_title

    if meta_title and not _GENERIC_PDF_TITLES.match(meta_title) and len(meta_title) >= 6:
        return meta_title

    return os.path.basename(pdf_path)


def _extract_ordered_page_blocks_detailed(page: pymupdf.Page) -> List[dict]:
    """
    Extracts text blocks from a single page in true two-column reading order
    with line-level typographic metadata (per-line boldness and font prominence)
    and bounding boxes so small table fonts and inline bold words do not leak.
    """
    rect = page.rect
    page_w = rect.width or 612.0
    page_h = rect.height or 792.0
    mid_x = page_w / 2.0

    raw_dict = page.get_text("dict")

    # Estimate body font size robustly via character-weighted mode on prose-length
    # lines (>= 25 non-space chars), preventing 7-9pt table cells from skewing it.
    prose_font_weights: dict = {}
    all_font_weights: dict = {}
    parsed_blocks: List[dict] = []

    for block in raw_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        x0, y0, x1, y1 = block.get("bbox", (0.0, 0.0, 0.0, 0.0))

        is_margin = (y1 < page_h * 0.06) or (y0 > page_h * 0.94)
        line_records: List[dict] = []
        lines_out: List[str] = []

        for line in block.get("lines", []):
            spans = line.get("spans", [])
            raw_line = "".join(s.get("text", "") for s in spans)
            cleaned_line = _clean_text(raw_line)
            if not cleaned_line:
                continue

            total_chars = 0
            bold_chars = 0
            line_font_weights: dict = {}
            for s in spans:
                stxt = s.get("text", "").strip()
                if not stxt:
                    continue
                nchars = len(re.sub(r'\s+', '', stxt))
                if nchars == 0:
                    continue
                sz = round(float(s.get("size", 0.0)), 1)
                flags = int(s.get("flags", 0))
                font_name = str(s.get("font", "")).lower()
                is_bold_span = bool((flags & 16) or "bold" in font_name or "medi" in font_name)

                total_chars += nchars
                if is_bold_span:
                    bold_chars += nchars
                line_font_weights[sz] = line_font_weights.get(sz, 0) + nchars
                if not is_margin:
                    all_font_weights[sz] = all_font_weights.get(sz, 0) + nchars

            if not is_margin and total_chars >= 25:
                for sz, w in line_font_weights.items():
                    prose_font_weights[sz] = prose_font_weights.get(sz, 0) + w

            dom_font = (
                max(line_font_weights.items(), key=lambda item: (item[1], item[0]))[0]
                if line_font_weights
                else 10.0
            )
            line_is_bold = (total_chars > 0) and (bold_chars / total_chars >= 0.65)
            lines_out.append(cleaned_line)
            line_records.append({
                "text": cleaned_line,
                "is_bold": line_is_bold,
                "dom_font": dom_font,
            })

        if not lines_out:
            continue

        joined = _clean_text("\n".join(lines_out))
        if not joined:
            continue

        if is_margin and (len(joined) < 80 or _HEADER_FOOTER_NOISE.match(joined)):
            continue
        if _HEADER_FOOTER_NOISE.match(joined):
            continue

        parsed_blocks.append({
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "text": joined,
            "lines": line_records,
        })

    if not parsed_blocks:
        return []

    weight_source = prose_font_weights if prose_font_weights else all_font_weights
    body_font = (
        max(weight_source.items(), key=lambda item: (item[1], item[0]))[0]
        if weight_source
        else 10.0
    )

    for blk in parsed_blocks:
        any_prominent = False
        for lr in blk["lines"]:
            lr["is_prominent"] = bool(lr["is_bold"] or (lr["dom_font"] >= body_font + 0.6))
            if lr["is_prominent"]:
                any_prominent = True
        blk["is_prominent"] = any_prominent

    # Classify each block as spanning, left column, or right column
    spanning = []
    columnar = []
    for blk in parsed_blocks:
        width = blk["x1"] - blk["x0"]
        crosses_mid = (blk["x0"] < mid_x - 24.0) and (blk["x1"] > mid_x + 24.0)
        if crosses_mid or width > page_w * 0.56:
            blk["col"] = "span"
            spanning.append(blk)
        else:
            blk["col"] = "left" if ((blk["x0"] + blk["x1"]) / 2.0) < mid_x else "right"
            columnar.append(blk)

    left_count = sum(1 for b in columnar if b["col"] == "left")
    right_count = sum(1 for b in columnar if b["col"] == "right")
    has_two_columns = left_count >= 1 and right_count >= 1

    if not has_two_columns:
        ordered = sorted(parsed_blocks, key=lambda b: (round(b["y0"], 1), b["x0"]))
        for b in ordered:
            b["has_two_columns"] = False
        return ordered

    spanning_sorted = sorted(spanning, key=lambda b: (b["y0"], b["x0"]))
    ordered_blocks: List[dict] = []

    bands: List[Tuple[float, float, Optional[dict]]] = []
    prev_y = -1e9
    for sp in spanning_sorted:
        bands.append((prev_y, sp["y0"], sp))
        prev_y = sp["y1"]
    bands.append((prev_y, 1e9, None))

    assigned = set()
    for band_top, band_bottom, sp_block in bands:
        in_band = [
            (idx, b) for idx, b in enumerate(columnar)
            if idx not in assigned and band_top - 4.0 <= b["y0"] < band_bottom + 4.0
        ]
        for idx, _ in in_band:
            assigned.add(idx)

        left_col = sorted([b for _, b in in_band if b["col"] == "left"], key=lambda b: (b["y0"], b["x0"]))
        right_col = sorted([b for _, b in in_band if b["col"] == "right"], key=lambda b: (b["y0"], b["x0"]))
        ordered_blocks.extend(left_col)
        ordered_blocks.extend(right_col)
        if sp_block is not None:
            ordered_blocks.append(sp_block)
            # Keep narrow side-by-side float blocks overlapping [sp.y0, sp.y1) in place
            # rather than deferring them past Conclusion/References at page bottom.
            overlap_side = [
                (idx, b) for idx, b in enumerate(columnar)
                if idx not in assigned and sp_block["y0"] - 4.0 <= b["y0"] < sp_block["y1"] + 4.0
            ]
            for idx, _ in overlap_side:
                assigned.add(idx)
            ordered_blocks.extend(
                sorted([b for _, b in overlap_side], key=lambda b: (b["y0"], b["x0"]))
            )

    for idx, b in enumerate(columnar):
        if idx not in assigned:
            ordered_blocks.append(b)

    for b in ordered_blocks:
        b["has_two_columns"] = True
    return ordered_blocks


def _extract_ordered_page_blocks(page: pymupdf.Page) -> List[Tuple[str, bool]]:
    """
    Extracts text blocks from a single page in true two-column reading order.

    Returns:
        List of (block_text, is_prominent_heading_font) tuples.
    """
    detailed = _extract_ordered_page_blocks_detailed(page)
    return [(b["text"], bool(b["is_prominent"])) for b in detailed]


def _extract_markdown_tables_with_bboxes(
    page: pymupdf.Page,
) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    """Extracts ruled/booktabs tables on a page as `(markdown, bbox)` pairs."""
    tables_out: List[Tuple[str, Tuple[float, float, float, float]]] = []
    try:
        finder = page.find_tables(strategy="lines")
    except TypeError:
        try:
            finder = page.find_tables()
        except Exception:
            return tables_out
    except Exception:
        return tables_out

    for table in getattr(finder, "tables", []) or []:
        try:
            rows = table.extract()
        except Exception:
            continue
        if not rows or len(rows) < 2:
            continue

        cleaned_rows = [
            [re.sub(r'\s+', ' ', str(cell or "")).strip() for cell in row]
            for row in rows
        ]
        # Skip degenerate 1-column "tables" or long two-column prose blocks mistaken for tables
        col_count = max((len(r) for r in cleaned_rows), default=0)
        if col_count < 2:
            continue
        non_empty_cells = [cell for row in cleaned_rows for cell in row if cell]
        if not non_empty_cells:
            continue
        avg_cell_len = sum(len(c) for c in non_empty_cells) / len(non_empty_cells)
        if avg_cell_len > 140:
            continue

        header = cleaned_rows[0]
        sep = ["---"] * len(header)
        md_lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for row in cleaned_rows[1:]:
            padded = row + [""] * (len(header) - len(row))
            md_lines.append("| " + " | ".join(padded[:len(header)]) + " |")
        bbox = tuple(float(v) for v in getattr(table, "bbox", (0.0, 0.0, 0.0, 0.0)))
        tables_out.append(("\n".join(md_lines), bbox))

    return tables_out


def _extract_markdown_tables(page: pymupdf.Page) -> List[str]:
    """Extracts ruled/booktabs tables on a page as Markdown tables using PyMuPDF."""
    return [md for md, _ in _extract_markdown_tables_with_bboxes(page)]


def _select_word_safe_overlap(prev_chunk: str, overlap_chars: int) -> str:
    """
    Selects a trailing overlap snippet up to `overlap_chars` from `prev_chunk`
    snapped to a sentence or complete word boundary (never mid-word).
    """
    if overlap_chars <= 0 or not prev_chunk or len(prev_chunk) < 2:
        return ""
    window = min(overlap_chars, len(prev_chunk) - 1)
    start_idx = len(prev_chunk) - window

    # Prefer starting overlap on a complete sentence boundary inside the tail window
    sent_match = re.search(r'(?<=[.!?])\s+(?=\S)', prev_chunk[start_idx:])
    if sent_match and (start_idx + sent_match.end()) < len(prev_chunk):
        return prev_chunk[start_idx + sent_match.end():].strip()

    # If start_idx already falls right after whitespace, it begins a whole word
    if prev_chunk[start_idx - 1].isspace():
        return prev_chunk[start_idx:].strip()

    # Otherwise advance to the first whitespace boundary so no word is cut
    ws_match = re.search(r'\s+', prev_chunk[start_idx:])
    if ws_match and (start_idx + ws_match.end()) < len(prev_chunk):
        return prev_chunk[start_idx + ws_match.end():].strip()

    return ""


def _split_long_unit_word_safe(
    unit: str,
    max_chunk_chars: int,
    overlap_chars: int,
) -> List[str]:
    """
    Splits an overlong paragraph/sentence on complete word boundaries up to
    `max_chunk_chars`. Unavoidably slices strictly advancing substrings only if
    a single unbroken non-whitespace token exceeds `max_chunk_chars`.
    """
    words = unit.split()
    if not words:
        return []

    pieces: List[str] = []
    buf = ""
    ov_budget = min(overlap_chars, max(0, max_chunk_chars // 2))

    for word in words:
        if len(word) > max_chunk_chars:
            if buf:
                pieces.append(buf)
                buf = ""
            step = max(1, max_chunk_chars - ov_budget)
            pos = 0
            while pos < len(word):
                piece = word[pos:pos + max_chunk_chars]
                pieces.append(piece)
                if pos + max_chunk_chars >= len(word):
                    break
                pos += step
            continue

        if not buf:
            buf = word
        elif len(buf) + 1 + len(word) <= max_chunk_chars:
            buf = f"{buf} {word}"
        else:
            pieces.append(buf)
            ov = _select_word_safe_overlap(buf, overlap_chars)
            if ov and len(ov) + 1 + len(word) <= max_chunk_chars:
                buf = f"{ov} {word}"
            else:
                buf = word

    if buf:
        pieces.append(buf)
    return pieces


def _split_into_chunks(
    text: str,
    max_chunk_chars: int = 1800,
    overlap_chars: int = 150,
) -> List[str]:
    """
    Splits section text along paragraph, sentence, and whitespace boundaries
    while preserving complete words at overlap boundaries and guaranteeing
    non-empty chunks up to `max_chunk_chars` (except single unbroken tokens
    which are safely sliced with forward progress).
    """
    if max_chunk_chars <= 0:
        raise ValueError(f"max_chunk_chars must be positive; got {max_chunk_chars}")

    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chunk_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    chunks: List[str] = []
    current = ""

    def _emit(chunk_str: str) -> None:
        cleaned = chunk_str.strip()
        if cleaned:
            chunks.append(cleaned)

    for para in paragraphs:
        if len(para) > max_chunk_chars:
            if current:
                _emit(current)
                current = ""

            sentences = [
                s.strip()
                for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\(\[\"\'“])', para)
                if s.strip()
            ]
            buf = ""
            for sent in sentences:
                if len(sent) > max_chunk_chars:
                    if buf:
                        _emit(buf)
                        buf = ""
                    sub_pieces = _split_long_unit_word_safe(sent, max_chunk_chars, overlap_chars)
                    for sp in sub_pieces[:-1]:
                        _emit(sp)
                    if sub_pieces:
                        buf = sub_pieces[-1]
                elif not buf:
                    buf = sent
                elif len(buf) + 1 + len(sent) <= max_chunk_chars:
                    buf = f"{buf} {sent}"
                else:
                    _emit(buf)
                    ov = _select_word_safe_overlap(buf, overlap_chars)
                    if ov and len(ov) + 1 + len(sent) <= max_chunk_chars:
                        buf = f"{ov} {sent}"
                    else:
                        buf = sent
            if buf:
                current = buf
        elif not current:
            current = para
        elif len(current) + 2 + len(para) <= max_chunk_chars:
            current = f"{current}\n\n{para}"
        else:
            _emit(current)
            tail = _select_word_safe_overlap(current, overlap_chars)
            if tail and len(tail) + 2 + len(para) <= max_chunk_chars:
                current = f"{tail}\n\n{para}"
            else:
                current = para

    if current.strip():
        _emit(current)

    return chunks


def parse_pdf_to_chunks(
    pdf_path: str,
    max_chunk_chars: int = 1800,
    overlap_chars: int = 150,
) -> ParsedDocument:
    """
    Parses a PDF using PyMuPDF (fitz) with two-column reading-order reconstruction,
    table extraction, and section-aware chunking.

    References / Appendix state transition rules:
    - Entering a genuine `References` heading sets `in_references = True` and
      `in_appendix = False`. While `in_references` is active, unprominent or
      citation-like lines (including paper titles containing "appendix" or
      "dataset") cannot alter `current_section`.
    - Exiting `References` into `Appendix` occurs only on a structural Appendix
      signal: a standard `Appendix`/`Appendices` heading, a prominent title
      ending with `- Appendix`, or a prominent lettered Appendix heading (`A ...`,
      `A.1 ...`, `B ...`) after end matter (`Conclusion` or `References`).
    - Once `in_appendix = True`, subsections such as `Limitations` or
      `Implementation Details` preserve canonical `section="Appendix"` while
      retaining their original heading text (`## <title>`). `in_appendix` is
      exited only if a later prominent `References` heading appears.

    Each emitted `ParsedChunk` is tagged with `paper_title`, `section`, and `page_number`.
    """
    if not os.path.exists(pdf_path):
        return ParsedDocument(
            paper_title=os.path.basename(pdf_path),
            warnings=[f"PDF file not found: {pdf_path}"],
        )

    try:
        doc_sha256 = _compute_file_sha256(pdf_path)
        doc_prefix = doc_sha256[:12]
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        return ParsedDocument(
            paper_title=os.path.basename(pdf_path),
            warnings=[f"Failed to open PDF '{pdf_path}': {exc}"],
        )

    try:
        paper_title = _extract_title_from_first_page(doc, pdf_path)
        raw_author = (doc.metadata or {}).get("author", "").strip()
        authors = [a.strip() for a in re.split(r'[;,]|\band\b', raw_author) if a.strip()] if raw_author else []

        current_section = "Front Matter"
        in_references = False
        in_appendix = False
        seen_end_matter = False

        chunks: List[ParsedChunk] = []
        full_text_parts: List[str] = []
        warnings: List[str] = []
        chunk_counter = 0

        col_order_rank = {"left": 0, "right": 1, "span": 2}

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_number = page_idx + 1
            page_start_section = current_section
            blocks_detailed = _extract_ordered_page_blocks_detailed(page)
            tables_with_bbox = _extract_markdown_tables_with_bboxes(page)

            if not blocks_detailed and not tables_with_bbox:
                warnings.append(f"Page {page_number} contained no extractable text (possibly scanned image).")
                continue

            # Buffer text per section encountered on this page to preserve exact page provenance
            page_section_buffers: List[Tuple[str, List[str]]] = []
            # Record reading-order section checkpoints for accurate table section attribution
            block_checkpoints: List[Tuple[int, float, str]] = []
            has_two_columns = bool(blocks_detailed and blocks_detailed[0].get("has_two_columns", False))

            def _append_to_page_section(sec: str, txt: str) -> None:
                if page_section_buffers and page_section_buffers[-1][0] == sec:
                    page_section_buffers[-1][1].append(txt)
                else:
                    page_section_buffers.append((sec, [txt]))

            for blk in blocks_detailed:
                lines_meta = blk["lines"]
                body_acc: List[str] = []
                blk_col = blk.get("col", "span")
                blk_col_rank = col_order_rank.get(blk_col, 2) if has_two_columns else 0
                blk_start_section = current_section

                i = 0
                while i < len(lines_meta):
                    lm = lines_meta[i]
                    line_txt = lm["text"]
                    line_prom = bool(lm["is_prominent"])

                    # Merge split section markers (e.g. "A\nUniversal Approximators", "8\nConclusion")
                    cand_txt = line_txt
                    cand_prom = line_prom
                    consumed = 1
                    if (
                        i + 1 < len(lines_meta)
                        and _SPLIT_SECTION_MARKER_RE.match(line_txt)
                        and (line_prom or lines_meta[i + 1]["is_prominent"])
                    ):
                        next_lm = lines_meta[i + 1]
                        cand_txt = f"{line_txt.strip()} {next_lm['text'].strip()}"
                        cand_prom = bool(line_prom or next_lm["is_prominent"])
                        consumed = 2

                    prev_line = body_acc[-1] if body_acc else ""
                    in_para_cont = bool(prev_line) and not prev_line.rstrip().endswith((".", "?", "!", ":"))

                    detected = _detect_heading_section(
                        cand_txt,
                        is_prominent=cand_prom,
                        in_paragraph_continuation=in_para_cont,
                    )
                    is_letter_app = (
                        not in_para_cont
                        and _is_appendix_letter_heading(cand_txt, cand_prom, seen_end_matter)
                    )

                    accepted_heading = False
                    if detected == "References":
                        if not in_references or cand_prom:
                            if body_acc:
                                _append_to_page_section(current_section, "\n".join(body_acc))
                                body_acc = []
                            current_section = "References"
                            in_references = True
                            in_appendix = False
                            seen_end_matter = True
                            _append_to_page_section(current_section, f"## {cand_txt.strip()}")
                            accepted_heading = True
                    elif detected == "Appendix" or is_letter_app:
                        if body_acc:
                            _append_to_page_section(current_section, "\n".join(body_acc))
                            body_acc = []
                        current_section = "Appendix"
                        in_appendix = True
                        in_references = False
                        seen_end_matter = True
                        _append_to_page_section(current_section, f"## {cand_txt.strip()}")
                        accepted_heading = True
                    elif detected is not None:
                        if in_references:
                            # Remain strictly in References unless prominent Acknowledgments
                            if detected == "Acknowledgments" and cand_prom and not in_para_cont:
                                if body_acc:
                                    _append_to_page_section(current_section, "\n".join(body_acc))
                                    body_acc = []
                                current_section = detected
                                in_references = False
                                _append_to_page_section(current_section, f"## {cand_txt.strip()}")
                                accepted_heading = True
                        elif in_appendix:
                            # Preserve canonical section="Appendix" while retaining subsection title
                            if body_acc:
                                _append_to_page_section(current_section, "\n".join(body_acc))
                                body_acc = []
                            current_section = "Appendix"
                            _append_to_page_section(current_section, f"## {cand_txt.strip()}")
                            accepted_heading = True
                        else:
                            if body_acc:
                                _append_to_page_section(current_section, "\n".join(body_acc))
                                body_acc = []
                            current_section = detected
                            if detected in ("Conclusion", "Acknowledgments"):
                                seen_end_matter = True
                            _append_to_page_section(current_section, f"## {cand_txt.strip()}")
                            accepted_heading = True

                    if accepted_heading:
                        i += consumed
                    else:
                        body_acc.append(line_txt)
                        i += 1

                if body_acc:
                    _append_to_page_section(current_section, "\n".join(body_acc))

                # Checkpoint the section active at the start vs end of this block
                block_checkpoints.append((blk_col_rank, float(blk["y0"]), blk_start_section, current_section))

            for sec, parts in page_section_buffers:
                sec_text = _clean_text("\n\n".join(parts))
                if not sec_text:
                    continue
                full_text_parts.append(f"[Page {page_number} | {sec}]\n{sec_text}")

                for piece in _split_into_chunks(sec_text, max_chunk_chars=max_chunk_chars, overlap_chars=overlap_chars):
                    chunk_counter += 1
                    chunks.append(
                        ParsedChunk(
                            chunk_id=f"{doc_prefix}_p{page_number}_c{chunk_counter}",
                            paper_title=paper_title,
                            section=sec,
                            page_number=page_number,
                            text=piece,
                            is_table=False,
                            doc_sha256=doc_sha256,
                        )
                    )

            page_w = page.rect.width or 612.0
            mid_x = page_w / 2.0
            for t_idx, (table_md, (tx0, ty0, tx1, _ty1)) in enumerate(tables_with_bbox, start=1):
                chunk_counter += 1
                if has_two_columns:
                    crosses_mid = (tx0 < mid_x - 24.0) and (tx1 > mid_x + 24.0)
                    if crosses_mid or (tx1 - tx0) > page_w * 0.56:
                        t_col_rank = 2
                    else:
                        t_col_rank = 0 if ((tx0 + tx1) / 2.0) < mid_x else 1
                else:
                    t_col_rank = 0

                table_section = page_start_section
                for b_col_rank, b_y0, _b_start, b_end in block_checkpoints:
                    if b_y0 <= ty0 + 6.0 and (not has_two_columns or b_col_rank <= t_col_rank):
                        table_section = b_end
                chunks.append(
                    ParsedChunk(
                        chunk_id=f"{doc_prefix}_p{page_number}_t{t_idx}_{chunk_counter}",
                        paper_title=paper_title,
                        section=table_section,
                        page_number=page_number,
                        text=f"[Extracted Table | Page {page_number}]\n{table_md}",
                        is_table=True,
                        doc_sha256=doc_sha256,
                    )
                )
                full_text_parts.append(f"[Page {page_number} | {table_section} | Table]\n{table_md}")

        if not chunks:
            warnings.append("No text chunks could be extracted from the PDF.")

        return ParsedDocument(
            paper_title=paper_title,
            doc_sha256=doc_sha256,
            authors=authors,
            page_count=len(doc),
            chunks=chunks,
            full_text="\n\n".join(full_text_parts),
            warnings=warnings,
        )
    finally:
        doc.close()


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Backward-compatible helper returning column-ordered extracted text for a PDF.
    """
    parsed = parse_pdf_to_chunks(pdf_path)
    return parsed.full_text
