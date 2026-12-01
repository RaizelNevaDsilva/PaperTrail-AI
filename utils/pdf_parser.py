"""
Provenance-preserving PDF Parser utility for PaperTrail AI.

Uses PyMuPDF (fitz) to handle single- and two-column academic layouts, preserve
table content, detect section boundaries, and emit structured chunks tagged with
paper_title, section, and page_number.
"""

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


class ParsedDocument(BaseModel):
    """Full structured parse result for one PDF document."""

    paper_title: str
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
]

_HEADER_FOOTER_NOISE = re.compile(
    r'^(?:\d{1,4}|page\s+\d+(?:\s+of\s+\d+)?|preprint\.?\s*under\s+review\.?|'
    r'arxiv:\s*\d{4}\.\d{4,5}(?:v\d+)?(?:\s*\[[^\]]+\])?.*)$',
    re.IGNORECASE,
)

_GENERIC_PDF_TITLES = re.compile(
    r'^(?:untitled|microsoft\s+word|document\d*|arxiv:|latex|paper|manuscript)',
    re.IGNORECASE,
)


def _clean_text(text: str) -> str:
    """Normalizes ligatures, hyphenated line wraps, and excess whitespace."""
    text = text.replace("\u00ad", "")
    # Rejoin words split by end-of-line hyphenation
    text = re.sub(r'([A-Za-z])-\n([a-z])', r'\1\2', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _detect_heading_section(line: str, is_prominent: bool = False) -> Optional[str]:
    """
    Maps a candidate heading line to a canonical section name if it looks like
    an academic section heading.
    """
    stripped = line.strip().rstrip(":")
    if not stripped or len(stripped) > 95 or len(stripped.split()) > 12:
        return None
    # Headings typically do not end with sentence punctuation (except colon stripped above)
    if stripped.endswith((".", ",", ";")) and not re.match(r'^\d+\.', stripped):
        return None

    for pattern, canonical in _SECTION_PATTERNS:
        if pattern.match(stripped):
            # Guard against prose sentences starting with "Results show that..."
            if len(stripped.split()) > 6 and not is_prominent and not re.match(r'^\s*(?:[\dIVX]+[\.\d]*\s+)', stripped):
                return None
            return canonical
    return None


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


def _extract_ordered_page_blocks(page: pymupdf.Page) -> List[Tuple[str, bool]]:
    """
    Extracts text blocks from a single page in true two-column reading order.

    Splits blocks into vertical bands separated by full-width spanning blocks
    (titles, wide abstracts, wide captions/tables); inside each band, reads
    left-column blocks top-to-bottom followed by right-column blocks top-to-bottom.

    Returns:
        List of (block_text, is_prominent_heading_font) tuples.
    """
    rect = page.rect
    page_w = rect.width or 612.0
    page_h = rect.height or 792.0
    mid_x = page_w / 2.0

    raw_dict = page.get_text("dict")

    # Compute median body font size on this page for heading prominence detection
    font_sizes = []
    parsed_blocks = []

    for block in raw_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        x0, y0, x1, y1 = block.get("bbox", (0.0, 0.0, 0.0, 0.0))

        lines_out = []
        block_max_font = 0.0
        block_is_bold = False
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(s.get("text", "") for s in spans).strip()
            if not text:
                continue
            for s in spans:
                if s.get("text", "").strip():
                    sz = float(s.get("size", 0.0))
                    font_sizes.append(sz)
                    block_max_font = max(block_max_font, sz)
                    flags = int(s.get("flags", 0))
                    font_name = str(s.get("font", "")).lower()
                    if (flags & 16) or "bold" in font_name or "medi" in font_name:
                        block_is_bold = True
            lines_out.append(text)

        if not lines_out:
            continue

        joined = _clean_text("\n".join(lines_out))
        if not joined:
            continue

        # Strip running margin headers and footers (top 5% / bottom 5%)
        is_margin = (y1 < page_h * 0.06) or (y0 > page_h * 0.94)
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
            "max_font": block_max_font,
            "is_bold": block_is_bold,
        })

    if not parsed_blocks:
        return []

    font_sizes.sort()
    median_font = font_sizes[len(font_sizes) // 2] if font_sizes else 10.0

    for blk in parsed_blocks:
        blk["is_prominent"] = blk["is_bold"] or (blk["max_font"] >= median_font + 0.8)

    # Classify each block as spanning, left column, or right column
    spanning = []
    columnar = []
    for blk in parsed_blocks:
        width = blk["x1"] - blk["x0"]
        crosses_mid = (blk["x0"] < mid_x - 24.0) and (blk["x1"] > mid_x + 24.0)
        if crosses_mid or width > page_w * 0.56:
            spanning.append(blk)
        else:
            columnar.append(blk)

    # Check if the page actually has two distinct columns
    left_count = sum(1 for b in columnar if ((b["x0"] + b["x1"]) / 2.0) < mid_x)
    right_count = sum(1 for b in columnar if ((b["x0"] + b["x1"]) / 2.0) >= mid_x)
    has_two_columns = left_count >= 1 and right_count >= 1

    if not has_two_columns:
        ordered = sorted(parsed_blocks, key=lambda b: (round(b["y0"], 1), b["x0"]))
        return [(b["text"], b["is_prominent"]) for b in ordered]

    # Band columnar blocks between spanning blocks ordered top-to-bottom
    spanning_sorted = sorted(spanning, key=lambda b: (b["y0"], b["x0"]))
    ordered_blocks = []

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

        left_col = sorted(
            [b for _, b in in_band if ((b["x0"] + b["x1"]) / 2.0) < mid_x],
            key=lambda b: (b["y0"], b["x0"]),
        )
        right_col = sorted(
            [b for _, b in in_band if ((b["x0"] + b["x1"]) / 2.0) >= mid_x],
            key=lambda b: (b["y0"], b["x0"]),
        )
        ordered_blocks.extend(left_col)
        ordered_blocks.extend(right_col)
        if sp_block is not None:
            ordered_blocks.append(sp_block)

    # Catch any straggler blocks
    for idx, b in enumerate(columnar):
        if idx not in assigned:
            ordered_blocks.append(b)

    return [(b["text"], b["is_prominent"]) for b in ordered_blocks]


def _extract_markdown_tables(page: pymupdf.Page) -> List[str]:
    """Extracts ruled/booktabs tables on a page as Markdown tables using PyMuPDF."""
    tables_md: List[str] = []
    try:
        finder = page.find_tables(strategy="lines")
    except TypeError:
        try:
            finder = page.find_tables()
        except Exception:
            return tables_md
    except Exception:
        return tables_md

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
        tables_md.append("\n".join(md_lines))

    return tables_md


def _split_into_chunks(
    text: str,
    max_chunk_chars: int = 1800,
    overlap_chars: int = 150,
) -> List[str]:
    """Splits section text on paragraph/sentence boundaries with light overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chunk_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chunk_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', para)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) + 1 <= max_chunk_chars:
                    buf = f"{buf} {sent}".strip()
                else:
                    if buf:
                        chunks.append(buf.strip())
                    if len(sent) > max_chunk_chars:
                        for start in range(0, len(sent), max_chunk_chars - overlap_chars):
                            chunks.append(sent[start:start + max_chunk_chars].strip())
                        buf = ""
                    else:
                        buf = sent
            if buf:
                current = buf
        elif len(current) + len(para) + 2 <= max_chunk_chars:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current.strip())
            tail = current[-overlap_chars:].strip() if overlap_chars and current else ""
            current = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= max_chunk_chars else para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def parse_pdf_to_chunks(
    pdf_path: str,
    max_chunk_chars: int = 1800,
    overlap_chars: int = 150,
) -> ParsedDocument:
    """
    Parses a PDF using PyMuPDF (fitz) with two-column reading-order reconstruction,
    table extraction, and section-aware chunking.

    Each emitted `ParsedChunk` is tagged with `paper_title`, `section`, and `page_number`.
    """
    if not os.path.exists(pdf_path):
        return ParsedDocument(
            paper_title=os.path.basename(pdf_path),
            warnings=[f"PDF file not found: {pdf_path}"],
        )

    try:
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
        chunks: List[ParsedChunk] = []
        full_text_parts: List[str] = []
        warnings: List[str] = []
        chunk_counter = 0

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_number = page_idx + 1
            blocks = _extract_ordered_page_blocks(page)
            tables_md = _extract_markdown_tables(page)

            if not blocks and not tables_md:
                warnings.append(f"Page {page_number} contained no extractable text (possibly scanned image).")
                continue

            # Buffer text per section encountered on this page to preserve exact page provenance
            page_section_buffers: List[Tuple[str, List[str]]] = []

            def _append_to_page_section(sec: str, txt: str) -> None:
                if page_section_buffers and page_section_buffers[-1][0] == sec:
                    page_section_buffers[-1][1].append(txt)
                else:
                    page_section_buffers.append((sec, [txt]))

            for block_text, is_prominent in blocks:
                # Inspect line-by-line within a block so inline headings switch section cleanly
                lines = block_text.split("\n")
                body_acc: List[str] = []

                for line in lines:
                    detected = _detect_heading_section(line, is_prominent=is_prominent)
                    if detected:
                        if body_acc:
                            _append_to_page_section(current_section, "\n".join(body_acc))
                            body_acc = []
                        current_section = detected
                        _append_to_page_section(current_section, f"## {line.strip()}")
                    else:
                        body_acc.append(line)

                if body_acc:
                    _append_to_page_section(current_section, "\n".join(body_acc))

            for sec, parts in page_section_buffers:
                sec_text = "\n\n".join(parts).strip()
                if not sec_text:
                    continue
                full_text_parts.append(f"[Page {page_number} | {sec}]\n{sec_text}")

                for piece in _split_into_chunks(sec_text, max_chunk_chars=max_chunk_chars, overlap_chars=overlap_chars):
                    chunk_counter += 1
                    chunks.append(
                        ParsedChunk(
                            chunk_id=f"p{page_number}_c{chunk_counter}",
                            paper_title=paper_title,
                            section=sec,
                            page_number=page_number,
                            text=piece,
                            is_table=False,
                        )
                    )

            for t_idx, table_md in enumerate(tables_md, start=1):
                chunk_counter += 1
                table_section = current_section if current_section != "References" else "Results & Findings"
                chunks.append(
                    ParsedChunk(
                        chunk_id=f"p{page_number}_t{t_idx}_{chunk_counter}",
                        paper_title=paper_title,
                        section=table_section,
                        page_number=page_number,
                        text=f"[Extracted Table | Page {page_number}]\n{table_md}",
                        is_table=True,
                    )
                )
                full_text_parts.append(f"[Page {page_number} | {table_section} | Table]\n{table_md}")

        if not chunks:
            warnings.append("No text chunks could be extracted from the PDF.")

        return ParsedDocument(
            paper_title=paper_title,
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
