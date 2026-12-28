"""
Deterministic synthetic PDF regression tests for utils/pdf_parser.py (Milestone 5B.2).

Constructs controlled in-memory/temporary PyMuPDF documents verifying:
- Line-level heading prominence and robust body-font estimation against small table fonts.
- Rejection of wrapped prose continuations and inline bold prominence leaks.
- Preservation of genuine numbered, unnumbered, mixed-case, and bold headings.
- References -> Appendix state transitions (banners, split lettered headings, subsections).
- Rejection of bibliography entries mentioning "appendix" or "dataset".
- Table section provenance inside References vs. pre-References sections.
- Preservation of physical PDF page numbers, chunk text, chunk_id format, and tables.
"""

import hashlib
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.pdf_parser import ParsedChunk, _clean_text, _split_into_chunks, parse_pdf_to_chunks


def _draw_ruled_table(page: pymupdf.Page, x0: float, y0: float, rows) -> None:
    col_w = 110.0
    row_h = 18.0
    ncols = len(rows[0])
    nrows = len(rows)
    shape = page.new_shape()
    for r in range(nrows + 1):
        y = y0 + r * row_h
        shape.draw_line((x0, y), (x0 + ncols * col_w, y))
    for c in range(ncols + 1):
        x = x0 + c * col_w
        shape.draw_line((x, y0), (x, y0 + nrows * row_h))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            page.insert_text(
                (x0 + 6 + c * col_w, y0 + 13 + r * row_h),
                val,
                fontname="helv",
                fontsize=8.5,
            )


class TestPDFParserSectionIntegrity(unittest.TestCase):
    def _build_temp_pdf(self, build_fn) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        pdf_path = Path(td.name) / "synthetic.pdf"
        doc = pymupdf.open()
        build_fn(doc)
        doc.save(str(pdf_path))
        doc.close()
        return pdf_path

    def test_wrapped_prose_small_table_fonts_and_bold_leak_rejected(self):
        def _build(doc: pymupdf.Document) -> None:
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((72, 60), "Synthetic Study on Efficient Attention", fontname="hebo", fontsize=15)
            p1.insert_text((72, 95), "Abstract", fontname="hebo", fontsize=12)
            p1.insert_text((72, 112), "We evaluate efficient sequence modeling approaches in detail across benchmarks.", fontname="helv", fontsize=11)
            p1.insert_text((72, 138), "1. Introduction", fontname="hebo", fontsize=12)
            p1.insert_text((72, 155), "Long context models require careful scaling analysis.", fontname="helv", fontsize=11)

            # Page 2: Small 8.5pt table fonts + inline bold lead + wrapped continuation lines
            # mimicking Longformer p.10 ("starts from and continues\npre-training Pegasus...").
            p2 = doc.new_page(width=612, height=792)
            p2.insert_text((72, 55), "3. Results", fontname="hebo", fontsize=12)
            _draw_ruled_table(
                p2,
                72,
                70,
                [
                    ["Model", "Metric", "Score"],
                    ["Alpha", "F1", "88.2"],
                    ["Beta", "F1", "91.4"],
                ],
            )
            # Paragraph with an inline bold span ("Table 1:") in the same block as wrapped prose
            p2.insert_text((72, 155), "Table 1:", fontname="hebo", fontsize=11)
            p2.insert_text((118, 155), "compares models on arXiv and shows that the model starts from and continues", fontname="helv", fontsize=11)
            p2.insert_text((72, 170), "pre-training Pegasus (Zhang et al., 2020), a model for long inputs.", fontname="helv", fontsize=11)
            p2.insert_text((72, 185), "Appendix C for corpus details). We train two models with long windows and", fontname="helv", fontsize=11)
            p2.insert_text((72, 200), "performance. We evaluate downstream accuracy across all splits carefully.", fontname="helv", fontsize=11)

        pdf_path = self._build_temp_pdf(_build)
        parsed = parse_pdf_to_chunks(str(pdf_path))
        p2_prose = [c for c in parsed.chunks if c.page_number == 2 and not c.is_table]
        p2_tables = [c for c in parsed.chunks if c.page_number == 2 and c.is_table]

        self.assertEqual(len(p2_prose), 1)
        self.assertEqual(p2_prose[0].section, "Results & Findings")
        self.assertNotIn("## pre-training Pegasus", p2_prose[0].text)
        self.assertNotIn("## Appendix C for corpus details", p2_prose[0].text)
        self.assertNotIn("## performance. We evaluate", p2_prose[0].text)
        # Verify continuous sentence was not broken across chunks
        self.assertIn("continues\npre-training Pegasus", p2_prose[0].text)
        self.assertEqual(len(p2_tables), 1)
        self.assertEqual(p2_tables[0].section, "Results & Findings")

    def test_genuine_numbered_unnumbered_and_bold_lowercase_headings_preserved(self):
        def _build(doc: pymupdf.Document) -> None:
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((72, 60), "Unified Sequence Architecture Paper", fontname="hebo", fontsize=15)
            p1.insert_text((72, 95), "Introduction", fontname="hebo", fontsize=12)
            p1.insert_text((72, 112), "Context windows are growing across benchmarks.", fontname="helv", fontsize=11)
            p1.insert_text((72, 140), "2.1 Architecture", fontname="hebo", fontsize=12)
            p1.insert_text((72, 157), "We apply block sparse attention layers.", fontname="helv", fontsize=11)
            # Bold punctuated/lowercase run-in heading with structural support
            p1.insert_text((72, 185), "results.", fontname="hebo", fontsize=11)
            p1.insert_text((72, 200), "Accuracy improves from 72.1 to 84.5 across test folds.", fontname="helv", fontsize=11)
            p1.insert_text((72, 230), "Limitations", fontname="hebo", fontsize=12)
            p1.insert_text((72, 247), "Short inputs benefit less from sparse routing.", fontname="helv", fontsize=11)

        pdf_path = self._build_temp_pdf(_build)
        parsed = parse_pdf_to_chunks(str(pdf_path))
        sections = [c.section for c in parsed.chunks]
        self.assertIn("Introduction", sections)
        self.assertIn("Methodology", sections)
        self.assertIn("Results & Findings", sections)
        self.assertIn("Limitations", sections)
        joined = "\n".join(c.text for c in parsed.chunks)
        self.assertIn("## 2.1 Architecture", joined)
        self.assertIn("## results.", joined)

    def test_references_citations_do_not_exit_and_appendix_transitions_work(self):
        def _build(doc: pymupdf.Document) -> None:
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((72, 60), "Structured Benchmark Study", fontname="hebo", fontsize=15)
            p1.insert_text((72, 95), "6 Conclusion", fontname="hebo", fontsize=12)
            p1.insert_text((72, 112), "Our method scales linearly across long inputs.", fontname="helv", fontsize=11)
            p1.insert_text((72, 140), "References", fontname="hebo", fontsize=12)
            # Bibliography citations containing words like "appendix" and "dataset"
            p1.insert_text((72, 160), "[1] Jane Doe and John Smith. 2020. An appendix on sparse", fontname="helv", fontsize=10)
            p1.insert_text((72, 174), "dataset construction for long documents. In Proceedings of", fontname="helv", fontsize=10)
            p1.insert_text((72, 188), "NeurIPS, pages 1-12.", fontname="helv", fontsize=10)
            p1.insert_text((72, 206), "[2] Alice Roe et al. A study of appendix proofs. 2019.", fontname="helv", fontsize=10)

            # Page 2: Appendix begins via title suffix banner + split lettered heading ("A\nUniversal Approximators")
            p2 = doc.new_page(width=612, height=792)
            p2.insert_text((72, 60), "Structured Benchmark Study - Appendix", fontname="hebo", fontsize=14)
            p2.insert_text((72, 95), "A", fontname="hebo", fontsize=12)
            p2.insert_text((72, 110), "Universal Approximators", fontname="hebo", fontsize=12)
            p2.insert_text((72, 130), "Proofs of universal approximation hold under sparsity constraints.", fontname="helv", fontsize=11)
            # Isolated diagram nucleotide labels inside appendix must NOT become headings
            p2.insert_text((72, 160), "A", fontname="hebo", fontsize=11)
            p2.insert_text((72, 174), "G", fontname="hebo", fontsize=11)

            # Page 3: Appendix subsections (C Limitations, D Implementation details, Dataset)
            # MUST remain canonical section="Appendix" while preserving headings in chunk text!
            p3 = doc.new_page(width=612, height=792)
            p3.insert_text((72, 60), "C", fontname="hebo", fontsize=12)
            p3.insert_text((72, 75), "Limitations", fontname="hebo", fontsize=12)
            p3.insert_text((72, 95), "Theorem lower bounds apply for single-layer models.", fontname="helv", fontsize=11)
            p3.insert_text((72, 125), "D", fontname="hebo", fontsize=12)
            p3.insert_text((72, 140), "Implementation details", fontname="hebo", fontsize=12)
            p3.insert_text((72, 160), "Models were trained on 4x4 TPU slices.", fontname="helv", fontsize=11)
            p3.insert_text((72, 190), "Dataset", fontname="hebo", fontsize=11)
            p3.insert_text((72, 208), "We evaluate on 4096-token arXiv sequences.", fontname="helv", fontsize=11)

        pdf_path = self._build_temp_pdf(_build)
        parsed = parse_pdf_to_chunks(str(pdf_path))

        p1_refs = [c for c in parsed.chunks if c.page_number == 1 and "Jane Doe" in c.text]
        self.assertEqual(len(p1_refs), 1)
        self.assertEqual(p1_refs[0].section, "References")
        self.assertNotIn("Appendix", [c.section for c in parsed.chunks if c.page_number == 1])

        p2_chunks = [c for c in parsed.chunks if c.page_number == 2]
        self.assertTrue(all(c.section == "Appendix" for c in p2_chunks))
        p2_text = "\n".join(c.text for c in p2_chunks)
        self.assertIn("## A Universal Approximators", p2_text)
        self.assertNotIn("## A G", p2_text)

        p3_chunks = [c for c in parsed.chunks if c.page_number == 3]
        self.assertTrue(p3_chunks)
        self.assertTrue(all(c.section == "Appendix" for c in p3_chunks))
        p3_text = "\n".join(c.text for c in p3_chunks)
        self.assertIn("## C Limitations", p3_text)
        self.assertIn("## D Implementation details", p3_text)
        self.assertIn("## Dataset", p3_text)
        self.assertIn("4x4 TPU slices", p3_text)
        self.assertIn("4096-token arXiv sequences", p3_text)

    def test_tables_inside_references_keep_references_provenance(self):
        def _build(doc: pymupdf.Document) -> None:
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((72, 60), "Document With Table Inside References", fontname="hebo", fontsize=14)
            p1.insert_text((72, 95), "References", fontname="hebo", fontsize=12)
            p1.insert_text((72, 115), "[1] Author A et al. Citation overview. 2021.", fontname="helv", fontsize=10)
            _draw_ruled_table(
                p1,
                72,
                140,
                [
                    ["Citation", "Venue"],
                    ["Ref [1]", "NeurIPS"],
                    ["Ref [2]", "ICLR"],
                ],
            )

        pdf_path = self._build_temp_pdf(_build)
        parsed = parse_pdf_to_chunks(str(pdf_path))
        prefix = parsed.doc_sha256[:12]
        self.assertEqual(len(parsed.doc_sha256), 64)
        table_chunks = [c for c in parsed.chunks if c.is_table]
        self.assertEqual(len(table_chunks), 1)
        self.assertEqual(table_chunks[0].section, "References")
        self.assertEqual(table_chunks[0].page_number, 1)
        self.assertRegex(table_chunks[0].chunk_id, rf"^{prefix}_p1_t1_\d+$")

        prose_chunks = [c for c in parsed.chunks if not c.is_table]
        self.assertTrue(all(re.match(rf"^{prefix}_p\d+_c\d+$", c.chunk_id) for c in prose_chunks))


class TestConservativeDehyphenation(unittest.TestCase):
    def test_dehyphenation_positive_negative_and_scientific_notation(self):
        raw = (
            "An ef\ufb01cient \ufb02ow com-\nputed in Py-\nTorch with UTF-\n8 support, "
            "using RoBERTa-\nLarge and BigBird-\nPegasus at 128-\ntoken windows.\n"
            "Metrics: 91.4% ± 0.2, 1 × 10−5, α ≤ 0.05, loss x -\ny, soft\u00adhyphen."
        )
        cleaned = _clean_text(raw)
        self.assertIn("efficient flow computed in PyTorch", cleaned)
        self.assertIn("UTF-8 support", cleaned)
        self.assertIn("RoBERTa-Large", cleaned)
        self.assertIn("BigBird-Pegasus", cleaned)
        self.assertIn("128-token windows", cleaned)
        self.assertIn("91.4% ± 0.2", cleaned)
        self.assertIn("1 × 10−5", cleaned)
        self.assertIn("α ≤ 0.05", cleaned)
        self.assertIn("x -\ny", cleaned)
        self.assertIn("softhyphen", cleaned)


class TestWordSafeChunking(unittest.TestCase):
    def test_empty_and_small_inputs(self):
        self.assertEqual(_split_into_chunks(""), [])
        self.assertEqual(_split_into_chunks("   \n\n  "), [])
        self.assertEqual(_split_into_chunks("Short text."), ["Short text."])

    def test_word_safe_overlap_and_max_length(self):
        # Multiple multi-sentence paragraphs forcing several splits & overlaps
        para = (
            "Transformer attention scales quadratically across very long documents "
            "whenever every query token attends to every key token across the sequence. "
            "Sparse routing mitigates this memory bottleneck in practice cleanly."
        )
        full_text = "\n\n".join([f"Paragraph {i}. {para}" for i in range(1, 16)])
        chunks = _split_into_chunks(full_text, max_chunk_chars=500, overlap_chars=120)

        self.assertGreater(len(chunks), 3)
        for idx, ch in enumerate(chunks):
            self.assertTrue(ch.strip())
            self.assertLessEqual(len(ch), 500)
            if idx > 0:
                first_tok = ch.lstrip().split()[0]
                # Every overlapping chunk must start on a real complete word from full_text
                self.assertIn(first_tok, full_text.split())

        # Every paragraph marker must appear in at least one chunk in ascending order
        last_chunk_idx = 0
        for i in range(1, 16):
            marker = f"Paragraph {i}."
            found_at = next(
                (j for j in range(last_chunk_idx, len(chunks)) if marker in chunks[j]),
                None,
            )
            self.assertIsNotNone(found_at, msg=f"Missing {marker}")
            last_chunk_idx = found_at

    def test_overlong_sentence_and_unbroken_token_forward_progress(self):
        long_sent = " ".join(f"tokenword{i:03d}" for i in range(250)) + "."
        chunks = _split_into_chunks(long_sent, max_chunk_chars=400, overlap_chars=80)
        self.assertGreater(len(chunks), 4)
        all_words = set(long_sent.split())
        for ch in chunks:
            self.assertLessEqual(len(ch), 400)
            self.assertTrue(ch.strip())
            for tok in ch.split():
                self.assertIn(tok, all_words)

        unbroken = "Z" * 1200 + " trailing word"
        ub_chunks = _split_into_chunks(unbroken, max_chunk_chars=300, overlap_chars=60)
        self.assertTrue(ub_chunks)
        for ch in ub_chunks:
            self.assertTrue(ch.strip())
            self.assertLessEqual(len(ch), 300)
        self.assertTrue(any("trailing word" in ch for ch in ub_chunks))


class TestDocumentIdentityAndProvenance(unittest.TestCase):
    def test_deterministic_content_sha_and_collision_prevention(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dir_a = root / "a"
            dir_b = root / "b"
            dir_a.mkdir()
            dir_b.mkdir()

            pdf_a1 = dir_a / "paper.pdf"
            pdf_a2 = dir_b / "renamed_copy.pdf"
            pdf_b = dir_b / "paper.pdf"  # Identical filename & title, different body!

            doc1 = pymupdf.open()
            p1 = doc1.new_page()
            p1.insert_text((72, 72), "Shared Study Title", fontname="hebo", fontsize=14)
            p1.insert_text((72, 110), "1. Introduction", fontname="hebo", fontsize=12)
            p1.insert_text((72, 130), "First version reports accuracy 88.5 percent.", fontname="helv", fontsize=11)
            doc1.save(str(pdf_a1))
            doc1.close()

            shutil.copy2(pdf_a1, pdf_a2)

            doc2 = pymupdf.open()
            p2 = doc2.new_page()
            p2.insert_text((72, 72), "Shared Study Title", fontname="hebo", fontsize=14)
            p2.insert_text((72, 110), "1. Introduction", fontname="hebo", fontsize=12)
            p2.insert_text((72, 130), "Second distinct version reports accuracy 91.2 percent.", fontname="helv", fontsize=11)
            doc2.save(str(pdf_b))
            doc2.close()

            expected_sha = hashlib.sha256(pdf_a1.read_bytes()).hexdigest()
            res_a1 = parse_pdf_to_chunks(str(pdf_a1))
            res_a2 = parse_pdf_to_chunks(str(pdf_a2))
            res_b = parse_pdf_to_chunks(str(pdf_b))

            self.assertEqual(res_a1.doc_sha256, expected_sha)
            self.assertEqual(res_a1.doc_sha256, res_a2.doc_sha256)
            self.assertEqual([c.chunk_id for c in res_a1.chunks], [c.chunk_id for c in res_a2.chunks])

            # Same title & basename ("paper.pdf"), different bytes -> distinct hashes & zero chunk_id collisions
            self.assertNotEqual(res_a1.doc_sha256, res_b.doc_sha256)
            ids_a = {c.chunk_id for c in res_a1.chunks}
            ids_b = {c.chunk_id for c in res_b.chunks}
            self.assertEqual(len(ids_a & ids_b), 0)
            self.assertTrue(all(c.doc_sha256 == res_a1.doc_sha256 for c in res_a1.chunks))
            self.assertTrue(all(c.doc_sha256 == res_b.doc_sha256 for c in res_b.chunks))

    def test_parsed_chunk_backward_compatibility(self):
        legacy = ParsedChunk(
            chunk_id="raw_rf",
            paper_title="Legacy Title",
            section="Results & Findings",
            page_number=1,
            text="Legacy payload",
        )
        self.assertEqual(legacy.doc_sha256, "")
        self.assertFalse(legacy.is_table)


if __name__ == "__main__":
    unittest.main()

