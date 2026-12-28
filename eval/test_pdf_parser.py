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

from pathlib import Path
import re
import sys
import tempfile
import unittest

import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.pdf_parser import parse_pdf_to_chunks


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
        table_chunks = [c for c in parsed.chunks if c.is_table]
        self.assertEqual(len(table_chunks), 1)
        self.assertEqual(table_chunks[0].section, "References")
        self.assertEqual(table_chunks[0].page_number, 1)
        self.assertRegex(table_chunks[0].chunk_id, r"^p1_t1_\d+$")

        prose_chunks = [c for c in parsed.chunks if not c.is_table]
        self.assertTrue(all(re.match(r"^p\d+_c\d+$", c.chunk_id) for c in prose_chunks))


if __name__ == "__main__":
    unittest.main()

