"""
Deterministic unit tests for PDFAnalysisAgent Appendix compatibility and claim extraction.

Verifies that scientifically relevant Appendix subsections and tables are included
in deterministic fallback synthesis and claim extraction while preserving canonical
section="Appendix" and exact page provenance, and without promoting pure mathematical
proofs or unrelated Appendix text into research findings.
"""

from pathlib import Path
import sys
import unittest

EVAL_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVAL_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.pdf_agent import PDFAnalysisAgent
from utils.pdf_parser import ParsedChunk, ParsedDocument


class TestPDFAgentAppendixCompatibility(unittest.TestCase):
    def setUp(self):
        self.agent = PDFAnalysisAgent()
        self.agent.client = None

    def _build_mixed_doc(self) -> ParsedDocument:
        chunks = [
            ParsedChunk(
                chunk_id="doc1_p1_c1",
                paper_title="Sparse Transformer Paper",
                section="Abstract",
                page_number=1,
                text="## Abstract\nOur sparse model achieves strong accuracy on long documents.",
            ),
            ParsedChunk(
                chunk_id="doc1_p3_c1",
                paper_title="Sparse Transformer Paper",
                section="Methodology",
                page_number=3,
                text="## 3 Method\nWe combine sliding window attention with task-specific global tokens.",
            ),
            ParsedChunk(
                chunk_id="doc1_p6_c1",
                paper_title="Sparse Transformer Paper",
                section="Results & Findings",
                page_number=6,
                text="## 5 Results\nThe sparse encoder outperformed the dense baseline by 2.4% accuracy on QA.",
            ),
            ParsedChunk(
                chunk_id="doc1_p12_c1",
                paper_title="Sparse Transformer Paper",
                section="Appendix",
                page_number=12,
                text=(
                    "## A Proof of Universal Approximators\n"
                    "Theorem 1. Consider any continuous shift-equivariant function on compact domains. "
                    "Proof. Suppose delta > 0 holds by induction over blocks and Q.E.D."
                ),
            ),
            ParsedChunk(
                chunk_id="doc1_p13_c1",
                paper_title="Sparse Transformer Paper",
                section="Appendix",
                page_number=13,
                text=(
                    "## B Miscellaneous Artifact Notes\n"
                    "Formatting templates and LaTeX macro definitions used for camera-ready typesetting."
                ),
            ),
            ParsedChunk(
                chunk_id="doc1_p14_c1",
                paper_title="Sparse Transformer Paper",
                section="Appendix",
                page_number=14,
                text=(
                    "## C Limitations\n"
                    "Sparse block kernels require padded sequence lengths that increase memory usage on short inputs."
                ),
            ),
            ParsedChunk(
                chunk_id="doc1_p15_c1",
                paper_title="Sparse Transformer Paper",
                section="Appendix",
                page_number=15,
                text=(
                    "## D Implementation Details\n"
                    "Pre-training used learning rate 1e-4, batch size 256, and 16 TPU v3 chips for 500k steps."
                ),
            ),
            ParsedChunk(
                chunk_id="doc1_p16_c1",
                paper_title="Sparse Transformer Paper",
                section="Appendix",
                page_number=16,
                text=(
                    "## E.4 Additional Classification Experiments\n"
                    "Sparse-Large achieved 94.8% accuracy on IMDB classification and improved F1 by 1.3%."
                ),
            ),
            ParsedChunk(
                chunk_id="doc1_p16_c2",
                paper_title="Sparse Transformer Paper",
                section="Appendix",
                page_number=16,
                is_table=True,
                text=(
                    "## E.4 Additional Classification Experiments\n"
                    "| Model | ArXiv F1 | IMDB Acc |\n"
                    "| --- | --- | --- |\n"
                    "| RoBERTa-Base | 85.1 | 93.5 |\n"
                    "| Sparse-Base | 87.3 | 94.8 |"
                ),
            ),
        ]
        return ParsedDocument(
            paper_title="Sparse Transformer Paper",
            authors=["A. Researcher"],
            page_count=16,
            chunks=chunks,
        )

    def test_appendix_relevant_content_routed_without_relabeling_chunks(self):
        doc = self._build_mixed_doc()
        original_sections = [c.section for c in doc.chunks]

        profile = self.agent._fallback_from_chunks(doc)

        # Canonical chunk sections must never be mutated/relabeled
        self.assertEqual([c.section for c in doc.chunks], original_sections)

        # Appendix implementation details -> Methodology
        self.assertIn("16 TPU v3 chips", profile.methodology)
        self.assertIn("learning rate 1e-4", profile.methodology)

        # Appendix limitations -> Limitations
        self.assertIn("padded sequence lengths", profile.limitations)

        # Appendix empirical results & tables -> Key Findings
        self.assertIn("94.8% accuracy on IMDB", profile.key_findings)
        self.assertIn("Sparse-Base", profile.key_findings)
        self.assertIn("87.3", profile.key_findings)

        # Pure proofs and irrelevant artifact notes must NOT pollute findings/methodology
        self.assertNotIn("Universal Approximators", profile.key_findings)
        self.assertNotIn("Q.E.D.", profile.key_findings)
        self.assertNotIn("LaTeX macro definitions", profile.key_findings)
        self.assertNotIn("LaTeX macro definitions", profile.methodology)

    def test_appendix_claims_preserve_canonical_section_and_page_provenance(self):
        doc = self._build_mixed_doc()
        claims = self.agent._extract_claims_from_chunks(doc.chunks)

        # Non-appendix main-body claim remains intact
        main_claims = [c for c in claims if c.section == "Results & Findings"]
        self.assertTrue(any("dense baseline" in c.claim_text and c.page_number == 6 for c in main_claims))

        # Empirical appendix prose claim preserves section="Appendix" and exact page=16
        app_claims = [c for c in claims if c.section == "Appendix"]
        self.assertTrue(
            any("94.8% accuracy" in c.claim_text and c.page_number == 16 for c in app_claims)
        )

        # Pure proof claim on page 12 must NOT be extracted
        self.assertFalse(any(c.page_number == 12 for c in app_claims))
        self.assertFalse(any(c.page_number == 13 for c in app_claims))

    def test_appendix_table_only_results_extracted_when_no_prose_sentence_matches(self):
        chunks = [
            ParsedChunk(
                chunk_id="tbl_p20_c1",
                paper_title="Table Only Appendix Paper",
                section="Appendix",
                page_number=20,
                is_table=True,
                text=(
                    "## F Summarization Benchmarks\n"
                    "| Model | ROUGE-1 | ROUGE-L |\n"
                    "| --- | --- | --- |\n"
                    "| BigBird-Pegasus | 46.63 | 42.38 |"
                ),
            )
        ]
        claims = self.agent._extract_claims_from_chunks(chunks)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].section, "Appendix")
        self.assertEqual(claims[0].page_number, 20)
        self.assertIn("46.63", claims[0].claim_text)
        self.assertIn("BigBird-Pegasus", claims[0].claim_text)


if __name__ == "__main__":
    unittest.main()
