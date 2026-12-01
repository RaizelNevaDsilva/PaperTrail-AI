"""
Lightweight evaluation harness for PaperTrail AI.

Verifies:
1. Two-column PDF parsing, table preservation, and section/page provenance.
2. Typed agent contracts (PaperProfile, CrossPaperComparison, SynthesisReport)
   and Consensus / Conditional Divergence / Direct Contradiction classification.
3. Grounded Q&A citation validity ([Paper, Sec, p.X]) via local hybrid retrieval
   (BM25 + TF-IDF) and explicit abstention on out-of-corpus questions.
4. HTTP 429 exponential backoff behavior.

Run offline (default, zero API cost):
    python eval/benchmark.py

Optionally test against a configured free-tier Gemini API key:
    python eval/benchmark.py --live
"""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple
from unittest.mock import MagicMock, patch

import pymupdf

# Ensure repository root is importable when invoked as `python eval/benchmark.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import PaperTrailCoordinator
from agents.research_query_skill import HybridChunkRetriever, ResearchQuerySkill
from utils.llm_client import MODEL_EXTRACTION, generate_with_backoff
from utils.pdf_parser import ParsedChunk, parse_pdf_to_chunks
from utils.schemas import (
    CitationRef,
    ClaimItem,
    ComparativeFinding,
    CrossPaperComparison,
    GroundedAnswer,
    PaperProfile,
    SynthesisDraft,
)

INLINE_CITATION_RE = re.compile(r'\[([^,\[\]]+),\s*([^,\[\]]+),\s*p\.(\d+)\]')


def _build_benchmark_pdfs() -> List[str]:
    """Creates two synthetic two-column academic PDFs with tables & references."""
    specs = [
        {
            "title": "SparseRoute: Block-Sparse Attention for Long Contexts",
            "abstract": (
                "We propose SparseRoute, a block-sparse attention mechanism for 128k-token reasoning. "
                "On LongBench, SparseRoute achieves 92.4% accuracy while cutting peak KV-cache memory by 42%."
            ),
            "method": (
                "We train a 7B transformer model with learned top-k block routing using AdamW "
                "and cosine learning-rate decay across 128k context windows."
            ),
            "results": (
                "SparseRoute significantly improves LongBench accuracy to 92.4% and outperforms dense attention. "
                "Latency decreases by 38% on 64k documents."
            ),
            "conclusion": (
                "SparseRoute improves long-context retrieval accuracy and efficiency. "
                "A key limitation is sensitivity to block size on code completion tasks."
            ),
            "table_rows": [("Dense Baseline", "86.2%"), ("SparseRoute", "92.4%")],
        },
        {
            "title": "Re-evaluating Block-Sparse Attention Under Noise",
            "abstract": (
                "We audit block-sparse attention under multi-hop distractor noise on LongBench. "
                "Contrary to prior reports, SparseRoute degrades LongBench accuracy to 61.0%."
            ),
            "method": (
                "We evaluate a 7B transformer model with identical AdamW training hyperparameters "
                "and 128k context windows under adversarial needle-in-a-haystack distractors."
            ),
            "results": (
                "SparseRoute significantly degrades LongBench accuracy to 61.0% when distractors exceed 32k tokens, "
                "whereas full dense attention retains 88.5% accuracy."
            ),
            "conclusion": (
                "Full dense attention remains more reliable under adversarial multi-hop noise. "
                "Future work should examine adaptive block sizing."
            ),
            "table_rows": [("Dense Attention", "88.5%"), ("SparseRoute", "61.0%")],
        },
    ]

    paths: List[str] = []
    for spec in specs:
        tf = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        paths.append(tf.name)
        tf.close()

        doc = pymupdf.open()
        p1 = doc.new_page(width=612, height=792)
        p1.insert_text((72, 32), "arXiv:2405.00001v1 [cs.CL] 1 May 2024", fontsize=8)
        p1.insert_textbox((72, 55, 540, 110), spec["title"], fontsize=16)
        p1.insert_textbox((72, 125, 540, 210), f"Abstract\n{spec['abstract']}", fontsize=10)
        p1.insert_textbox((50, 230, 290, 470), f"1. Introduction\nLong-context scaling is expensive.\n\n2. Methodology\n{spec['method']}", fontsize=10)
        p1.insert_textbox((320, 230, 560, 500), f"3. Results\n{spec['results']}", fontsize=10)
        p1.insert_text((300, 770), "1", fontsize=9)

        p2 = doc.new_page(width=612, height=792)
        p2.insert_textbox((50, 60, 290, 260), f"4. Conclusion\n{spec['conclusion']}", fontsize=10)
        p2.insert_textbox((320, 60, 560, 260), "References\n[1] Vaswani et al. Attention Is All You Need. 2017.\n[2] Dao et al. FlashAttention. 2022.", fontsize=9)

        # Ruled table on page 2
        shape = p2.new_shape()
        for y in (320, 345, 370, 395):
            shape.draw_line((60, y), (320, y))
        for x in (60, 200, 320):
            shape.draw_line((x, 320), (x, 395))
        shape.finish(color=(0, 0, 0), width=1)
        shape.commit()
        p2.insert_text((70, 337), "Model", fontsize=9)
        p2.insert_text((210, 337), "LongBench", fontsize=9)
        for idx, (m_name, score) in enumerate(spec["table_rows"]):
            y = 362 + idx * 25
            p2.insert_text((70, y), m_name, fontsize=9)
            p2.insert_text((210, y), score, fontsize=9)
        p2.insert_text((300, 770), "2", fontsize=9)

        doc.save(paths[-1])
        doc.close()

    return paths


def _verify_inline_citations(answer: GroundedAnswer, chunks: List[ParsedChunk]) -> Tuple[int, int]:
    """
    Verifies every inline `[Paper, Section, p.X]` citation against actual parsed chunks.
    Returns (verified_count, total_count).
    """
    matches = INLINE_CITATION_RE.findall(answer.answer)
    if not matches and answer.citations:
        matches = [(c.paper_title, c.section, str(c.page_number)) for c in answer.citations]

    valid_lookup = {(c.paper_title.lower(), int(c.page_number)) for c in chunks}
    verified = 0
    for paper, _sec, page_str in matches:
        p_num = int(page_str)
        if any(
            (paper.strip().lower() in vp or vp in paper.strip().lower()) and vpage == p_num
            for vp, vpage in valid_lookup
        ):
            verified += 1
    return verified, len(matches)


def run_benchmark(live: bool = False) -> int:
    pdf_paths = _build_benchmark_pdfs()
    checks_passed = 0
    checks_total = 0

    def _record(name: str, ok: bool, detail: str = "") -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        if ok:
            checks_passed += 1
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}" + (f" — {detail}" if detail else ""))

    try:
        # 1. Parser provenance & table preservation
        parsed_docs = [parse_pdf_to_chunks(p) for p in pdf_paths]
        all_chunks = [c for d in parsed_docs for c in d.chunks]
        has_tables = any(c.is_table and "SparseRoute" in c.text for c in all_chunks)
        concl_clean = all(
            "Vaswani" not in c.text
            for c in all_chunks
            if c.section == "Conclusion"
        )
        _record(
            "M2 Parser provenance & isolation",
            len(all_chunks) >= 8 and has_tables and concl_clean,
            f"chunks={len(all_chunks)}, tables={has_tables}, references_isolated={concl_clean}",
        )

        # 2. Rate-limit 429 exponential backoff
        attempts = {"n": 0}
        delays: List[float] = []

        class _Err429(Exception):
            status_code = 429

        fake_client = MagicMock()

        def _flaky(**kwargs):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise _Err429("429 RESOURCE_EXHAUSTED")
            return "recovered"

        fake_client.models.generate_content.side_effect = _flaky
        out = generate_with_backoff(
            fake_client,
            model=MODEL_EXTRACTION,
            contents="ping",
            max_retries=3,
            base_delay=0.05,
            sleep_fn=delays.append,
        )
        _record(
            "HTTP 429 exponential backoff",
            out == "recovered" and attempts["n"] == 3 and len(delays) == 2 and delays[1] >= delays[0],
            f"attempts={attempts['n']}, delays={[round(d, 3) for d in delays]}",
        )

        # 3. End-to-end deterministic fallback pipeline + Direct Contradiction detection
        with patch("utils.llm_client.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            coord = PaperTrailCoordinator()
            md = coord.analyze_papers(pdf_paths)
            contra = [
                f for f in (coord.comparison_result.findings if coord.comparison_result else [])
                if f.classification == "Direct Contradiction"
            ]
            _record(
                "M3 Fallback pipeline & Direct Contradiction",
                coord.execution_status.get("overall_mode") == "fallback" and len(contra) >= 1 and "## 4. Direct Contradiction" in md,
                f"contradictions={len(contra)}",
            )

            # 4. Hybrid retrieval & grounded citations (fallback Q&A)
            skill = ResearchQuerySkill()
            ans_in = skill.answer_question_structured(
                "What accuracy does SparseRoute achieve on LongBench and what happens under noise?",
                coord.paper_analyses,
                chunks=coord.all_chunks,
                comparison_result=coord.comparison_result,
            )
            verified_n, total_n = _verify_inline_citations(ans_in, coord.all_chunks)
            _record(
                "M4 Grounded Q&A inline citations (fallback)",
                (not ans_in.abstained) and total_n >= 1 and verified_n == total_n,
                f"verified={verified_n}/{total_n}",
            )

            # 5. Explicit abstention on out-of-corpus question
            ans_out = skill.answer_question_structured(
                "What temperature and baking duration are recommended for sourdough croissants?",
                coord.paper_analyses,
                chunks=coord.all_chunks,
                comparison_result=coord.comparison_result,
            )
            _record(
                "M4 Explicit abstention on missing evidence",
                ans_out.abstained is True and len(ans_out.citations) == 0,
                f"abstained={ans_out.abstained}",
            )

        # 6. Mocked Gemini Q&A grounding & model check
        qa_client = MagicMock()
        seen_models: List[str] = []

        def _qa_gen(*, model, contents, config=None):
            seen_models.append(model)
            resp = MagicMock()
            resp.parsed = GroundedAnswer(
                answer=(
                    f"SparseRoute achieves 92.4% accuracy [{parsed_docs[0].paper_title}, Results & Findings, p.1] "
                    f"but drops to 61.0% under noise [{parsed_docs[1].paper_title}, Results & Findings, p.1]."
                ),
                abstained=False,
                citations=[
                    CitationRef(paper_title=parsed_docs[0].paper_title, section="Results & Findings", page_number=1),
                    CitationRef(paper_title=parsed_docs[1].paper_title, section="Results & Findings", page_number=1),
                ],
            )
            return resp

        qa_client.models.generate_content.side_effect = _qa_gen
        with patch("agents.research_query_skill.create_genai_client", return_value=(qa_client, "GEMINI_API_KEY", None)):
            skill_llm = ResearchQuerySkill()
            ans_llm = skill_llm.answer_question_structured(
                "Compare SparseRoute LongBench accuracy across the two papers.",
                coord.paper_analyses,
                chunks=all_chunks,
                comparison_result=coord.comparison_result,
            )
            v_llm, t_llm = _verify_inline_citations(ans_llm, all_chunks)
            _record(
                "M4 Grounded Q&A with Gemini mock (gemini-3.5-flash-lite)",
                seen_models == ["gemini-3.5-flash-lite"] and v_llm == t_llm and t_llm == 2,
                f"model={seen_models}, verified={v_llm}/{t_llm}",
            )

        # 7. Optional live free-tier API check
        if live:
            live_coord = PaperTrailCoordinator()
            live_md = live_coord.analyze_papers(pdf_paths)
            live_mode = live_coord.execution_status.get("overall_mode")
            live_skill = ResearchQuerySkill()
            live_ans = live_skill.answer_question_structured(
                "What LongBench accuracy does SparseRoute achieve?",
                live_coord.paper_analyses,
                chunks=live_coord.all_chunks,
                comparison_result=live_coord.comparison_result,
            )
            lv, lt = _verify_inline_citations(live_ans, live_coord.all_chunks)
            _record(
                "Live Gemini end-to-end run",
                live_mode in ("gemini", "partial") and bool(live_md) and (lv == lt),
                f"mode={live_mode}, qa_mode={live_ans.execution_mode}, verified={lv}/{lt}",
            )

    finally:
        for path in pdf_paths:
            if os.path.exists(path):
                os.remove(path)

    print(f"\nBenchmark summary: {checks_passed}/{checks_total} checks passed.")
    return 0 if checks_passed == checks_total else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PaperTrail AI evaluation benchmark")
    parser.add_argument("--live", action="store_true", help="Also run a live free-tier Gemini API pass")
    args = parser.parse_args()
    raise SystemExit(run_benchmark(live=args.live))
