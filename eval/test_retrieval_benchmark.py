"""
Deterministic synthetic unit tests for eval/retrieval_benchmark.py.

Uses purely in-memory `ParsedChunk` objects and temporary synthetic PDFs;
does not access real dev/test corpus PDFs, held-out questions, or external APIs.
"""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pymupdf

EVAL_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVAL_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.research_query_skill import HybridChunkRetriever, ResearchQuerySkill
from eval.retrieval_benchmark import (
    ChunkMeta,
    CorpusVerificationError,
    _aggregate_answerable_block,
    _aggregate_gate_and_contamination,
    anchor_matches_text,
    build_corpus_index,
    check_topk_prefix_consistency,
    compute_parser_evidence_ceiling,
    evaluate_hits_for_question,
    main as evaluator_main,
    normalize_for_eval,
    resolve_hit_meta,
    run_retrieval_evaluation,
    save_report_json,
    verify_and_load_corpus_manifest,
)
from utils.pdf_parser import ParsedChunk, ParsedDocument


def _make_ev(
    ev_id: str,
    fact_group: str,
    doc_id: str,
    page: int,
    anchors,
    requirement: str = "required",
):
    return {
        "evidence_id": ev_id,
        "fact_group": fact_group,
        "requirement": requirement,
        "document_id": doc_id,
        "pdf_page": page,
        "section_or_table": "Section 1",
        "quote_or_cells": {"quote": " | ".join(anchors), "cells": []},
        "supported_claim": "Synthetic claim",
        "match_anchors": list(anchors),
    }


def _make_q(qid: str, category: str, gold_evidence, answerable: bool = True, unans_type=None):
    return {
        "question_id": qid,
        "question": f"Synthetic question {qid}",
        "category": category,
        "answerable": answerable,
        "unanswerable_type": unans_type,
        "expected_answer": "Synthetic answer",
        "gold_evidence": list(gold_evidence),
        "absence_verification": None if answerable else "Verified absent.",
        "annotation_notes": [],
    }


def _make_meta(doc_id: str, idx: int, chunk: ParsedChunk) -> ChunkMeta:
    return ChunkMeta(
        document_id=doc_id,
        global_idx=idx,
        global_chunk_key=f"{doc_id}::{chunk.chunk_id}#{idx}",
        pdf_page=chunk.page_number,
        section=chunk.section,
        is_table=chunk.is_table,
        norm_text=normalize_for_eval(chunk.text),
    )


class TestNormalizationAndNumericBoundaries(unittest.TestCase):
    def test_unicode_ligatures_separated_diaeresis_and_markdown_pipes(self):
        raw = (
            "Efﬁcient ﬂow of Nystr¨omformer achieves 1 × 10−5 under “clean”\n"
            "compu-\ntation.\n"
            "| Model | Score | Delta |\n"
            "| --- | --- | --- |\n"
            "| Nystr¨omformer | 91.4% | ±0.2 |\n"
        )
        norm = normalize_for_eval(raw)
        self.assertIn("Efficient flow of Nystromformer achieves 1 × 10-5 under \"clean\" computation.", norm)
        self.assertIn("Model Score Delta", norm)
        self.assertIn("Nystromformer 91.4% ±0.2", norm)
        self.assertNotIn("---", norm)
        self.assertNotIn("|", norm)

    def test_nfd_ascii_latin_folding_preserves_greek_and_non_latin_marks(self):
        # Latin accented letters fold cleanly to ASCII; Greek precomposed / combining
        # marks and Arabic/Cyrillic marks remain intact.
        sample = "Nyströmformer résumé naïve α\u0302 ά Ελλάδα αβγ Σ Δ Ω"
        norm = normalize_for_eval(sample)
        self.assertIn("Nystromformer resume naive", norm)
        self.assertIn("α\u0302", normalize_for_eval("α\u0302"))
        self.assertIn("ά Ελλάδα αβγ Σ Δ Ω", norm)

    def test_numeric_boundary_prevents_partial_number_false_matches(self):
        a = normalize_for_eval("1.21")
        # Must NOT match substrings inside larger integers, longer decimals, or version strings
        for bad in ("value 1.215", "value 11.21", "value 1.210", "section 1.21.5", "0.1.21"):
            self.assertFalse(
                anchor_matches_text(a, normalize_for_eval(bad)),
                msg=f"Anchor '1.21' unexpectedly matched '{bad}'",
            )
        # Must preserve valid sentence/punctuation/unit boundaries
        for good in (
            "1.21",
            "score is 1.21.",
            "score is 1.21, next",
            "(1.21)",
            "gain 1.21%",
            "speedup 1.21×",
            "1.21 ms",
            "-1.21",
            "=1.21",
        ):
            self.assertTrue(
                anchor_matches_text(a, normalize_for_eval(good)),
                msg=f"Anchor '1.21' failed valid boundary in '{good}'",
            )


class TestEvaluatorMetricsAndRules(unittest.TestCase):
    def test_known_recall_and_mrr(self):
        c1 = ParsedChunk(chunk_id="p1_c1", paper_title="Doc A", section="Intro", page_number=1, text="distractor one")
        c2 = ParsedChunk(chunk_id="p2_c2", paper_title="Doc A", section="Methods", page_number=2, text="alpha anchor and beta anchor")
        c3 = ParsedChunk(chunk_id="p4_c3", paper_title="Doc A", section="Results", page_number=4, text="gamma anchor")
        metas = {id(c): _make_meta("doc_a", i, c) for i, c in enumerate((c1, c2, c3))}

        q = _make_q(
            "q1",
            "direct_factual",
            [
                _make_ev("ev1", "fg1", "doc_a", 2, ["alpha anchor", "beta anchor"]),
                _make_ev("ev2", "fg2", "doc_a", 4, ["gamma anchor"]),
            ],
        )
        res = evaluate_hits_for_question(q, {6: [(c1, 0.9), (c2, 0.8), (c3, 0.7)], 10: [(c1, 0.9), (c2, 0.8), (c3, 0.7)]}, metas)
        k6 = res["by_k"][6]
        self.assertEqual(k6["req_page_hits"], 2)
        self.assertEqual(k6["req_page_total"], 2)
        self.assertAlmostEqual(k6["page_recall"], 1.0)
        self.assertAlmostEqual(k6["strict_ev_recall"], 1.0)
        self.assertAlmostEqual(k6["page_mrr"], 0.5)       # rank 2
        self.assertAlmostEqual(k6["strict_ev_mrr"], 0.5)  # rank 2
        self.assertAlmostEqual(k6["req_fg_coverage"], 1.0)
        self.assertTrue(k6["complete_evidence_covered"])

    def test_duplicate_chunk_ids_across_documents(self):
        c_a = ParsedChunk(chunk_id="p1_c1", paper_title="SameTitle", section="Intro", page_number=1, text="unique doc A phrase")
        c_b = ParsedChunk(chunk_id="p1_c1", paper_title="SameTitle", section="Intro", page_number=1, text="unique doc B phrase")
        metas = {id(c_a): _make_meta("doc_a", 0, c_a), id(c_b): _make_meta("doc_b", 1, c_b)}

        self.assertEqual(resolve_hit_meta(c_a, metas).document_id, "doc_a")
        self.assertEqual(resolve_hit_meta(c_b, metas).document_id, "doc_b")

        q = _make_q("q_dup_id", "direct_factual", [_make_ev("ev1", "fg1", "doc_b", 1, ["unique doc B phrase"])])
        # Only c_a (same chunk_id="p1_c1" and page=1, but doc_a!) is retrieved -> must NOT match doc_b
        res = evaluate_hits_for_question(q, {6: [(c_a, 0.9)], 10: [(c_a, 0.9)]}, metas)
        self.assertAlmostEqual(res["by_k"][6]["page_recall"], 0.0)
        self.assertAlmostEqual(res["by_k"][6]["strict_ev_recall"], 0.0)

    def test_correct_page_wrong_evidence_and_partial_vs_union_anchors(self):
        c_wrong_sec = ParsedChunk(chunk_id="p3_c1", paper_title="A", section="Intro", page_number=3, text="unrelated prose on page three")
        c_part1 = ParsedChunk(chunk_id="p3_c2", paper_title="A", section="Results", page_number=3, text="contains first anchor phrase")
        c_part2 = ParsedChunk(chunk_id="p3_c3", paper_title="A", section="Results", page_number=3, text="contains second anchor phrase", is_table=True)
        metas = {
            id(c_wrong_sec): _make_meta("doc_a", 0, c_wrong_sec),
            id(c_part1): _make_meta("doc_a", 1, c_part1),
            id(c_part2): _make_meta("doc_a", 2, c_part2),
        }
        q = _make_q("q_part", "methodology_numerical", [_make_ev("ev1", "fg1", "doc_a", 3, ["first anchor", "second anchor"])])

        # Case 1: right page, wrong passage -> page_recall=1, strict=0, any=0
        r_wrong = evaluate_hits_for_question(q, {6: [(c_wrong_sec, 0.9)]}, metas, k_values=(6,))
        self.assertAlmostEqual(r_wrong["by_k"][6]["page_recall"], 1.0)
        self.assertAlmostEqual(r_wrong["by_k"][6]["page_mrr"], 1.0)
        self.assertAlmostEqual(r_wrong["by_k"][6]["strict_ev_recall"], 0.0)
        self.assertAlmostEqual(r_wrong["by_k"][6]["strict_ev_mrr"], 0.0)

        # Case 2: partial anchor match -> any=1, strict=0, anchor_ratio=0.5
        r_partial = evaluate_hits_for_question(q, {6: [(c_part1, 0.8)]}, metas, k_values=(6,))
        self.assertAlmostEqual(r_partial["by_k"][6]["any_ev_recall"], 1.0)
        self.assertAlmostEqual(r_partial["by_k"][6]["strict_ev_recall"], 0.0)
        self.assertAlmostEqual(r_partial["by_k"][6]["anchor_ratio_mean"], 0.5)

        # Case 3: split across two chunks on same page -> strict=1.0, duplicate_page_hits=1, strict_ev_mrr=1/2 (completes at rank 2)
        r_union = evaluate_hits_for_question(q, {6: [(c_part1, 0.9), (c_part2, 0.7)]}, metas, k_values=(6,))
        self.assertAlmostEqual(r_union["by_k"][6]["strict_ev_recall"], 1.0)
        self.assertAlmostEqual(r_union["by_k"][6]["any_ev_mrr"], 1.0)
        self.assertAlmostEqual(r_union["by_k"][6]["strict_ev_mrr"], 0.5)
        self.assertEqual(r_union["by_k"][6]["duplicate_page_hits"], 1)

    def test_optional_cannot_substitute_and_alternative_vs_independent_fact_groups(self):
        c_req1 = ParsedChunk(chunk_id="p10_c1", paper_title="A", section="Methods", page_number=10, text="fact one alt A")
        c_opt1 = ParsedChunk(chunk_id="p41_c2", paper_title="A", section="Appendix", page_number=41, text="optional reinforcement")
        c_alt2 = ParsedChunk(chunk_id="p15_c3", paper_title="A", section="Methods", page_number=15, text="fact one alt B")
        c_indep = ParsedChunk(chunk_id="p20_c4", paper_title="A", section="Results", page_number=20, text="independent fact two")
        metas = {id(c): _make_meta("doc_a", i, c) for i, c in enumerate((c_req1, c_opt1, c_alt2, c_indep))}

        q = _make_q(
            "q_fg",
            "cross_paper_comparison",
            [
                _make_ev("ev_r1a", "fg_shared", "doc_a", 10, ["fact one alt A"], requirement="required"),
                _make_ev("ev_r1b", "fg_shared", "doc_a", 15, ["fact one alt B"], requirement="required"),
                _make_ev("ev_opt", "fg_shared", "doc_a", 41, ["optional reinforcement"], requirement="optional"),
                _make_ev("ev_indep", "fg_indep", "doc_a", 20, ["independent fact two"], requirement="required"),
            ],
        )

        # Only optional evidence hit -> must NOT satisfy fg_shared
        r_opt_only = evaluate_hits_for_question(q, {6: [(c_opt1, 0.9), (c_indep, 0.8)]}, metas, k_values=(6,))
        self.assertAlmostEqual(r_opt_only["by_k"][6]["req_fg_coverage"], 0.5)
        self.assertFalse(r_opt_only["by_k"][6]["complete_evidence_covered"])

        # Alternative ev_r1b (required in same fg_shared) + independent ev_indep -> full fact_group coverage!
        r_alt_ok = evaluate_hits_for_question(q, {6: [(c_alt2, 0.9), (c_indep, 0.8)]}, metas, k_values=(6,))
        self.assertAlmostEqual(r_alt_ok["by_k"][6]["req_fg_coverage"], 1.0)
        self.assertTrue(r_alt_ok["by_k"][6]["complete_evidence_covered"])

    def test_unanswerables_excluded_and_empty_hits_and_multi_paper(self):
        ca = ParsedChunk(chunk_id="p2_c1", paper_title="A", section="Methods", page_number=2, text="doc A detail")
        cb = ParsedChunk(chunk_id="p5_c1", paper_title="B", section="Methods", page_number=5, text="doc B detail")
        cref = ParsedChunk(chunk_id="p9_c2", paper_title="A", section="References", page_number=9, text="[1] Vaswani et al. arXiv:1706.03762. 2017.")
        metas = {id(ca): _make_meta("doc_a", 0, ca), id(cb): _make_meta("doc_b", 1, cb), id(cref): _make_meta("doc_a", 2, cref)}

        q_multi = _make_q(
            "q_multi",
            "cross_paper_comparison",
            [
                _make_ev("ev_a", "fg_a", "doc_a", 2, ["doc A detail"]),
                _make_ev("ev_b", "fg_b", "doc_b", 5, ["doc B detail"]),
            ],
        )
        q_miss = _make_q("q_single_empty", "direct_factual", [_make_ev("ev_c", "fg_c", "doc_a", 2, ["doc A detail"])])
        q_unans_near = _make_q("q_unans_1", "unanswerable", [], answerable=False, unans_type="on_topic_near_miss")
        q_unans_off = _make_q("q_unans_2", "unanswerable", [], answerable=False, unans_type="off_topic")

        rec_multi = evaluate_hits_for_question(q_multi, {6: [(ca, 0.8), (cref, 0.6)]}, metas, k_values=(6,))
        rec_miss = evaluate_hits_for_question(q_miss, {6: []}, metas, k_values=(6,))
        rec_near = evaluate_hits_for_question(q_unans_near, {6: [(cb, 0.4)]}, metas, k_values=(6,))
        rec_off = evaluate_hits_for_question(q_unans_off, {6: []}, metas, k_values=(6,))

        agg = _aggregate_answerable_block([rec_multi, rec_miss, rec_near, rec_off], k=6)
        # Only 2 answerable questions in denominator; q_multi got 0.5 page/fg recall, q_miss got 0.0 -> mean = 0.25
        self.assertEqual(agg["question_count"], 2)
        self.assertAlmostEqual(agg["page_recall_macro"], 0.25)
        self.assertEqual(agg["multi_paper_question_count"], 1)
        self.assertAlmostEqual(agg["multi_paper_both_docs_any_req_page_rate"], 0.0)
        self.assertAlmostEqual(agg["multi_paper_complete_evidence_rate"], 0.0)

        # Now hit both doc_a and doc_b on q_multi
        rec_multi_full = evaluate_hits_for_question(q_multi, {6: [(ca, 0.8), (cb, 0.7)]}, metas, k_values=(6,))
        agg_full = _aggregate_answerable_block([rec_multi_full, rec_miss, rec_near, rec_off], k=6)
        self.assertAlmostEqual(agg_full["multi_paper_both_docs_any_req_page_rate"], 1.0)
        self.assertAlmostEqual(agg_full["multi_paper_complete_evidence_rate"], 1.0)

        gate_contam = _aggregate_gate_and_contamination([rec_multi, rec_miss, rec_near, rec_off], k=6)
        gates = gate_contam["retrieval_gate_by_cohort"]
        self.assertAlmostEqual(gates["answerable"]["empty_hit_rate"], 0.5)
        self.assertAlmostEqual(gates["on_topic_near_miss"]["empty_hit_rate"], 0.0)
        self.assertAlmostEqual(gates["off_topic"]["empty_hit_rate"], 1.0)

        contam = gate_contam["contamination"]["all_queries"]
        self.assertEqual(contam["parser_tagged_references_hits"], 1)
        self.assertEqual(contam["heuristic_bibliography_hits"], 1)
        self.assertEqual(contam["total_returned_chunks"], 3)

    def test_parser_evidence_availability_ceiling(self):
        c1 = ParsedChunk(chunk_id="p1_c1", paper_title="A", section="Methods", page_number=1, text="present anchor here")
        metas = {id(c1): _make_meta("doc_a", 0, c1)}
        q = _make_q(
            "q_ceil",
            "direct_factual",
            [
                _make_ev("ev_ok", "fg1", "doc_a", 1, ["present anchor"]),
                _make_ev("ev_missing", "fg2", "doc_a", 2, ["missing table anchor"]),
            ],
        )
        ceil = compute_parser_evidence_ceiling([q], metas)
        self.assertEqual(ceil["required_evidence_available"], 1)
        self.assertEqual(ceil["required_evidence_total"], 2)
        self.assertAlmostEqual(ceil["required_evidence_availability_rate"], 0.5)
        self.assertAlmostEqual(ceil["question_complete_availability_rate"], 0.0)
        self.assertEqual(len(ceil["missing_by_question"]), 1)
        self.assertEqual(ceil["missing_by_question"][0]["missing_evidence"][0]["evidence_id"], "ev_missing")

    def test_topk_prefix_consistency_and_divergence_detection(self):
        chunks = [
            ParsedChunk(chunk_id=f"p1_c{i}", paper_title="A", section="Body", page_number=1, text=f"sparse attention block latency token {i} benchmark")
            for i in range(1, 12)
        ]
        retriever = HybridChunkRetriever(chunks)
        h6 = retriever.retrieve("sparse attention block latency benchmark", top_k=6)
        h10 = retriever.retrieve("sparse attention block latency benchmark", top_k=10)
        self.assertTrue(check_topk_prefix_consistency(h6, h10, small_k=6)["consistent"])

        # Simulate diverged rank order
        h10_swapped = list(h10)
        h10_swapped[0], h10_swapped[1] = h10_swapped[1], h10_swapped[0]
        div = check_topk_prefix_consistency(h6, h10_swapped, small_k=6)
        self.assertFalse(div["consistent"])


class TestVerificationAndArtifacts(unittest.TestCase):
    def test_corpus_verification_failures(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf_path = root / "sample.pdf"
            doc = pymupdf.open()
            p = doc.new_page()
            p.insert_text((72, 72), "Hello PaperTrail")
            doc.save(str(pdf_path))
            doc.close()

            real_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"

            # 1. Valid manifest passes
            manifest_path.write_text(
                json.dumps({
                    "documents": [
                        {"document_id": "sample", "split": "dev", "path": str(pdf_path), "pages": 1, "sha256": real_sha}
                    ]
                }),
                encoding="utf-8",
            )
            _, verified, _ = verify_and_load_corpus_manifest(manifest_path, "dev")
            self.assertTrue(verified["sample"]["verified"])

            # 2. Wrong SHA fails
            manifest_path.write_text(
                json.dumps({
                    "documents": [
                        {"document_id": "sample", "split": "dev", "path": str(pdf_path), "pages": 1, "sha256": "0" * 64}
                    ]
                }),
                encoding="utf-8",
            )
            with self.assertRaises(CorpusVerificationError):
                verify_and_load_corpus_manifest(manifest_path, "dev")

            # 3. Wrong page count fails
            manifest_path.write_text(
                json.dumps({
                    "documents": [
                        {"document_id": "sample", "split": "dev", "path": str(pdf_path), "pages": 99, "sha256": real_sha}
                    ]
                }),
                encoding="utf-8",
            )
            with self.assertRaises(CorpusVerificationError):
                verify_and_load_corpus_manifest(manifest_path, "dev")

            # 4. Missing PDF fails
            pdf_path.unlink()
            with self.assertRaises(CorpusVerificationError):
                verify_and_load_corpus_manifest(manifest_path, "dev")

    def test_save_report_json_refuses_silent_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "report.json"
            payload = {"dataset": {"split": "dev"}, "git": {"commit_sha": "abc1234"}}
            saved = save_report_json(payload, output_path=out_file)
            self.assertTrue(saved.exists())
            with self.assertRaises(FileExistsError):
                save_report_json(payload, output_path=out_file)


class TestCentralizedReferencesFiltering(unittest.TestCase):
    def _sample_chunks(self):
        return [
            ParsedChunk(
                chunk_id="docA_p2_c1",
                paper_title="Paper A",
                section="Methodology",
                page_number=2,
                text="## Architecture\nSliding window attention reduces quadratic memory complexity.",
            ),
            ParsedChunk(
                chunk_id="docA_p5_c1",
                paper_title="Paper A",
                section="Results & Findings",
                page_number=5,
                is_table=True,
                text="## Table 1\n| Model | Accuracy |\n| Sparse | 91.4 |",
            ),
            ParsedChunk(
                chunk_id="docA_p11_c1",
                paper_title="Paper A",
                section="References",
                page_number=11,
                text="[1] Zaphod et al., Hyperbolic Quasar Transformer Calibration, 2020.",
            ),
            ParsedChunk(
                chunk_id="docA_p13_c1",
                paper_title="Paper A",
                section="Appendix",
                page_number=13,
                text="## D Implementation Details\nAppendix hyperparameter ablation achieved 92.1% F1.",
            ),
        ]

    def test_references_excluded_by_default_and_retained_when_disabled(self):
        chunks = self._sample_chunks()
        original_snapshot = [(id(c), c.chunk_id, c.section, c.text) for c in chunks]

        default_ret = HybridChunkRetriever(chunks)
        self.assertTrue(default_ret.exclude_references)
        self.assertEqual(default_ret.total_parsed_chunks, 4)
        self.assertEqual(default_ret.indexed_chunks, 3)
        self.assertEqual(default_ret.excluded_references_chunks, 1)
        self.assertNotIn("References", {c.section for c in default_ret.chunks})
        self.assertIn("Appendix", {c.section for c in default_ret.chunks})
        self.assertTrue(any(c.is_table for c in default_ret.chunks))

        # Query matching only References chunk produces zero hits by default
        hits_default = default_ret.retrieve("Hyperbolic Quasar Transformer Calibration", top_k=6)
        self.assertEqual(hits_default, [])

        # Appendix & table chunks remain retrievable
        hits_appendix = default_ret.retrieve("Appendix hyperparameter ablation F1", top_k=6)
        self.assertTrue(any(h[0].chunk_id == "docA_p13_c1" for h in hits_appendix))
        hits_table = default_ret.retrieve("Sparse Model Accuracy 91.4", top_k=6)
        self.assertTrue(any(h[0].chunk_id == "docA_p5_c1" for h in hits_table))

        # exclude_references=False retains References for controlled ablation
        unfiltered_ret = HybridChunkRetriever(chunks, exclude_references=False)
        self.assertFalse(unfiltered_ret.exclude_references)
        self.assertEqual(unfiltered_ret.total_parsed_chunks, 4)
        self.assertEqual(unfiltered_ret.indexed_chunks, 4)
        self.assertEqual(unfiltered_ret.excluded_references_chunks, 0)
        hits_unfiltered = unfiltered_ret.retrieve("Hyperbolic Quasar Transformer Calibration", top_k=6)
        self.assertTrue(hits_unfiltered)
        self.assertEqual(hits_unfiltered[0][0].section, "References")

        # Input chunks collection is never mutated and object identities are preserved
        self.assertEqual([(id(c), c.chunk_id, c.section, c.text) for c in chunks], original_snapshot)
        self.assertIs(hits_appendix[0][0], chunks[3])

    def test_references_only_corpus_safe_empty_retrieval(self):
        refs_only = [
            ParsedChunk(
                chunk_id="ref_p10_c1",
                paper_title="Paper R",
                section="References",
                page_number=10,
                text="[1] Smith et al. Attention paper.",
            )
        ]
        retriever = HybridChunkRetriever(refs_only)
        self.assertEqual(retriever.total_parsed_chunks, 1)
        self.assertEqual(retriever.indexed_chunks, 0)
        self.assertEqual(retriever.excluded_references_chunks, 1)
        self.assertEqual(retriever.retrieve("Attention paper", top_k=6), [])

    def test_production_skill_and_evaluator_filtering_parity(self):
        chunks = self._sample_chunks()
        skill = ResearchQuerySkill()
        skill.client = None
        ans = skill.answer_question_structured(
            "What happened in Hyperbolic Quasar Transformer Calibration?",
            paper_analyses=[],
            chunks=chunks,
            top_k=6,
        )
        # Since References is filtered out by default inside HybridChunkRetriever,
        # ResearchQuerySkill must abstain rather than citing References.
        self.assertTrue(ans.abstained)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf_path = root / "docA.pdf"
            doc = pymupdf.open()
            for i in range(13):
                p = doc.new_page()
                p.insert_text((72, 72), f"Dummy page {i + 1}")
            doc.save(str(pdf_path))
            doc.close()

            sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "documents": [
                            {
                                "document_id": "docA",
                                "split": "dev",
                                "path": str(pdf_path),
                                "pages": 13,
                                "sha256": sha,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            dataset_path = root / "dataset.json"
            dataset_path.write_text(
                json.dumps(
                    {
                        "dataset_version": "test-v1",
                        "split": "dev",
                        "corpus_manifest": str(manifest_path),
                        "questions": [
                            {
                                "question_id": "q_ref",
                                "question": "What happened in Hyperbolic Quasar Transformer Calibration?",
                                "category": "direct_factual",
                                "answerable": True,
                                "unanswerable_type": None,
                                "expected_answer": "Reported on p.11.",
                                "gold_evidence": [
                                    _make_ev("ev_ref", "fg_ref", "docA", 11, ["Hyperbolic Quasar"])
                                ],
                                "absence_verification": None,
                                "annotation_notes": [],
                            },
                            {
                                "question_id": "q_app",
                                "question": "What F1 did the appendix ablation achieve?",
                                "category": "direct_factual",
                                "answerable": True,
                                "unanswerable_type": None,
                                "expected_answer": "92.1% F1.",
                                "gold_evidence": [
                                    _make_ev("ev_app", "fg_app", "docA", 13, ["92.1% F1"])
                                ],
                                "absence_verification": None,
                                "annotation_notes": [],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            synthetic_doc = ParsedDocument(
                paper_title="Paper A",
                page_count=13,
                chunks=chunks,
            )

            from unittest import mock

            with mock.patch("eval.retrieval_benchmark.parse_pdf_to_chunks", return_value=synthetic_doc):
                report = run_retrieval_evaluation(
                    split="dev",
                    dataset_path=dataset_path,
                    manifest_path=manifest_path,
                    top_k_values=(6,),
                )

            rcfg = report["retrieval_config"]
            self.assertTrue(rcfg["exclude_references"])
            self.assertEqual(rcfg["total_parsed_chunks"], 4)
            self.assertEqual(rcfg["indexed_chunks"], 3)
            self.assertEqual(rcfg["excluded_references_chunks"], 1)
            self.assertEqual(report["corpus_hashes"]["docA"]["chunks"], 4)
            self.assertEqual(report["corpus_hashes"]["docA"]["indexed_chunks"], 3)
            self.assertEqual(report["corpus_hashes"]["docA"]["excluded_references_chunks"], 1)

            # Parser availability has both ev_ref and ev_app; filtered ceiling flags ev_ref removed
            self.assertEqual(report["parser_evidence_ceiling"]["required_evidence_available"], 2)
            self.assertEqual(report["filtered_corpus_evidence_ceiling"]["required_evidence_available"], 1)
            self.assertEqual(len(report["removed_by_filter_evidence"]), 1)
            self.assertEqual(report["removed_by_filter_evidence"][0]["evidence_id"], "ev_ref")

            # Verify sidecar identity resolution works on returned hits
            _, verified, _ = verify_and_load_corpus_manifest(manifest_path, "dev")
            all_chunks, sidecar, ret, _ = build_corpus_index(
                verified,
                parser_fn=lambda *a, **kw: synthetic_doc,
                exclude_references=True,
            )
            self.assertEqual(len(all_chunks), 4)
            self.assertEqual(len(ret.chunks), 3)
            hits = ret.retrieve("appendix ablation F1", top_k=6)
            meta = resolve_hit_meta(hits[0][0], sidecar)
            self.assertEqual(meta.document_id, "docA")
            self.assertEqual(meta.pdf_page, 13)
            self.assertEqual(meta.section, "Appendix")


class TestDenseEvaluatorExtension(unittest.TestCase):
    def test_dense_selection_query_instruction_modes_denominators_and_cli_validation(self):
        from utils.embedding_cache import PassageEmbeddingCache
        from utils.embedding_windows import WindowConfig
        from utils.embeddings import BaseTextEmbedder, EmbeddingModelConfig
        import numpy as np

        class _SyntheticMockEmbedder(BaseTextEmbedder):
            def __init__(self):
                self._cfg = EmbeddingModelConfig(
                    model_name="mock-dense",
                    hf_repo="mock/dense",
                    revision="mock-rev",
                    model_file="mock.onnx",
                    precision="fp32",
                    embedding_dim=4,
                    max_tokens=64,
                    query_instruction="QPREFIX: ",
                    use_query_instruction=True,
                    cache_dir=Path("/tmp/mock-eval-cache"),
                )
                self.query_inputs = []

            @property
            def config(self):
                return self._cfg

            def count_tokens(self, text: str, *, is_query: bool = False, use_query_instruction=None) -> int:
                return len(text.split()) + 2 + (2 if is_query else 0)

            def _unit(self, arr):
                v = np.asarray(arr, dtype=np.float32)
                return (v / np.linalg.norm(v)).astype(np.float32)

            def embed_query(self, text: str, *, use_query_instruction=None) -> np.ndarray:
                apply_p = self._cfg.use_query_instruction if use_query_instruction is None else bool(use_query_instruction)
                prep = f"{self._cfg.query_instruction}{text.strip()}" if apply_p else text.strip()
                self.query_inputs.append(prep)
                if "QPREFIX:" in prep:
                    return self._unit([1.0, 0.0, 0.0, 0.0])
                return self._unit([0.0, 1.0, 0.0, 0.0])

            def embed_passages(self, texts, batch_size=None) -> np.ndarray:
                rows = []
                for t in texts:
                    if "alpha" in t.lower():
                        rows.append(self._unit([1.0, 0.2, 0.0, 0.0]))
                    else:
                        rows.append(self._unit([0.2, 1.0, 0.0, 0.0]))
                return np.stack(rows, axis=0) if rows else np.empty((0, 4), dtype=np.float32)

            def get_metadata(self):
                return {"model_name": self._cfg.model_name}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf_path = root / "doc1.pdf"
            doc = pymupdf.open()
            for i in range(2):
                p = doc.new_page()
                p.insert_text((72, 72), f"Page {i + 1}")
            doc.save(str(pdf_path))
            doc.close()

            sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({
                    "documents": [
                        {"document_id": "doc1", "split": "dev", "path": str(pdf_path), "pages": 2, "sha256": sha}
                    ]
                }),
                encoding="utf-8",
            )
            dataset_path = root / "dataset.json"
            dataset_path.write_text(
                json.dumps({
                    "dataset_version": "dense-test-v1",
                    "split": "dev",
                    "corpus_manifest": str(manifest_path),
                    "questions": [
                        {
                            "question_id": "q1",
                            "question": "What does alpha show?",
                            "category": "direct_factual",
                            "answerable": True,
                            "unanswerable_type": None,
                            "expected_answer": "Alpha score 99.1.",
                            "gold_evidence": [_make_ev("ev1", "fg1", "doc1", 1, ["alpha 99.1"])],
                            "absence_verification": None,
                            "annotation_notes": [],
                        },
                        {
                            "question_id": "u1",
                            "question": "Unrelated cheese recipe?",
                            "category": "unanswerable",
                            "answerable": False,
                            "unanswerable_type": "off_topic",
                            "expected_answer": "Not found.",
                            "gold_evidence": [],
                            "absence_verification": "Not present.",
                            "annotation_notes": [],
                        },
                    ],
                }),
                encoding="utf-8",
            )
            chunks = [
                ParsedChunk(chunk_id="doc1_p1_c1", paper_title="Doc 1", section="Results & Findings", page_number=1, text="First window alpha 99.1 result."),
                ParsedChunk(chunk_id="doc1_p2_c1", paper_title="Doc 1", section="Methodology", page_number=2, text="Second window beta method."),
            ]
            synthetic_doc = ParsedDocument(paper_title="Doc 1", page_count=2, chunks=chunks)

            # 1. Default lexical stays backwards compatible
            lex_report = run_retrieval_evaluation(
                split="dev",
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                top_k_values=(6, 10),
                parser_fn=lambda *a, **kw: synthetic_doc,
            )
            self.assertEqual(lex_report["retrieval_config"]["retriever_type"], "lexical")
            self.assertEqual(lex_report["retrieval_config"]["retriever_class"], "HybridChunkRetriever")
            self.assertIn("git_dirty", lex_report["git"])
            self.assertIn("modified_files", lex_report["git"])
            self.assertIn("commit_sha_note", lex_report["git"])

            # 2. Dense prefixed vs unprefixed parent-level metrics & denominators preserved
            emb = _SyntheticMockEmbedder()
            wcfg = WindowConfig(direct_max_content_tokens=40, target_window_content_tokens=40, overlap_content_tokens=4)
            cache = PassageEmbeddingCache(root / "emb_cache", enabled=True)

            rep_pref = run_retrieval_evaluation(
                split="dev",
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                top_k_values=(6, 10),
                retriever_type="dense",
                dense_query_instruction="enabled",
                dense_embedder=emb,
                dense_window_config=wcfg,
                dense_cache=cache,
                parser_fn=lambda *a, **kw: synthetic_doc,
            )
            self.assertEqual(rep_pref["retrieval_config"]["retriever_type"], "dense")
            self.assertTrue(rep_pref["retrieval_config"]["use_query_instruction_effective"])
            self.assertEqual(rep_pref["aggregate_metrics"]["@6"]["question_count"], 1)
            self.assertEqual(rep_pref["parser_evidence_ceiling"]["answerable_questions"], 1)
            self.assertEqual(rep_pref["aggregate_metrics"]["@6"]["strict_evidence_anchor_recall_macro"], 1.0)
            self.assertTrue(rep_pref["invariants"]["top6_equals_top10_prefix_all"])
            self.assertTrue(rep_pref["timing_ms"]["dense_component_breakdown"]["diagnostics_parity_verified"])
            self.assertIn("dense_winning_windows", rep_pref["per_question"][0])
            self.assertEqual(rep_pref["per_question"][0]["dense_winning_windows"][0]["chunk_id"], "doc1_p1_c1")

            rep_unpref = run_retrieval_evaluation(
                split="dev",
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                top_k_values=(6, 10),
                retriever_type="dense",
                dense_query_instruction="disabled",
                dense_embedder=emb,
                dense_window_config=wcfg,
                dense_cache=cache,
                parser_fn=lambda *a, **kw: synthetic_doc,
            )
            self.assertFalse(rep_unpref["retrieval_config"]["use_query_instruction_effective"])
            # Unprefixed flips rank 1 toward "beta" doc1_p2_c1, halving MRR@6 (1.0 -> 0.5)
            self.assertEqual(rep_unpref["per_question"][0]["dense_winning_windows"][0]["chunk_id"], "doc1_p2_c1")
            self.assertAlmostEqual(rep_unpref["aggregate_metrics"]["@6"]["strict_evidence_mrr"], 0.5, places=6)
            # Second run reused cached passages cleanly
            self.assertEqual(rep_unpref["retrieval_config"]["dense_stats"]["cache_stats"]["hits"], 2)
            self.assertEqual(rep_unpref["retrieval_config"]["dense_stats"]["cache_stats"]["inference_calls"], 0)

            # Auto filename slugs distinguish configurations without touching ~/.cache/papertrail-ai
            from unittest import mock

            out_dir = root / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            with mock.patch("eval.retrieval_benchmark._default_external_artifact_dir", return_value=out_dir):
                p_lex = save_report_json(lex_report)
                p_pref = save_report_json(rep_pref)
                p_unpref = save_report_json(rep_unpref)
            self.assertTrue(p_lex.name.endswith("_lexical.json"))
            self.assertTrue(p_pref.name.endswith("_dense_prefixed.json"))
            self.assertTrue(p_unpref.name.endswith("_dense_unprefixed.json"))

            # Invalid configurations rejected explicitly
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="bad")
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="lexical", dense_query_instruction="enabled")
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "bad"])
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "lexical", "--dense-query-instruction", "enabled"])


class TestHybridEvaluatorExtension(unittest.TestCase):
    def test_hybrid_selection_weights_h0_zero_dense_and_candidate_pool_diagnostics(self):
        import numpy as np
        from utils.embedding_cache import PassageEmbeddingCache
        from utils.embedding_windows import WindowConfig
        from utils.embeddings import BaseTextEmbedder, EmbeddingModelConfig

        class _HybridMockEmbedder(BaseTextEmbedder):
            def __init__(self):
                self._cfg = EmbeddingModelConfig(
                    model_name="mock-bge",
                    hf_repo="mock/bge",
                    revision="rev-hyb",
                    model_file="m.onnx",
                    precision="fp32",
                    embedding_dim=4,
                    max_tokens=64,
                    query_instruction="PREF: ",
                    use_query_instruction=True,
                    cache_dir=Path("/tmp/mock-hyb"),
                )
                self.model_init_calls = 0

            @property
            def config(self):
                return self._cfg

            def count_tokens(self, text: str, *, is_query: bool = False, use_query_instruction=None) -> int:
                return len(text.split()) + 2 + (2 if is_query else 0)

            def _unit(self, arr):
                v = np.asarray(arr, dtype=np.float32)
                return (v / np.linalg.norm(v)).astype(np.float32)

            def embed_query(self, text: str, *, use_query_instruction=None) -> np.ndarray:
                self.model_init_calls += 1
                return self._unit([1.0, 0.0, 0.0, 0.0])

            def embed_passages(self, texts, batch_size=None) -> np.ndarray:
                self.model_init_calls += 1
                out = []
                for t in texts:
                    if "semantic paraphrase target" in t.lower():
                        out.append(self._unit([1.0, 0.0, 0.0, 0.0]))
                    else:
                        out.append(self._unit([0.1, 1.0, 0.0, 0.0]))
                return np.stack(out, axis=0) if out else np.empty((0, 4), dtype=np.float32)

            def get_metadata(self):
                return {"model_name": self._cfg.model_name, "model_initialized": self.model_init_calls > 0}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf_path = root / "docH.pdf"
            doc = pymupdf.open()
            for i in range(4):
                p = doc.new_page()
                p.insert_text((72, 72), f"Page {i + 1}")
            doc.save(str(pdf_path))
            doc.close()

            sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({
                    "documents": [
                        {"document_id": "docH", "split": "dev", "path": str(pdf_path), "pages": 4, "sha256": sha}
                    ]
                }),
                encoding="utf-8",
            )
            dataset_path = root / "dataset.json"
            dataset_path.write_text(
                json.dumps({
                    "dataset_version": "hyb-test-v1",
                    "split": "dev",
                    "corpus_manifest": str(manifest_path),
                    "questions": [
                        {
                            "question_id": "qh1",
                            "question": "lexical match keyword?",
                            "category": "semantic_paraphrase",
                            "answerable": True,
                            "unanswerable_type": None,
                            "expected_answer": "Paraphrase + keyword.",
                            "gold_evidence": [
                                _make_ev("ev_sem", "fg_sem", "docH", 2, ["anchor_sem_99"]),
                                _make_ev("ev_lex", "fg_lex", "docH", 1, ["lexical match keyword"]),
                            ],
                            "absence_verification": None,
                            "annotation_notes": [],
                        },
                        {
                            "question_id": "uh1",
                            "question": "unrelated topic?",
                            "category": "unanswerable",
                            "answerable": False,
                            "unanswerable_type": "off_topic",
                            "expected_answer": "Not found.",
                            "gold_evidence": [],
                            "absence_verification": "None.",
                            "annotation_notes": [],
                        },
                    ],
                }),
                encoding="utf-8",
            )
            chunks = [
                ParsedChunk(chunk_id="c1", paper_title="Doc H", section="Results & Findings", page_number=1, text="lexical match keyword exact text"),
                ParsedChunk(chunk_id="c2", paper_title="Doc H", section="Discussion", page_number=2, text="semantic paraphrase target anchor_sem_99"),
                ParsedChunk(chunk_id="c3", paper_title="Doc H", section="Methodology", page_number=3, text="unrelated lexical filler keyword"),
            ]
            synth_doc = ParsedDocument(paper_title="Doc H", page_count=4, chunks=chunks)
            wcfg = WindowConfig(direct_max_content_tokens=40, target_window_content_tokens=40, overlap_content_tokens=4)
            cache = PassageEmbeddingCache(root / "cache", enabled=True)

            # 1. H0 (dense_weight=0.0): must keep neural model completely uninitialized
            emb_h0 = _HybridMockEmbedder()
            rep_h0 = run_retrieval_evaluation(
                split="dev",
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                retriever_type="hybrid",
                bm25_weight=1.0,
                tfidf_weight=1.0,
                dense_weight=0.0,
                candidate_depth=3,
                dense_embedder=emb_h0,
                dense_window_config=wcfg,
                dense_cache=cache,
                parser_fn=lambda *a, **kw: synth_doc,
            )
            self.assertEqual(emb_h0.model_init_calls, 0)
            self.assertFalse(rep_h0["retrieval_config"]["hybrid_stats"]["dense_active"])
            self.assertIsNone(rep_h0["retrieval_config"]["hybrid_stats"]["dense_stats"])
            # Candidate pool for H0 saw only c1 & c3 (lexical matches), missed semantic c2
            pool_h0 = rep_h0["candidate_pool_diagnostics"]
            self.assertEqual(pool_h0["answerable_pool_evidence_availability"]["strict_req_ev_in_pool"], 1)
            self.assertEqual(pool_h0["per_question_pool"][0]["dense_count"], 0)
            self.assertEqual(pool_h0["evidence_funnel_by_k"]["@1"]["missing_from_pool"], 1)

            # 2. H1 (d=1.0) vs H2 (d=2.0): identical candidate pool union, dense recovers c2 uniquely!
            emb_h1 = _HybridMockEmbedder()
            rep_h1 = run_retrieval_evaluation(
                split="dev",
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                retriever_type="hybrid",
                bm25_weight=1.0,
                tfidf_weight=1.0,
                dense_weight=1.0,
                candidate_depth=3,
                dense_embedder=emb_h1,
                dense_window_config=wcfg,
                dense_cache=cache,
                parser_fn=lambda *a, **kw: synth_doc,
            )
            rep_h2 = run_retrieval_evaluation(
                split="dev",
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                retriever_type="hybrid",
                bm25_weight=1.0,
                tfidf_weight=1.0,
                dense_weight=2.0,
                candidate_depth=3,
                dense_embedder=_HybridMockEmbedder(),
                dense_window_config=wcfg,
                dense_cache=cache,
                parser_fn=lambda *a, **kw: synth_doc,
            )
            self.assertEqual(
                rep_h1["candidate_pool_diagnostics"]["corpus_union_signature_sha256"],
                rep_h2["candidate_pool_diagnostics"]["corpus_union_signature_sha256"],
            )
            self.assertEqual(rep_h1["candidate_pool_diagnostics"]["answerable_pool_evidence_availability"]["strict_req_ev_in_pool"], 2)
            # At k=2, ev_sem enters top-2 under H2 (2*1/61 > lex c3 rank 2); check funnel & parity
            self.assertTrue(rep_h1["timing_ms"]["hybrid_component_breakdown"]["diagnostics_parity_verified"])
            self.assertIn("hybrid_diagnostics", rep_h1["per_question"][0])
            self.assertAlmostEqual(rep_h2["retrieval_config"]["signal_mass_share"]["dense_share"], 0.5, places=6)

            # Artifact filenames include exact weight slugs
            from unittest import mock

            out_dir = root / "out_h"
            out_dir.mkdir(parents=True, exist_ok=True)
            with mock.patch("eval.retrieval_benchmark._default_external_artifact_dir", return_value=out_dir):
                p_h0 = save_report_json(rep_h0)
                p_h2 = save_report_json(rep_h2)
            self.assertTrue(p_h0.name.endswith("_hybrid_b1_t1_d0.json"))
            self.assertTrue(p_h2.name.endswith("_hybrid_b1_t1_d2.json"))

            # Invalid CLI & API configurations rejected
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="hybrid", bm25_weight=-1.0)
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="hybrid", bm25_weight=0.0, tfidf_weight=0.0, dense_weight=0.0)
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="hybrid", top_k_values=(6, 10), candidate_depth=5)
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "lexical", "--bm25-weight", "1.0"])
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "dense", "--candidate-depth", "20"])


class TestRerankedEvaluatorExtension(unittest.TestCase):
    def test_reranked_evaluator_pool_parity_parent_metrics_sha_flags_and_cli(self):
        import numpy as np
        from unittest import mock
        from utils.embedding_cache import PassageEmbeddingCache
        from utils.embedding_windows import WindowConfig
        from utils.embeddings import BaseTextEmbedder, EmbeddingModelConfig
        from utils.reranker import (
            BaseCrossEncoder,
            CrossEncoderModelConfig,
            CrossEncoderValidationError,
        )

        class _RerankMockEmbedder(BaseTextEmbedder):
            def __init__(self):
                self._cfg = EmbeddingModelConfig(
                    model_name="mock-bge",
                    hf_repo="mock/bge",
                    revision="rev-rer",
                    model_file="m.onnx",
                    precision="fp32",
                    embedding_dim=4,
                    max_tokens=64,
                    query_instruction="PREF: ",
                    use_query_instruction=True,
                    cache_dir=Path("/tmp/mock-rer"),
                )

            @property
            def config(self):
                return self._cfg

            def count_tokens(self, text: str, *, is_query: bool = False, use_query_instruction=None) -> int:
                return len(text.split()) + 2 + (2 if is_query else 0)

            def _unit(self, arr):
                v = np.asarray(arr, dtype=np.float32)
                return (v / np.linalg.norm(v)).astype(np.float32)

            def embed_query(self, text: str, *, use_query_instruction=None) -> np.ndarray:
                return self._unit([1.0, 0.0, 0.0, 0.0])

            def embed_passages(self, texts, batch_size=None) -> np.ndarray:
                rows = []
                for t in texts:
                    if "decoy passage" in t.lower():
                        rows.append(self._unit([1.0, 0.0, 0.0, 0.0]))
                    else:
                        rows.append(self._unit([0.2, 1.0, 0.0, 0.0]))
                return np.stack(rows, axis=0) if rows else np.empty((0, 4), dtype=np.float32)

            def get_metadata(self):
                return {"model_name": self._cfg.model_name, "model_initialized": True}

        class _MockCrossEncoder(BaseCrossEncoder):
            def __init__(self, expected_logit_for_gold=3.5):
                self._cfg = CrossEncoderModelConfig(
                    model_name="Xenova/ms-marco-MiniLM-L-6-v2",
                    hf_repo="Xenova/ms-marco-MiniLM-L-6-v2",
                    revision="mock-rev",
                    model_file="onnx/model.onnx",
                    precision="fp32",
                    max_tokens=64,
                    default_batch_size=8,
                )
                self._gold_score = expected_logit_for_gold

            @property
            def config(self):
                return self._cfg

            def count_pair_tokens(self, query: str, passage: str) -> int:
                return len(query.split()) + len(passage.split()) + 3

            def score_pairs(self, pairs, *, batch_size=None):
                out = []
                for _, p in pairs:
                    if "target scientific confirmation" in p.lower():
                        out.append(self._gold_score)
                    else:
                        out.append(-2.0)
                return out

            def get_metadata(self):
                return {"model_name": self._cfg.model_name, "model_initialized": True}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf_path = root / "docR.pdf"
            doc = pymupdf.open()
            for i in range(4):
                p = doc.new_page()
                p.insert_text((72, 72), f"Page {i + 1}")
            doc.save(pdf_path)
            doc.close()

            sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({
                    "documents": [
                        {"document_id": "doc_r", "split": "dev", "path": str(pdf_path), "pages": 4, "sha256": sha}
                    ]
                }),
                encoding="utf-8",
            )
            # Decoy sweeps Stage-1 BM25, TF-IDF, and Dense ranks (#1 in H3), while c_gold holds
            # paraphrased target in window 1 and is lifted to rank #1 ONLY by Stage-2 cross-encoder!
            c_decoy = ParsedChunk(chunk_id="c_dec", paper_title="Synth R", section="Methodology", page_number=1, text="decoy passage find target evidence concept " * 2)
            c_gold = ParsedChunk(chunk_id="c_gld", paper_title="Synth R", section="Methodology", page_number=2, text=("filler context find evidence sentence. " * 4) + "target scientific confirmation here.")
            c_extra = ParsedChunk(chunk_id="c_ext", paper_title="Synth R", section="Methodology", page_number=3, text="supplementary note on architecture concept")
            synth_doc = ParsedDocument(
                paper_title="Synth R",
                page_count=4,
                chunks=[c_decoy, c_gold, c_extra],
            )

            dataset = {
                "dataset_version": "1.0.0-test",
                "split": "dev",
                "corpus_manifest": str(manifest_path),
                "questions": [
                    {
                        "question_id": "q_r1",
                        "question": "Find target evidence concept",
                        "category": "semantic_paraphrase",
                        "answerable": True,
                        "unanswerable_type": None,
                        "expected_answer": "ans",
                        "gold_evidence": [
                            _make_ev("ev_r1", "fg1", "doc_r", 2, ["target scientific confirmation"])
                        ],
                        "absence_verification": None,
                        "annotation_notes": [],
                    },
                    {
                        "question_id": "q_r2",
                        "question": "Unrelated topic query",
                        "category": "unanswerable",
                        "unanswerable_type": "off_topic",
                        "answerable": False,
                        "expected_answer": "abstain",
                        "gold_evidence": [],
                        "absence_verification": "checked",
                        "annotation_notes": [],
                    },
                ],
            }
            dataset_path = root / "ds_r.json"
            dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

            wcfg = WindowConfig(direct_max_content_tokens=16, target_window_content_tokens=14, overlap_content_tokens=2)
            cache = PassageEmbeddingCache(root / "cache_r", enabled=True)

            rep_h3 = run_retrieval_evaluation(
                split="dev",
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                retriever_type="hybrid",
                bm25_weight=1.0,
                tfidf_weight=1.0,
                dense_weight=3.0,
                candidate_depth=3,
                dense_embedder=_RerankMockEmbedder(),
                dense_window_config=wcfg,
                dense_cache=cache,
                parser_fn=lambda *a, **kw: synth_doc,
            )
            rep_rer = run_retrieval_evaluation(
                split="dev",
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                retriever_type="reranked",
                bm25_weight=1.0,
                tfidf_weight=1.0,
                dense_weight=3.0,
                candidate_depth=3,
                rerank_batch_size=8,
                dense_embedder=_RerankMockEmbedder(),
                dense_window_config=wcfg,
                dense_cache=cache,
                cross_encoder=_MockCrossEncoder(),
                parser_fn=lambda *a, **kw: synth_doc,
            )

            # Candidate-pool signature matches Stage-1 H3 identically
            self.assertEqual(
                rep_rer["candidate_pool_diagnostics"]["corpus_union_signature_sha256"],
                rep_h3["candidate_pool_diagnostics"]["corpus_union_signature_sha256"],
            )
            # Reranked lifts c_gold to rank #1 (vs H3 decoy rank #1)
            self.assertEqual(rep_h3["aggregate_metrics"]["@1"]["strict_evidence_anchor_recall_macro"], 0.0)
            self.assertEqual(rep_rer["aggregate_metrics"]["@1"]["strict_evidence_anchor_recall_macro"], 1.0)
            self.assertEqual(rep_rer["per_question"][0]["rerank_diagnostics"][0]["chunk_id"], "c_gld")
            self.assertIn("rerank_substage_breakdown", rep_rer["timing_ms"])
            self.assertIn("rerank_diagnostics_summary", rep_rer["timing_ms"])
            rs = rep_rer["timing_ms"]["rerank_diagnostics_summary"]
            self.assertTrue(rs["diagnostics_parity_verified"])
            self.assertTrue(rs["unique_parents_verified"])
            self.assertEqual(rs["oversized_pairs_total"], 0)
            self.assertEqual(rs["window_level_evidence_diagnostics"]["broken_by_adaptive_window_split"], 0)

            out_dir = root / "out_rer"
            out_dir.mkdir(parents=True, exist_ok=True)
            with mock.patch("eval.retrieval_benchmark._default_external_artifact_dir", return_value=out_dir):
                p_rer = save_report_json(rep_rer)
            self.assertTrue(p_rer.name.endswith("_reranked_b1_t1_d3_bs8.json"))

            # Verify CLI builds FastEmbedCrossEncoder and passes expected SHA-256 verification parameters
            with mock.patch("utils.reranker.FastEmbedCrossEncoder") as mock_ce_cls:
                mock_ce_cls.side_effect = CrossEncoderValidationError("sha mismatch verified")
                with self.assertRaises(CrossEncoderValidationError):
                    run_retrieval_evaluation(
                        split="dev",
                        dataset_path=dataset_path,
                        manifest_path=manifest_path,
                        top_k_values=(1, 2),
                        retriever_type="reranked",
                        rerank_model="Xenova/ms-marco-MiniLM-L-6-v2",
                        rerank_batch_size=8,
                        rerank_expected_model_sha256="deadbeef",
                        rerank_expected_tokenizer_sha256="cafebabe",
                        dense_embedder=_RerankMockEmbedder(),
                        dense_window_config=wcfg,
                        dense_cache=cache,
                        parser_fn=lambda *a, **kw: synth_doc,
                    )
                mock_ce_cls.assert_called_once()
                passed_kw = mock_ce_cls.call_args.kwargs
                self.assertEqual(passed_kw["expected_model_sha256"], "deadbeef")
                self.assertEqual(passed_kw["expected_tokenizer_sha256"], "cafebabe")
                self.assertEqual(passed_kw["default_batch_size"], 8)

            # Invalid CLI & API configurations rejected
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="hybrid", rerank_batch_size=8)
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="reranked", rerank_batch_size=0)
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "hybrid", "--rerank-batch-size", "8"])
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "lexical", "--rerank-expected-model-sha256", "abc"])

    def test_reranked_with_evidence_selector_and_shared_pool_parity(self) -> None:
        from unittest import mock
        import numpy as np

        from eval.retrieval_benchmark import evaluate_shared_rerank_pool
        from utils.embedding_cache import PassageEmbeddingCache
        from utils.embedding_windows import WindowConfig
        from utils.embeddings import BaseTextEmbedder, EmbeddingModelConfig
        from utils.evidence_selector import EvidenceSelectorConfig
        from utils.reranker import BaseCrossEncoder, CrossEncoderModelConfig

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "alpha.pdf"
            p2 = root / "beta.pdf"
            for pdf_p, label in ((p1, "Alpha Study"), (p2, "Beta Study")):
                doc = pymupdf.open()
                page = doc.new_page()
                page.insert_text((72, 72), label)
                doc.save(pdf_p)
                doc.close()

            sha1 = hashlib.sha256(p1.read_bytes()).hexdigest()
            sha2 = hashlib.sha256(p2.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({
                    "documents": [
                        {"document_id": "alpha", "split": "dev", "path": str(p1), "pages": 1, "sha256": sha1},
                        {"document_id": "beta", "split": "dev", "path": str(p2), "pages": 1, "sha256": sha2},
                    ]
                }),
                encoding="utf-8",
            )

            a1 = ParsedChunk(chunk_id="a1", paper_title="Alpha: Fast Attention", section="Methodology", page_number=1, text="alpha primary method detail")
            a2 = ParsedChunk(chunk_id="a2", paper_title="Alpha: Fast Attention", section="Methodology", page_number=1, text="alpha duplicate same page detail")
            b1 = ParsedChunk(chunk_id="b1", paper_title="Beta: Sparse Attention", section="Results", page_number=1, text="beta independent method result")
            docs_by_path = {
                str(p1.resolve()): ParsedDocument(paper_title="Alpha: Fast Attention", page_count=1, chunks=[a1, a2]),
                str(p2.resolve()): ParsedDocument(paper_title="Beta: Sparse Attention", page_count=1, chunks=[b1]),
            }

            dataset = {
                "dataset_version": "1.0.0-test",
                "split": "dev",
                "corpus_manifest": str(manifest_path),
                "questions": [
                    {
                        "question_id": "q_mp",
                        "question": "Compare Alpha and Beta attention methods",
                        "category": "cross_paper_comparison",
                        "answerable": True,
                        "unanswerable_type": None,
                        "expected_answer": "ans",
                        "gold_evidence": [
                            _make_ev("ev_a", "fg_a", "alpha", 1, ["alpha primary method detail"]),
                            _make_ev("ev_b", "fg_b", "beta", 1, ["beta independent method result"]),
                        ],
                        "absence_verification": None,
                        "annotation_notes": [],
                    },
                ],
            }
            ds_path = root / "ds_sel.json"
            ds_path.write_text(json.dumps(dataset), encoding="utf-8")

            class _SelEmbedder(BaseTextEmbedder):
                def __init__(self) -> None:
                    self._cfg = EmbeddingModelConfig(
                        model_name="mock-bge",
                        hf_repo="mock/bge",
                        revision="rev-sel",
                        model_file="m.onnx",
                        precision="fp32",
                        embedding_dim=2,
                        max_tokens=64,
                        query_instruction="PREF: ",
                        use_query_instruction=True,
                        cache_dir=root / "cache_emb",
                    )

                @property
                def config(self) -> EmbeddingModelConfig:
                    return self._cfg

                def count_tokens(self, text: str, *, is_query: bool = False, use_query_instruction=None) -> int:
                    return max(1, len(text.split()) + 2 + (2 if is_query else 0))

                def embed_query(self, text: str, *, use_query_instruction=None) -> np.ndarray:
                    return np.array([1.0, 0.0], dtype=np.float32)

                def embed_passages(self, texts, batch_size=None) -> np.ndarray:
                    rows = []
                    for t in texts:
                        if "beta" in t:
                            rows.append(np.array([0.0, 1.0], dtype=np.float32))
                        else:
                            rows.append(np.array([1.0, 0.0], dtype=np.float32))
                    return np.vstack(rows)

                def get_metadata(self):
                    return {"model_name": "mock-bge", "model_initialized": True}

            class _SelCE(BaseCrossEncoder):
                def __init__(self) -> None:
                    self._cfg = CrossEncoderModelConfig(
                        model_name="Xenova/ms-marco-MiniLM-L-6-v2",
                        hf_repo="Xenova/ms-marco-MiniLM-L-6-v2",
                        revision="mock-rev",
                        model_file="onnx/model.onnx",
                        precision="fp32",
                        max_tokens=64,
                        default_batch_size=8,
                    )
                    self.score_calls = 0

                @property
                def config(self) -> CrossEncoderModelConfig:
                    return self._cfg

                def count_pair_tokens(self, query: str, passage: str) -> int:
                    return len(query.split()) + len(passage.split()) + 3

                def score_pairs(self, pairs, *, batch_size=None):
                    self.score_calls += 1
                    mapping = {
                        "alpha primary method detail": 3.0,
                        "alpha duplicate same page detail": 2.65,
                        "beta independent method result": 2.0,
                    }
                    return [mapping[p] for _, p in pairs]

                def get_metadata(self):
                    return {"model_name": "mock-ce", "model_initialized": True}

            wcfg = WindowConfig(direct_max_content_tokens=32, target_window_content_tokens=28, overlap_content_tokens=2)
            cache = PassageEmbeddingCache(root / "cache_sel", enabled=True)
            sel_cfg = EvidenceSelectorConfig(
                lambda_mmr=0.75,
                page_penalty=0.15,
                doc_coverage_bonus=0.25,
                enable_doc_scope_detection=True,
            )

            ce_shared = _SelCE()
            shared_reports = evaluate_shared_rerank_pool(
                configs=[("A_pure", None), ("D_full", sel_cfg)],
                split="dev",
                dataset_path=ds_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                candidate_depth=3,
                dense_embedder=_SelEmbedder(),
                dense_window_config=wcfg,
                dense_cache=cache,
                cross_encoder=ce_shared,
                parser_fn=lambda p, **kw: docs_by_path[str(Path(p).resolve())],
            )
            # Scored pool executed ONLY ONCE across both configs!
            self.assertEqual(ce_shared.score_calls, 1)

            rep_a = shared_reports["A_pure"]
            rep_d_shared = shared_reports["D_full"]
            self.assertEqual(rep_a["aggregate_metrics"]["@2"]["multi_paper_complete_evidence_rate"], 0.0)
            self.assertEqual(rep_d_shared["aggregate_metrics"]["@2"]["multi_paper_complete_evidence_rate"], 1.0)
            self.assertTrue(rep_d_shared["invariants"]["top6_equals_top10_prefix_all"] is None)  # top_k=(1,2)

            rep_d_live = run_retrieval_evaluation(
                split="dev",
                dataset_path=ds_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                retriever_type="reranked",
                bm25_weight=1.0,
                tfidf_weight=1.0,
                dense_weight=3.0,
                candidate_depth=3,
                mmr_lambda=0.75,
                page_redundancy_penalty=0.15,
                doc_coverage_bonus=0.25,
                dense_embedder=_SelEmbedder(),
                dense_window_config=wcfg,
                dense_cache=cache,
                cross_encoder=_SelCE(),
                parser_fn=lambda p, **kw: docs_by_path[str(Path(p).resolve())],
            )
            self.assertEqual(
                rep_d_live["aggregate_metrics"]["@2"]["strict_evidence_anchor_recall_macro"],
                rep_d_shared["aggregate_metrics"]["@2"]["strict_evidence_anchor_recall_macro"],
            )
            self.assertEqual(
                [h["chunk_id"] for h in rep_d_live["per_question"][0]["rerank_diagnostics"]],
                ["a1", "b1"],
            )
            self.assertEqual(
                [h["chunk_id"] for h in rep_d_shared["per_question"][0]["rerank_diagnostics"]],
                ["a1", "b1"],
            )
            # Raw CE logits preserved in primary scores and rerank_score while selection_score differs
            diag_b1 = rep_d_live["per_question"][0]["rerank_diagnostics"][1]
            self.assertAlmostEqual(diag_b1["rerank_score"], 2.0, places=5)
            self.assertEqual(diag_b1["rerank_rank"], 3)
            self.assertEqual(diag_b1["selection_rank"], 2)
            self.assertIsNotNone(diag_b1["selection_score"])
            self.assertAlmostEqual(diag_b1["doc_coverage_bonus"], 0.25, places=5)
            self.assertEqual(rep_d_live["per_question"][0]["doc_scope"]["mode"], "multi_doc")
            self.assertIsNone(rep_a["retrieval_config"]["evidence_selector"])
            self.assertIsNotNone(rep_d_live["retrieval_config"]["evidence_selector"])

            out_dir = root / "out_sel"
            out_dir.mkdir(parents=True, exist_ok=True)
            with mock.patch("eval.retrieval_benchmark._default_external_artifact_dir", return_value=out_dir):
                p_live = save_report_json(rep_d_live)
            self.assertTrue(
                p_live.name.endswith("_reranked_b1_t1_d3_bs8_mmr0p75_pp0p15_dc0p25.json")
            )

            # Invalid CLI & API combinations rejected on non-reranked retrievers
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="hybrid", mmr_lambda=0.75)
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="dense", disable_doc_scope=True)
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "hybrid", "--mmr-lambda", "0.75"])
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "lexical", "--doc-coverage-bonus", "0.25"])
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "hybrid", "--disable-doc-scope"])

    def test_relevance_gate_confusion_matrix_zero_hits_and_shared_pool_parity(self) -> None:
        from unittest import mock
        import numpy as np

        from eval.retrieval_benchmark import (
            compute_gate_confusion_matrix,
            evaluate_shared_rerank_pool,
        )
        from utils.embedding_cache import PassageEmbeddingCache
        from utils.embedding_windows import WindowConfig
        from utils.embeddings import BaseTextEmbedder, EmbeddingModelConfig
        from utils.evidence_selector import EvidenceSelectorConfig
        from utils.relevance_gate import RelevanceGateConfig, RelevanceGateValidationError
        from utils.reranker import BaseCrossEncoder, CrossEncoderModelConfig

        # 1. Confusion matrix unit edge cases:
        # 1a. TP=FP=FN=0 -> P, R, and F1 all undefined (None)
        recs_all_zero = [
            {"answerable": True, "unanswerable_type": None, "by_k": {6: {"empty_hits": False}}},
        ]
        cm_zero = compute_gate_confusion_matrix(recs_all_zero, 6)
        self.assertEqual((cm_zero["tp_unanswerable_rejected"], cm_zero["fp_answerable_rejected"], cm_zero["tn_answerable_retained"], cm_zero["fn_unanswerable_retained"]), (0, 0, 1, 0))
        self.assertIsNone(cm_zero["abstention_precision"])
        self.assertIsNone(cm_zero["abstention_recall"])
        self.assertIsNone(cm_zero["abstention_f1"])
        self.assertTrue(any("abstention_precision" in m for m in cm_zero["undefined_metrics"]))
        self.assertTrue(any("abstention_recall" in m for m in cm_zero["undefined_metrics"]))
        self.assertTrue(any("abstention_f1" in m for m in cm_zero["undefined_metrics"]))

        # 1b. TP=0, FP=0, FN=3 (disabled gate with unanswerables) -> P=None, R=0.0, F1=0.0
        recs_no_pred = [
            {"answerable": True, "unanswerable_type": None, "by_k": {6: {"empty_hits": False}}},
            {"answerable": False, "unanswerable_type": "on_topic_near_miss", "by_k": {6: {"empty_hits": False}}},
            {"answerable": False, "unanswerable_type": "on_topic_near_miss", "by_k": {6: {"empty_hits": False}}},
            {"answerable": False, "unanswerable_type": "off_topic", "by_k": {6: {"empty_hits": False}}},
        ]
        cm0 = compute_gate_confusion_matrix(recs_no_pred, 6)
        self.assertEqual((cm0["tp_unanswerable_rejected"], cm0["fp_answerable_rejected"], cm0["tn_answerable_retained"], cm0["fn_unanswerable_retained"]), (0, 0, 1, 3))
        self.assertIsNone(cm0["abstention_precision"])
        self.assertEqual(cm0["abstention_recall"], 0.0)
        self.assertEqual(cm0["abstention_f1"], 0.0)
        self.assertTrue(any("abstention_precision" in m for m in cm0["undefined_metrics"]))
        self.assertFalse(any("abstention_f1" in m for m in cm0["undefined_metrics"]))
        self.assertEqual(cm0["answerable_retention_rate"], 1.0)
        self.assertEqual(cm0["answerable_false_rejection_rate"], 0.0)

        # 1c. TP=0, FP=1, FN=0 (false rejection with zero unanswerables) -> P=0.0, R=None, F1=0.0
        recs_fp_only = [
            {"answerable": True, "unanswerable_type": None, "by_k": {6: {"empty_hits": True}}},
            {"answerable": True, "unanswerable_type": None, "by_k": {6: {"empty_hits": False}}},
        ]
        cm_fp = compute_gate_confusion_matrix(recs_fp_only, 6)
        self.assertEqual((cm_fp["tp_unanswerable_rejected"], cm_fp["fp_answerable_rejected"], cm_fp["tn_answerable_retained"], cm_fp["fn_unanswerable_retained"]), (0, 1, 1, 0))
        self.assertEqual(cm_fp["abstention_precision"], 0.0)
        self.assertIsNone(cm_fp["abstention_recall"])
        self.assertEqual(cm_fp["abstention_f1"], 0.0)
        self.assertTrue(any("abstention_recall" in m for m in cm_fp["undefined_metrics"]))
        self.assertFalse(any("abstention_f1" in m for m in cm_fp["undefined_metrics"]))

        # Mixed confusion matrix
        recs_mixed = [
            {"answerable": True, "unanswerable_type": None, "by_k": {6: {"empty_hits": False}}},
            {"answerable": True, "unanswerable_type": None, "by_k": {6: {"empty_hits": True}}},
            {"answerable": False, "unanswerable_type": "off_topic", "by_k": {6: {"empty_hits": True}}},
            {"answerable": False, "unanswerable_type": "on_topic_near_miss", "by_k": {6: {"empty_hits": False}}},
        ]
        cmm = compute_gate_confusion_matrix(recs_mixed, 6)
        self.assertEqual((cmm["tp_unanswerable_rejected"], cmm["fp_answerable_rejected"], cmm["tn_answerable_retained"], cmm["fn_unanswerable_retained"]), (1, 1, 1, 1))
        self.assertAlmostEqual(cmm["abstention_precision"], 0.5)
        self.assertAlmostEqual(cmm["abstention_recall"], 0.5)
        self.assertAlmostEqual(cmm["abstention_f1"], 0.5)

        # 2. End-to-end evaluator + shared pool parity + 100% rejection ZeroDivision safety
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "alpha.pdf"
            doc = pymupdf.open()
            doc.new_page().insert_text((72, 72), "Alpha Paper")
            doc.save(p1)
            doc.close()
            sha1 = hashlib.sha256(p1.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({"documents": [{"document_id": "alpha", "split": "dev", "path": str(p1), "pages": 1, "sha256": sha1}]}),
                encoding="utf-8",
            )
            c1 = ParsedChunk(chunk_id="c1", paper_title="Alpha Paper", section="Methodology", page_number=1, text="relevant attention window mechanism")
            c2 = ParsedChunk(chunk_id="c2", paper_title="Alpha Paper", section="Results", page_number=1, text="unrelated distracting passage text")
            parsed_doc = ParsedDocument(paper_title="Alpha Paper", page_count=1, chunks=[c1, c2])

            ds_path = root / "ds_rg.json"
            ds_path.write_text(
                json.dumps({
                    "dataset_version": "1.0.0-test",
                    "split": "dev",
                    "corpus_manifest": str(manifest_path),
                    "questions": [
                        {
                            "question_id": "q_ans",
                            "question": "How does the attention window mechanism work?",
                            "category": "direct_factual",
                            "answerable": True,
                            "unanswerable_type": None,
                            "expected_answer": "ans",
                            "gold_evidence": [_make_ev("ev1", "fg1", "alpha", 1, ["attention window mechanism"])],
                            "absence_verification": None,
                            "annotation_notes": [],
                        },
                        {
                            "question_id": "q_unans",
                            "question": "Unrelated topic query",
                            "category": "unanswerable",
                            "unanswerable_type": "off_topic",
                            "answerable": False,
                            "expected_answer": "abstain",
                            "gold_evidence": [],
                            "absence_verification": "checked",
                            "annotation_notes": [],
                        },
                    ],
                }),
                encoding="utf-8",
            )

            class _RGEmbedder(BaseTextEmbedder):
                def __init__(self) -> None:
                    self._cfg = EmbeddingModelConfig(
                        model_name="mock-bge", hf_repo="m/b", revision="r1",
                        model_file="m.onnx", precision="fp32", embedding_dim=2,
                        max_tokens=64, query_instruction="Q: ", use_query_instruction=True,
                        cache_dir=root / "cemb",
                    )
                @property
                def config(self): return self._cfg
                def count_tokens(self, text: str, *, is_query: bool = False, use_query_instruction=None) -> int:
                    return len(text.split()) + 2
                def embed_query(self, text: str, *, use_query_instruction=None) -> np.ndarray:
                    return np.array([1.0, 0.0], dtype=np.float32)
                def embed_passages(self, texts, batch_size=None) -> np.ndarray:
                    return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))
                def get_metadata(self): return {"model_name": "mock-bge", "model_initialized": True}

            class _RGCE(BaseCrossEncoder):
                def __init__(self) -> None:
                    self._cfg = CrossEncoderModelConfig(
                        model_name="Xenova/ms-marco-MiniLM-L-6-v2",
                        hf_repo="Xenova/ms-marco-MiniLM-L-6-v2",
                        revision="mock-rev", model_file="onnx/model.onnx",
                        precision="fp32", max_tokens=64, default_batch_size=8,
                    )
                    self.score_calls = 0
                @property
                def config(self): return self._cfg
                def count_pair_tokens(self, query: str, passage: str) -> int:
                    return len(query.split()) + len(passage.split()) + 3
                def score_pairs(self, pairs, *, batch_size=None):
                    self.score_calls += 1
                    out = []
                    for q, p in pairs:
                        if "attention" in q and "attention" in p:
                            out.append(2.5)
                        elif "Unrelated" in q:
                            out.append(-4.5)
                        else:
                            out.append(-1.0)
                    return out
                def get_metadata(self): return {"model_name": "Xenova/ms-marco-MiniLM-L-6-v2", "model_initialized": True}

            wcfg = WindowConfig(direct_max_content_tokens=32, target_window_content_tokens=28, overlap_content_tokens=2)
            cache = PassageEmbeddingCache(root / "cache_rg", enabled=True)
            sel_cfg = EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.0, doc_coverage_bonus=0.0)
            ce_shared = _RGCE()

            shared = evaluate_shared_rerank_pool(
                configs=[
                    ("disabled", sel_cfg, None),
                    ("thr_m3", sel_cfg, RelevanceGateConfig(enabled=True, threshold=-3.0)),
                    ("thr_all_reject", sel_cfg, RelevanceGateConfig(enabled=True, threshold=10.0)),
                ],
                split="dev",
                dataset_path=ds_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                candidate_depth=2,
                dense_embedder=_RGEmbedder(),
                dense_window_config=wcfg,
                dense_cache=cache,
                cross_encoder=ce_shared,
                parser_fn=lambda *a, **kw: parsed_doc,
            )
            self.assertEqual(ce_shared.score_calls, 2)  # 1 pass per question across all 3 gate configs

            r_m3_sh = shared["thr_m3"]
            r_all_sh = shared["thr_all_reject"]
            cm_m3 = r_m3_sh["aggregate_metrics"]["@2"]["gate_confusion_matrix"]
            self.assertEqual((cm_m3["tp_unanswerable_rejected"], cm_m3["fp_answerable_rejected"], cm_m3["tn_answerable_retained"], cm_m3["fn_unanswerable_retained"]), (1, 0, 1, 0))
            self.assertEqual(cm_m3["abstention_f1"], 1.0)
            self.assertEqual(r_m3_sh["per_question"][1]["relevance_gate"]["pre_gate_max_raw_logit"], -4.5)
            self.assertEqual(r_m3_sh["per_question"][1]["relevance_gate"]["post_gate_returned_hits"]["@2"], 0)

            # 100% rejection safety: zero returned hits -> zero rates cleanly without ZeroDivisionError, answerable denominator preserved!
            agg_all = r_all_sh["aggregate_metrics"]["@2"]
            self.assertEqual(agg_all["question_count"], 1)
            self.assertEqual(agg_all["strict_evidence_anchor_recall_macro"], 0.0)
            self.assertEqual(agg_all["duplicate_page_rate_over_returned"], 0.0)
            self.assertEqual(agg_all["contamination"]["all_queries"]["parser_tagged_references_rate"], 0.0)
            self.assertEqual(r_all_sh["per_question"][0]["relevance_gate"]["pre_gate_max_raw_logit"], 2.5)

            # Live end-to-end parity & slug check
            r_m3_live = run_retrieval_evaluation(
                split="dev",
                dataset_path=ds_path,
                manifest_path=manifest_path,
                top_k_values=(1, 2),
                retriever_type="reranked",
                bm25_weight=1.0,
                tfidf_weight=1.0,
                dense_weight=3.0,
                candidate_depth=2,
                mmr_lambda=0.75,
                page_redundancy_penalty=0.0,
                doc_coverage_bonus=0.0,
                relevance_threshold=-3.0,
                dense_embedder=_RGEmbedder(),
                dense_window_config=wcfg,
                dense_cache=cache,
                cross_encoder=_RGCE(),
                parser_fn=lambda *a, **kw: parsed_doc,
            )
            self.assertEqual(
                r_m3_live["aggregate_metrics"]["@2"]["gate_confusion_matrix"],
                cm_m3,
            )
            out_dir = root / "out_rg"
            out_dir.mkdir(parents=True, exist_ok=True)
            with mock.patch("eval.retrieval_benchmark._default_external_artifact_dir", return_value=out_dir):
                p_rg = save_report_json(r_m3_live)
            self.assertTrue(p_rg.name.endswith("_mmr0p75_pp0_dc0_rgm3.json"))

            # CLI / API invalid gate flags rejected
            with self.assertRaises(ValueError):
                run_retrieval_evaluation(retriever_type="hybrid", relevance_threshold=-3.0)
            with self.assertRaises(RelevanceGateValidationError):
                run_retrieval_evaluation(retriever_type="reranked", relevance_threshold=float("nan"))
            with self.assertRaises(SystemExit):
                evaluator_main(["--retriever", "lexical", "--relevance-threshold", "-3.0"])


if __name__ == "__main__":
    unittest.main()
