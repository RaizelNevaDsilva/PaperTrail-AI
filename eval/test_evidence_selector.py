"""
Deterministic unit tests for utils/evidence_selector.py and its integration
with RerankedChunkRetriever.

All tests are offline and synthetic, using deterministic NumPy vectors and
injected doubles without loading real ONNX models or touching real datasets.
"""

from pathlib import Path
import sys
import unittest

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVAL_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.dense_retriever import DenseRetrievalHit
from utils.embedding_windows import EmbeddingWindow
from utils.evidence_selector import (
    DocumentProfile,
    DocumentScopeDetector,
    EvidenceSelectorConfig,
    build_parent_similarity_vectors,
    select_diverse_evidence,
)
from utils.hybrid_retriever import LexicalDenseHybridRetriever
from utils.pdf_parser import ParsedChunk
from utils.reranker import (
    BaseCrossEncoder,
    CrossEncoderModelConfig,
    RerankedChunkRetriever,
    RerankRetrievalHit,
)


def _chunk(
    cid: str,
    text: str,
    *,
    paper_title: str = "Paper Alpha: Long Context",
    page: int | None = 1,
    doc_sha: str = "a" * 64,
    is_table: bool = False,
) -> ParsedChunk:
    # ParsedChunk requires integer page_number in Pydantic validation,
    # so missing-page safety is tested via a lightweight chunk wrapper too.
    return ParsedChunk(
        chunk_id=cid,
        paper_title=paper_title,
        section="Results & Findings",
        page_number=1 if page is None else page,
        text=text,
        is_table=is_table,
        doc_sha256=doc_sha,
    )


def _hit(
    chunk: ParsedChunk,
    score: float,
    parent_index: int,
    *,
    best_window_id: str = "w0",
    window_source: str = "prebuilt_bge_reused",
) -> RerankRetrievalHit:
    return RerankRetrievalHit(
        chunk=chunk,
        score=float(score),
        parent_index=parent_index,
        stage1_rrf_rank=parent_index + 1,
        stage1_rrf_score=0.05,
        bm25_rank=parent_index + 1,
        tfidf_rank=parent_index + 1,
        dense_rank=parent_index + 1,
        bm25_rrf=0.01,
        tfidf_rrf=0.01,
        dense_rrf=0.03,
        bm25_score=2.0,
        tfidf_score=0.3,
        dense_score=0.7,
        best_dense_window_id=best_window_id,
        best_dense_window_index=0,
        best_dense_window_text=chunk.text,
        best_dense_window_token_count=20,
        best_rerank_window_id=best_window_id,
        best_rerank_window_index=0,
        best_rerank_window_text=chunk.text,
        best_rerank_pair_token_count=25,
        scored_window_count=1,
        rerank_window_source=window_source,
        rerank_score=float(score),
        rerank_rank=parent_index + 1,
    )


class TestEvidenceSelector(unittest.TestCase):
    def test_mmr_tradeoff_lambda_one_parity_and_negative_cosine_clipping(self):
        c0 = _chunk("c0", "alpha claim", page=2)
        c1 = _chunk("c1", "near-duplicate alpha claim", page=5)
        c2 = _chunk("c2", "complementary beta fact", page=8)
        c3 = _chunk("c3", "orthogonal opposite fact", page=9)

        # Logits span negatives to ensure min-max handles mixed/negative logits cleanly.
        pool = [
            _hit(c0, 2.0, 0),   # norm_rel = 1.0
            _hit(c1, 1.0, 1),   # norm_rel = 0.75, high sim to c0 (0.96)
            _hit(c2, 0.0, 2),   # norm_rel = 0.50, low positive sim to c0 (0.10)
            _hit(c3, -2.0, 3),  # norm_rel = 0.00, NEGATIVE cosine (-0.95) -> clipped to 0.0!
        ]
        vecs = {
            id(c0): np.array([1.0, 0.0, 0.0], dtype=np.float32),
            id(c1): np.array([0.96, 0.28, 0.0], dtype=np.float32),
            id(c2): np.array([0.10, 0.995, 0.0], dtype=np.float32),
            id(c3): np.array([-0.95, 0.0, 0.3122499], dtype=np.float32),
        }

        # lambda=1.0, zero page/doc terms -> exact pure cross-encoder order & raw logits untouched
        sel_lam1, _ = select_diverse_evidence(
            "alpha beta",
            pool,
            top_k=4,
            config=EvidenceSelectorConfig(lambda_mmr=1.0, page_penalty=0.0, doc_coverage_bonus=0.0, enable_doc_scope_detection=False),
            parent_vectors_by_id=vecs,
        )
        self.assertEqual([id(h.chunk) for h in sel_lam1], [id(c0), id(c1), id(c2), id(c3)])
        self.assertEqual([h.rerank_score for h in sel_lam1], [2.0, 1.0, 0.0, -2.0])

        # lambda=0.5: c1 gets 0.5*0.75 - 0.5*0.96 = -0.105 vs c2 gets 0.5*0.50 - 0.5*0.10 = +0.200!
        # c3 has negative cosine (-0.95) clipped to 0.0 -> redundancy_penalty MUST be 0.0 (no bonus!)
        sel_mmr, _ = select_diverse_evidence(
            "alpha beta",
            pool,
            top_k=4,
            config=EvidenceSelectorConfig(lambda_mmr=0.5, page_penalty=0.0, doc_coverage_bonus=0.0, enable_doc_scope_detection=False),
            parent_vectors_by_id=vecs,
        )
        self.assertIs(sel_mmr[0].chunk, c0)
        self.assertIs(sel_mmr[1].chunk, c2)
        c3_hit = next(h for h in sel_mmr if h.chunk is c3)
        self.assertEqual(c3_hit.redundancy_penalty, 0.0)
        self.assertEqual(c3_hit.selection_score, 0.0)
        self.assertEqual(c3_hit.rerank_score, -2.0)

    def test_degenerate_equal_and_negative_logits_prefix_consistency_and_empty_pool(self):
        c0 = _chunk("same", "passage zero", page=1)
        c1 = _chunk("same", "passage one", page=2)
        c2 = _chunk("same", "passage two", page=3)
        pool = [_hit(c0, -3.5, 0), _hit(c1, -3.5, 1), _hit(c2, -3.5, 2)]
        cfg = EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.15, doc_coverage_bonus=0.0)

        sel2, _ = select_diverse_evidence("q", pool, top_k=2, config=cfg)
        sel3, _ = select_diverse_evidence("q", pool, top_k=3, config=cfg)
        self.assertEqual([h.parent_index for h in sel3], [0, 1, 2])
        self.assertEqual([id(h.chunk) for h in sel2], [id(h.chunk) for h in sel3[:2]])
        self.assertEqual(sel3[0].norm_relevance, 1.0)
        self.assertEqual(sel3[0].rerank_score, -3.5)

        empty_sel, empty_scope = select_diverse_evidence("q", [], top_k=6, config=cfg)
        self.assertEqual(empty_sel, [])
        self.assertEqual(empty_scope.mode, "none")

        # Invalid configs & top_k rejected explicitly
        for bad in [
            {"lambda_mmr": -0.1},
            {"lambda_mmr": 1.1},
            {"lambda_mmr": float("nan")},
            {"lambda_mmr": True},
            {"page_penalty": -0.01},
            {"doc_coverage_bonus": -0.5},
        ]:
            with self.assertRaises(ValueError):
                EvidenceSelectorConfig(**bad)
        with self.assertRaises(ValueError):
            select_diverse_evidence("q", pool, top_k=0, config=cfg)

    def test_parent_similarity_vectors_via_id_and_adaptive_rewindowed_and_colliding_ids(self):
        # Two chunks from different docs sharing chunk_id="shared_p1_c1" + c0 has 2 windows
        c0 = _chunk("shared_p1_c1", "first multiwindow chunk", doc_sha="a" * 64)
        c1 = _chunk("shared_p1_c1", "second singlewindow chunk", paper_title="Paper Beta: Systems", doc_sha="b" * 64)
        w0 = EmbeddingWindow("a"*12 + "_shared__w0", c0.chunk_id, c0.doc_sha256, c0.paper_title, 1, "S", False, 0, "w0", 5, c0)
        w1 = EmbeddingWindow("a"*12 + "_shared__w1", c0.chunk_id, c0.doc_sha256, c0.paper_title, 1, "S", False, 1, "w1", 5, c0)
        w2 = EmbeddingWindow("b"*12 + "_shared__w0", c1.chunk_id, c1.doc_sha256, c1.paper_title, 1, "S", False, 0, "w2", 5, c1)

        dense_stub = type(
            "DenseStub",
            (),
            {
                "windows": [w0, w1, w2],
                "window_matrix": np.array(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                ),
            },
        )()

        vecs = build_parent_similarity_vectors([c0, c1], dense_stub)
        self.assertIn(id(c0), vecs)
        self.assertIn(id(c1), vecs)
        # c0 gets normalized mean of w0 & w1 = [1/sqrt(2), 1/sqrt(2), 0]
        expected_c0 = np.array([1.0, 1.0, 0.0], dtype=np.float32) / np.sqrt(2.0)
        np.testing.assert_allclose(vecs[id(c0)], expected_c0, atol=1e-6)
        # Adaptive rewindowed hit with unseen window_id still resolves strictly via id(parent_chunk)!
        pool = [
            _hit(c0, 3.0, 0, best_window_id="adaptive_unseen_id", window_source="adaptive_rewindowed"),
            _hit(c1, 2.0, 1),
        ]
        sel, _ = select_diverse_evidence(
            "q",
            pool,
            top_k=2,
            config=EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.0, doc_coverage_bonus=0.0),
            parent_vectors_by_id=vecs,
        )
        self.assertEqual(len(sel), 2)
        self.assertIs(sel[0].chunk, c0)
        self.assertEqual(sel[1].redundancy_penalty, 0.0)  # orthogonal to normalized mean

    def test_page_redundancy_complementary_same_page_and_none_page_safety(self):
        c_top = _chunk("p4_t1", "same page table caption", page=4)
        c_comp = _chunk("p4_t2", "same page complementary high logit table", page=4, is_table=True)
        c_other = _chunk("p9_c1", "different page moderate relevance", page=9)

        # Normalize: c_top=1.0, c_comp=0.90, c_other=0.30.
        # Even after -0.15 page penalty on p.4: c_comp = 0.75*0.90 - 0.15 = 0.525 > c_other = 0.75*0.30 = 0.225!
        pool = [_hit(c_top, 10.0, 0), _hit(c_comp, 9.0, 1), _hit(c_other, 0.0, 2)]
        cfg = EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.15, doc_coverage_bonus=0.0, enable_doc_scope_detection=False)
        sel, _ = select_diverse_evidence("q", pool, top_k=3, config=cfg)
        self.assertEqual([id(h.chunk) for h in sel], [id(c_top), id(c_comp), id(c_other)])
        self.assertAlmostEqual(sel[1].page_penalty, 0.15, places=6)

        # page_number=None safety (missing pages must never penalize each other!)
        class _NullPageChunk:
            def __init__(self, cid):
                self.chunk_id = cid
                self.paper_title = "Paper Alpha: Long Context"
                self.section = "Methodology"
                self.page_number = None
                self.text = f"text {cid}"
                self.is_table = False
                self.doc_sha256 = "a" * 64

        n0, n1 = _NullPageChunk("n0"), _NullPageChunk("n1")
        pool_null = [_hit(n0, 5.0, 0), _hit(n1, 4.0, 1)]
        sel_null, _ = select_diverse_evidence("q", pool_null, top_k=2, config=cfg)
        self.assertEqual(sel_null[1].page_penalty, 0.0)

    def test_document_scope_detection_override_single_doc_ambiguous_and_bonus_vanishing(self):
        # Corpus-agnostic names (diacritics + prefixes + unrelated to Dev corpus!)
        p_nystrom = DocumentProfile(
            doc_key="sha256:" + "1" * 64,
            paper_title="Nyströmformer: A Nyström-Based Algorithm for Approximating Self-Attention",
            filename_stem="nystromformer",
            doc_id="nystromformer",
        )
        p_sky = DocumentProfile(
            doc_key="sha256:" + "2" * 64,
            paper_title="Skyformer: Remodel Self-Attention with Gaussian Kernel and Nyström Method",
            filename_stem="skyformer",
            doc_id="skyformer",
        )
        detector = DocumentScopeDetector([p_nystrom, p_sky])

        # Explicitly multi-paper comparison -> both docs
        s_multi = detector.detect("How do Nystromformer and Skyformer approximate softmax?")
        self.assertEqual(s_multi.mode, "multi_doc")
        self.assertEqual(set(s_multi.coverage_target_keys), {p_nystrom.doc_key, p_sky.doc_key})

        # Single-paper -> coverage_target_keys MUST be empty ()!
        s_single = detector.detect("How does Nystromformer initialize landmarks?")
        self.assertEqual(s_single.mode, "single_doc")
        self.assertEqual(s_single.coverage_target_keys, ())

        # Generic/unanswerable/ambiguous -> coverage_target_keys == ()!
        s_amb = detector.detect("What clinical dosing protocol is used for metformin?")
        self.assertEqual(s_amb.mode, "none")
        self.assertEqual(s_amb.coverage_target_keys, ())

        # Explicit injectable override by planner
        s_exp = detector.detect("Compare attention latency", requested_doc_ids=["nystromformer", "skyformer"])
        self.assertEqual(s_exp.mode, "explicit")
        self.assertEqual(s_exp.source, "explicit_override")
        self.assertEqual(set(s_exp.coverage_target_keys), {p_nystrom.doc_key, p_sky.doc_key})
        with self.assertRaises(ValueError):
            detector.detect("Compare", requested_doc_ids=["nonexistent_doc"])

        # Coverage bonus vanishes immediately after first selected hit from target doc!
        a0 = _chunk("a0", "nystrom A0", paper_title=p_nystrom.paper_title, page=1, doc_sha="1" * 64)
        a1 = _chunk("a1", "nystrom A1", paper_title=p_nystrom.paper_title, page=2, doc_sha="1" * 64)
        a2 = _chunk("a2", "nystrom A2", paper_title=p_nystrom.paper_title, page=3, doc_sha="1" * 64)
        b0 = _chunk("b0", "skyformer B0", paper_title=p_sky.paper_title, page=4, doc_sha="2" * 64)
        b1 = _chunk("b1", "skyformer B1", paper_title=p_sky.paper_title, page=5, doc_sha="2" * 64)

        # Pure logits put a0, a1, a2 ahead of b0, b1; with doc_coverage_bonus=0.25 on multi-doc query,
        # rank 1=a0 (got bonus, now covered), rank 2 lifts b0 (uncovered +0.25!), rank 3 has NO bonus on either doc (a1 wins)!
        pool = [_hit(a0, 5.0, 0), _hit(a1, 4.6, 1), _hit(a2, 4.4, 2), _hit(b0, 4.2, 3), _hit(b1, 0.0, 4)]
        cfg = EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.15, doc_coverage_bonus=0.25)
        sel, sc_res = select_diverse_evidence(
            "Compare Nystromformer and Skyformer attention",
            pool,
            top_k=4,
            config=cfg,
            scope_detector=detector,
        )
        self.assertEqual(sc_res.mode, "multi_doc")
        self.assertIs(sel[0].chunk, a0)
        self.assertAlmostEqual(sel[0].doc_coverage_bonus, 0.25, places=6)
        self.assertIs(sel[1].chunk, b0)
        self.assertAlmostEqual(sel[1].doc_coverage_bonus, 0.25, places=6)
        # Once both docs covered, b1 & a1 receive 0.0 doc_coverage_bonus!
        self.assertEqual(sel[2].doc_coverage_bonus, 0.0)
        self.assertIs(sel[2].chunk, a1)
        # Strict raw rerank_score stayed intact!
        self.assertEqual(sel[1].rerank_score, 4.2)

    def test_reranked_retriever_integration_prefix_parity_and_no_extra_inference(self):
        c0 = _chunk("c0", "alpha one", paper_title="AlphaNet: Long Attention", page=1, doc_sha="a" * 64)
        c1 = _chunk("c1", "alpha two same page", paper_title="AlphaNet: Long Attention", page=1, doc_sha="a" * 64)
        c2 = _chunk("c2", "beta one", paper_title="BetaNet: Sparse Attention", page=3, doc_sha="b" * 64)

        w0 = EmbeddingWindow("a"*12 + "_c0__w0", "c0", "a"*64, c0.paper_title, 1, "S", False, 0, c0.text, 5, c0)
        w1 = EmbeddingWindow("a"*12 + "_c1__w0", "c1", "a"*64, c1.paper_title, 1, "S", False, 0, c1.text, 5, c1)
        w2 = EmbeddingWindow("b"*12 + "_c2__w0", "c2", "b"*64, c2.paper_title, 3, "S", False, 0, c2.text, 5, c2)

        lex = type(
            "Lex",
            (),
            {
                "chunks": [c0, c1, c2],
                "retrieve_bm25": staticmethod(lambda q, top_k=None: [(c0, 3.0), (c1, 2.5), (c2, 2.0)]),
                "retrieve_tfidf": staticmethod(lambda q, top_k=None: [(c0, 0.6), (c1, 0.5), (c2, 0.4)]),
            },
        )()
        dense = type(
            "Dense",
            (),
            {
                "chunks": [c0, c1, c2],
                "windows": [w0, w1, w2],
                "window_matrix": np.array([[1.0, 0.0], [0.99, 0.141], [0.0, 1.0]], dtype=np.float32),
                "retrieve_with_diagnostics": staticmethod(
                    lambda q, top_k=6, **kw: [
                        DenseRetrievalHit(c0, 0.9, 0, "w0", 0, c0.text, 5),
                        DenseRetrievalHit(c1, 0.85, 1, "w1", 0, c1.text, 5),
                        DenseRetrievalHit(c2, 0.7, 2, "w2", 0, c2.text, 5),
                    ]
                ),
                "get_index_stats": staticmethod(lambda: {"retriever_class": "SpyDense"}),
            },
        )()

        class _CountedCE(BaseCrossEncoder):
            def __init__(self):
                self._cfg = CrossEncoderModelConfig(max_tokens=64, default_batch_size=8)
                self.calls = 0

            @property
            def config(self):
                return self._cfg

            def count_pair_tokens(self, q, p):
                return len(q.split()) + len(p.split()) + 3

            def score_pairs(self, pairs, *, batch_size=None):
                self.calls += 1
                sc = {"alpha one": 3.0, "alpha two same page": 2.7, "beta one": 2.0}
                return [sc[p] for _, p in pairs]

            def get_metadata(self):
                return {"model_name": self._cfg.model_name}

        ce = _CountedCE()
        hybrid = LexicalDenseHybridRetriever([c0, c1, c2], lexical_retriever=lex, dense_retriever=dense)
        rr = RerankedChunkRetriever(
            [c0, c1, c2],
            hybrid_retriever=hybrid,
            reranker=ce,
            evidence_selector=EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.15, doc_coverage_bonus=0.25),
        )

        # Disabled vs Enabled prefix & single-inference verification
        std2 = rr.retrieve("Compare AlphaNet and BetaNet", top_k=2)
        diag3 = rr.retrieve_with_diagnostics("Compare AlphaNet and BetaNet", top_k=3)
        self.assertEqual(ce.calls, 2)  # exactly 1 inference call per retrieval call
        # Candidate c2 beats redundant same-page/high-sim c1 into slot #2
        self.assertIs(diag3[0].chunk, c0)
        self.assertIs(diag3[1].chunk, c2)
        self.assertEqual([id(c) for c, _ in std2], [id(h.chunk) for h in diag3[:2]])
        # Raw logits preserved cleanly on std2
        self.assertEqual([s for _, s in std2], [3.0, 2.0])
        self.assertIsNotNone(diag3[1].selection_score)


if __name__ == "__main__":
    unittest.main()
