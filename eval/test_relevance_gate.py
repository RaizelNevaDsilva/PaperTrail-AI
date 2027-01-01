"""Deterministic unit tests for Milestone 5E relevance gating and reranker integration."""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from utils.dense_retriever import DenseRetrievalHit
from utils.embedding_windows import EmbeddingWindow
from utils.embeddings import BaseTextEmbedder, EmbeddingModelConfig
from utils.evidence_selector import EvidenceSelectorConfig
from utils.hybrid_retriever import HybridRetrievalHit
from utils.pdf_parser import ParsedChunk
from utils.relevance_gate import (
    RelevanceGateConfig,
    RelevanceGateDecision,
    RelevanceGateValidationError,
    evaluate_relevance_gate,
)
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
    page: int = 1,
    sha: str = "a" * 64,
    title: str = "Alpha Paper",
) -> ParsedChunk:
    return ParsedChunk(
        chunk_id=cid,
        paper_title=title,
        section="Methodology",
        page_number=page,
        text=text,
        doc_sha256=sha,
    )


class _DummyEmbedder(BaseTextEmbedder):
    def __init__(self) -> None:
        self._cfg = EmbeddingModelConfig(
            model_name="dummy-bge",
            hf_repo="dummy/bge",
            revision="rev1",
            model_file="model.onnx",
            precision="fp32",
            embedding_dim=2,
            max_tokens=64,
            query_instruction="Q: ",
            use_query_instruction=True,
            cache_dir="/tmp/dummy-bge",
        )

    @property
    def config(self) -> EmbeddingModelConfig:
        return self._cfg

    def count_tokens(
        self, text: str, *, is_query: bool = False, use_query_instruction=None
    ) -> int:
        return len(text.split()) + 2 + (2 if is_query else 0)

    def embed_query(self, text: str, *, use_query_instruction=None) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)

    def embed_passages(self, texts, batch_size=None) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    def get_metadata(self):
        return {"model_name": "dummy-bge", "model_initialized": True}


class _DummyCE(BaseCrossEncoder):
    def __init__(self, score_map) -> None:
        self._cfg = CrossEncoderModelConfig(
            model_name="dummy-ce",
            hf_repo="dummy/ce",
            revision="rev1",
            model_file="model.onnx",
            precision="fp32",
            max_tokens=64,
            default_batch_size=8,
        )
        self.score_map = score_map
        self.score_calls = 0

    @property
    def config(self) -> CrossEncoderModelConfig:
        return self._cfg

    def count_pair_tokens(self, query: str, passage: str) -> int:
        return len(query.split()) + len(passage.split()) + 3

    def score_pairs(self, pairs, *, batch_size=None):
        self.score_calls += 1
        return [float(self.score_map[p]) for _, p in pairs]

    def get_metadata(self):
        return {"model_name": "dummy-ce", "model_initialized": True}


class _StaticHybridRetriever:
    def __init__(self, chunks, vectors_by_id, stage1_scores=None) -> None:
        self.chunks = list(chunks)
        self.total_parsed_chunks = len(chunks)
        self.indexed_chunks = len(chunks)
        self.excluded_references_chunks = 0
        self.exclude_references = True
        self._embedder = _DummyEmbedder()
        self.dense_retriever = SimpleNamespace(
            windows=[
                EmbeddingWindow(
                    window_id=f"w_{i}",
                    parent_chunk_id=ch.chunk_id,
                    doc_sha256=ch.doc_sha256 or "",
                    paper_title=ch.paper_title,
                    page_number=ch.page_number,
                    section=ch.section,
                    is_table=ch.is_table,
                    window_index=0,
                    text=ch.text,
                    token_count=len(ch.text.split()) + 2,
                    parent_chunk=ch,
                )
                for i, ch in enumerate(chunks)
            ],
            window_matrix=np.vstack([vectors_by_id[id(ch)] for ch in chunks]),
            embedder=self._embedder,
        )
        self._stage1_scores = stage1_scores or {id(ch): 1.0 - 0.1 * i for i, ch in enumerate(chunks)}

    def retrieve_candidate_pool(self, query: str, *, use_query_instruction=None):
        if not query.strip():
            return []
        hits = []
        for idx, ch in enumerate(self.chunks):
            d_hit = DenseRetrievalHit(
                chunk=ch,
                score=0.95 - 0.01 * idx,
                parent_index=idx,
                best_window_id=f"w_{idx}",
                best_window_index=0,
                best_window_text=ch.text,
                best_window_token_count=len(ch.text.split()) + 2,
            )
            hits.append(
                HybridRetrievalHit(
                    chunk=ch,
                    score=self._stage1_scores[id(ch)],
                    parent_index=idx,
                    bm25_rank=idx + 1,
                    tfidf_rank=idx + 1,
                    dense_rank=idx + 1,
                    bm25_rrf=0.01,
                    tfidf_rrf=0.01,
                    dense_rrf=0.05,
                    bm25_score=5.0,
                    tfidf_score=0.5,
                    dense_score=d_hit.score,
                    best_window_id=d_hit.best_window_id,
                    best_window_index=0,
                    best_window_text=ch.text,
                    best_window_token_count=d_hit.best_window_token_count,
                )
            )
        return hits

    def get_index_stats(self):
        return {"dense_stats": {"total_windows": len(self.chunks)}}


class TestRelevanceGateUnit(unittest.TestCase):
    def test_thresholds_boundaries_negative_logits_and_disabled_mode(self) -> None:
        pool = [
            SimpleNamespace(rerank_score=-2.21, score=-2.21, selection_score=0.1),
            SimpleNamespace(rerank_score=-4.50, score=-4.50, selection_score=0.9),
        ]

        # Exact equality passes
        dec_eq = evaluate_relevance_gate(pool, RelevanceGateConfig(enabled=True, threshold=-2.21))
        self.assertTrue(dec_eq.enabled)
        self.assertTrue(dec_eq.passed)
        self.assertEqual(dec_eq.decision, "allow")
        self.assertAlmostEqual(dec_eq.max_raw_logit, -2.21)
        self.assertAlmostEqual(dec_eq.applied_threshold, -2.21)
        self.assertEqual(dec_eq.candidate_count, 2)

        # Above threshold passes
        dec_above = evaluate_relevance_gate(pool, RelevanceGateConfig(enabled=True, threshold=-3.0))
        self.assertTrue(dec_above.passed)
        self.assertEqual(dec_above.decision, "allow")

        # Below threshold rejects (even though candidate[1].selection_score is 0.9 > -1.0!)
        dec_below = evaluate_relevance_gate(pool, RelevanceGateConfig(enabled=True, threshold=-2.0))
        self.assertFalse(dec_below.passed)
        self.assertEqual(dec_below.decision, "reject_low_relevance")
        self.assertAlmostEqual(dec_below.max_raw_logit, -2.21)
        self.assertAlmostEqual(dec_below.applied_threshold, -2.0)

        # Disabled config or None preserves disabled decision with max_raw_logit
        for d_cfg in (None, RelevanceGateConfig(enabled=False, threshold=100.0)):
            dec_dis = evaluate_relevance_gate(pool, d_cfg)
            self.assertFalse(dec_dis.enabled)
            self.assertTrue(dec_dis.passed)
            self.assertEqual(dec_dis.decision, "disabled")
            self.assertIsNone(dec_dis.applied_threshold)
            self.assertAlmostEqual(dec_dis.max_raw_logit, -2.21)

    def test_empty_pool_and_validation_rejects_bool_nan_inf_and_bad_types(self) -> None:
        dec_empty = evaluate_relevance_gate([], RelevanceGateConfig(enabled=True, threshold=-5.0))
        self.assertFalse(dec_empty.passed)
        self.assertEqual(dec_empty.decision, "reject_empty_pool")
        self.assertIsNone(dec_empty.max_raw_logit)
        self.assertEqual(dec_empty.candidate_count, 0)
        self.assertEqual(dec_empty.applied_threshold, -5.0)

        dec_empty_dis = evaluate_relevance_gate([], RelevanceGateConfig(enabled=False, threshold=-5.0))
        self.assertTrue(dec_empty_dis.passed)
        self.assertEqual(dec_empty_dis.decision, "disabled")

        # Reject invalid thresholds including bool (subclass of int), NaN, +/-inf, str
        for bad_thr in (True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), "-3.0", None):
            with self.assertRaises(RelevanceGateValidationError):
                RelevanceGateConfig(enabled=True, threshold=bad_thr)

        for bad_en in (1, 0, "true", None):
            with self.assertRaises(RelevanceGateValidationError):
                RelevanceGateConfig(enabled=bad_en, threshold=-3.0)

        # Corrupt candidate logits MUST raise even when gate is disabled (do not mask model errors!)
        for bad_score in (True, False, np.bool_(False), float("nan"), float("inf"), float("-inf"), "bad", None):
            bad_pool = [SimpleNamespace(rerank_score=bad_score, score=bad_score)]
            with self.assertRaises(RelevanceGateValidationError):
                evaluate_relevance_gate(bad_pool, RelevanceGateConfig(enabled=True, threshold=-5.0))
            with self.assertRaises(RelevanceGateValidationError):
                evaluate_relevance_gate(bad_pool, RelevanceGateConfig(enabled=False, threshold=-5.0))

    def test_uses_max_raw_logit_over_full_pool_not_first_mmr_or_selection_score(self) -> None:
        # Candidate 0 has raw CE +2.5 (selection_score=0.05), Candidate 1 has raw CE +0.5 (selection_score=0.95)
        # Even if presented in non-logit order, gate checks max(rerank_score)=+2.5, ignoring selection_score=0.95.
        pool = [
            SimpleNamespace(rerank_score=0.5, score=9.99, selection_score=0.95, dense_score=0.99),
            SimpleNamespace(rerank_score=2.5, score=2.5, selection_score=0.05, dense_score=0.10),
        ]
        dec = evaluate_relevance_gate(pool, RelevanceGateConfig(enabled=True, threshold=2.0))
        self.assertTrue(dec.passed)
        self.assertAlmostEqual(dec.max_raw_logit, 2.5)

        # High Stage-1 RRF / BGE cosine / selection_score cannot rescue negative raw CE logits
        low_ce_pool = [
            SimpleNamespace(rerank_score=-4.5, score=1.0, selection_score=0.99, stage1_rrf_score=0.99, dense_score=0.99),
        ]
        dec_low = evaluate_relevance_gate(low_ce_pool, RelevanceGateConfig(enabled=True, threshold=-3.0))
        self.assertFalse(dec_low.passed)
        self.assertEqual(dec_low.decision, "reject_low_relevance")


class TestRerankedRetrieverGateIntegration(unittest.TestCase):
    def _build_retriever(self, score_map, *, gate_cfg=None, selector_cfg=None):
        c1 = _chunk("c1", "alpha first passage", page=1)
        c2 = _chunk("c2", "alpha second passage", page=2)
        c3 = _chunk("c3", "beta distinct passage", page=1, sha="b" * 64, title="Beta Paper")
        chunks = [c1, c2, c3]
        vecs = {
            id(c1): np.array([1.0, 0.0], dtype=np.float32),
            id(c2): np.array([0.99, 0.14], dtype=np.float32),
            id(c3): np.array([0.0, 1.0], dtype=np.float32),
        }
        hybrid = _StaticHybridRetriever(chunks, vecs)
        ce = _DummyCE(score_map)
        ret = RerankedChunkRetriever(
            chunks,
            hybrid_retriever=hybrid,
            reranker=ce,
            evidence_selector=selector_cfg,
            relevance_gate=gate_cfg,
        )
        return ret, ce, chunks

    def test_disabled_gate_backward_compatibility_and_statelessness(self) -> None:
        scores = {"alpha first passage": 3.0, "alpha second passage": 1.0, "beta distinct passage": 2.0}
        sel = EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.0, doc_coverage_bonus=0.0)
        r_none, ce_none, _ = self._build_retriever(scores, gate_cfg=None, selector_cfg=sel)
        r_dis, ce_dis, _ = self._build_retriever(
            scores, gate_cfg=RelevanceGateConfig(enabled=False, threshold=99.0), selector_cfg=sel
        )
        self.assertFalse(hasattr(r_none, "last_gate_decision"))
        self.assertFalse(hasattr(r_none, "_last_gate_decision"))
        self.assertEqual(
            [(c.chunk_id, s) for c, s in r_none.retrieve("alpha question", top_k=2)],
            [(c.chunk_id, s) for c, s in r_dis.retrieve("alpha question", top_k=2)],
        )
        self.assertEqual(ce_none.score_calls, 1)
        self.assertEqual(ce_dis.score_calls, 1)
        self.assertEqual(r_none.get_index_stats()["relevance_gate"], {"enabled": False})

    def test_rejection_skips_mmr_preserves_raw_pool_and_independent_of_topk(self) -> None:
        scores = {"alpha first passage": -4.2, "alpha second passage": -5.1, "beta distinct passage": -6.0}
        sel = EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.0, doc_coverage_bonus=0.0)
        gate = RelevanceGateConfig(enabled=True, threshold=-3.0)
        ret, ce, chunks = self._build_retriever(scores, gate_cfg=gate, selector_cfg=sel)

        with mock.patch("utils.reranker.select_diverse_evidence") as mock_mmr:
            res_k1 = ret.retrieve_with_gate("query", top_k=1)
            res_k6 = ret.retrieve_with_gate("query", top_k=6)
            simple_hits = ret.retrieve("query", top_k=6)
            mock_mmr.assert_not_called()

        self.assertEqual(ce.score_calls, 3)  # 1 CE call per retrieve invocation, never extra
        self.assertEqual(simple_hits, [])
        self.assertEqual(res_k1.hits, [])
        self.assertEqual(res_k6.hits, [])
        self.assertFalse(res_k1.gate_decision.passed)
        self.assertFalse(res_k6.gate_decision.passed)
        self.assertEqual(res_k1.gate_decision.decision, res_k6.gate_decision.decision)
        self.assertAlmostEqual(res_k1.gate_decision.max_raw_logit, -4.2)
        self.assertEqual(len(res_k6.raw_scored_pool), 3)
        self.assertEqual({id(h.chunk) for h in res_k6.raw_scored_pool}, {id(c) for c in chunks})
        self.assertFalse(hasattr(ret, "last_gate_decision"))

    def test_pass_runs_mmr_preserves_provenance_and_prefix_consistency(self) -> None:
        scores = {"alpha first passage": -2.2, "alpha second passage": -2.4, "beta distinct passage": -3.8}
        sel = EvidenceSelectorConfig(lambda_mmr=0.75, page_penalty=0.0, doc_coverage_bonus=0.0)
        gate = RelevanceGateConfig(enabled=True, threshold=-3.0)
        ret, ce, chunks = self._build_retriever(scores, gate_cfg=gate, selector_cfg=sel)

        gated2 = ret.retrieve_with_gate("query", top_k=2)
        gated3 = ret.retrieve_with_gate("query", top_k=3)
        self.assertEqual(ce.score_calls, 2)
        self.assertTrue(gated2.gate_decision.passed)
        self.assertEqual(gated2.gate_decision.decision, "allow")
        self.assertAlmostEqual(gated2.gate_decision.max_raw_logit, -2.2)
        self.assertEqual([id(h.chunk) for h in gated2.hits], [id(h.chunk) for h in gated3.hits[:2]])
        # Original parent chunk object identity preserved
        for h in gated3.hits:
            self.assertIn(id(h.chunk), {id(c) for c in chunks})


if __name__ == "__main__":
    unittest.main()
