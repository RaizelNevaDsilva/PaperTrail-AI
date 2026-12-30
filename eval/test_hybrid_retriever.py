"""
Deterministic unit tests for utils/hybrid_retriever.py and HybridChunkRetriever's
BM25/TF-IDF rank accessors.

Uses synthetic ParsedChunks and injected test doubles; never performs network
calls, model downloads, or neural inference.
"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVAL_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.research_query_skill import HybridChunkRetriever
from utils.dense_retriever import DenseChunkRetriever, DenseRetrievalHit
from utils.embedding_cache import PassageEmbeddingCache
from utils.embedding_windows import WindowConfig
from utils.embeddings import (
    BaseTextEmbedder,
    EmbeddingInferenceError,
    EmbeddingModelConfig,
    ModelInitializationError,
)
from utils.hybrid_retriever import HybridRetrievalHit, LexicalDenseHybridRetriever
from utils.pdf_parser import ParsedChunk


def _chunk(
    cid: str,
    text: str,
    *,
    page: int = 1,
    section: str = "Methodology",
    doc_sha: str = "a" * 64,
    is_table: bool = False,
) -> ParsedChunk:
    return ParsedChunk(
        chunk_id=cid,
        paper_title="Test Paper",
        section=section,
        page_number=page,
        text=text,
        is_table=is_table,
        doc_sha256=doc_sha,
    )


class _SpyLexical:
    def __init__(self, chunks, bm25_hits, tfidf_hits):
        self.chunks = list(chunks)
        self._bm25_hits = bm25_hits
        self._tfidf_hits = tfidf_hits
        self.bm25_calls = []
        self.tfidf_calls = []

    def retrieve_bm25(self, query: str, top_k=None):
        self.bm25_calls.append((query, top_k))
        return list(self._bm25_hits[:top_k] if top_k is not None else self._bm25_hits)

    def retrieve_tfidf(self, query: str, top_k=None):
        self.tfidf_calls.append((query, top_k))
        return list(self._tfidf_hits[:top_k] if top_k is not None else self._tfidf_hits)


class _SpyDense:
    def __init__(self, chunks, dense_hits, *, raise_exc: Exception | None = None):
        self.chunks = list(chunks)
        self._dense_hits = dense_hits
        self.raise_exc = raise_exc
        self.calls = []

    def retrieve_with_diagnostics(self, query: str, top_k: int = 6, *, use_query_instruction=None, min_score=None):
        self.calls.append((query, top_k, use_query_instruction))
        if self.raise_exc is not None:
            raise self.raise_exc
        return list(self._dense_hits[:top_k])

    def get_index_stats(self):
        return {"retriever_class": "SpyDense", "indexed_parent_chunks": len(self.chunks)}


class _DeterministicEmbedderDouble(BaseTextEmbedder):
    def __init__(self):
        self._cfg = EmbeddingModelConfig(
            model_name="mock-bge",
            hf_repo="mock/bge",
            revision="r1",
            model_file="m.onnx",
            precision="fp32",
            embedding_dim=4,
            max_tokens=32,
            query_instruction="PREF: ",
            use_query_instruction=True,
            cache_dir=Path("/tmp/nonexistent"),
        )
        self.init_calls = 0
        self.query_calls = []
        self.passage_calls = []

    @property
    def config(self):
        return self._cfg

    def count_tokens(self, text: str, *, is_query: bool = False, use_query_instruction=None) -> int:
        return len(text.split()) + 2 + (1 if is_query else 0)

    def _unit(self, v):
        arr = np.asarray(v, dtype=np.float32)
        return (arr / np.linalg.norm(arr)).astype(np.float32)

    def embed_query(self, text: str, *, use_query_instruction=None) -> np.ndarray:
        self.init_calls += 1
        eff = self._cfg.use_query_instruction if use_query_instruction is None else bool(use_query_instruction)
        prep = f"PREF: {text.strip()}" if eff else text.strip()
        self.query_calls.append(prep)
        return self._unit([1.0, 0.0, 0.0, 0.0])

    def embed_passages(self, texts, batch_size=None) -> np.ndarray:
        self.init_calls += 1
        batch = list(texts)
        self.passage_calls.append(batch)
        rows = []
        for idx, t in enumerate(batch):
            if "semantic" in t.lower():
                rows.append(self._unit([1.0, 0.0, 0.0, 0.0]))
            else:
                rows.append(self._unit([0.1, float(idx + 1), 0.5, 0.0]))
        return np.stack(rows, axis=0) if rows else np.empty((0, 4), dtype=np.float32)

    def get_metadata(self):
        return {"model_name": self._cfg.model_name}


class TestLexicalDenseHybridRetriever(unittest.TestCase):
    def test_manual_rrf_two_to_one_lexical_dense_mass_and_provenance(self):
        # c0: dense rank 1 only -> dense_rrf = 1/61 (semantic / dense-only surviving lexical)
        # c1: bm25 rank 1 + tfidf rank 1 -> lex_rrf = 2/61 (exceeds dense rank 1 = 1/61 under equal weights!)
        # c2: bm25 rank 2 + tfidf rank 2 + dense rank 2 -> 3/62 (wins total union!)
        # c3: non-positive bm25 (0.0) & negative tfidf (-0.2) -> skipped cleanly
        chunks = [
            _chunk("c0", "dense only", page=2),
            _chunk("c1", "lexical only", page=3),
            _chunk("c2", "all three", page=4),
            _chunk("c3", "zero score", page=5),
        ]
        lex_spy = _SpyLexical(
            chunks,
            bm25_hits=[(chunks[1], 3.2), (chunks[2], 2.1), (chunks[3], 0.0)],
            tfidf_hits=[(chunks[1], 0.45), (chunks[2], 0.30), (chunks[3], -0.2)],
        )
        dense_hits = [
            DenseRetrievalHit(chunks[0], 0.91, 0, "c0__w1", 1, "winning semantic window", 18),
            DenseRetrievalHit(chunks[2], 0.85, 2, "c2__w0", 0, "all three window", 22),
        ]
        dense_spy = _SpyDense(chunks, dense_hits)

        hybrid = LexicalDenseHybridRetriever(
            chunks,
            bm25_weight=1.0,
            tfidf_weight=1.0,
            dense_weight=1.0,
            rrf_constant=60.0,
            candidate_depth=10,
            lexical_retriever=lex_spy,
            dense_retriever=dense_spy,
        )
        diag = hybrid.retrieve_with_diagnostics("attention", top_k=4)
        std = hybrid.retrieve("attention", top_k=4)

        # Equal calls parity; each top-k call executes dense once
        self.assertEqual([(id(h.chunk), h.score) for h in diag], [(id(c), s) for c, s in std])
        self.assertEqual(len(dense_spy.calls), 2)
        self.assertEqual(dense_spy.calls[0][2], True)  # default use_query_instruction=True

        # Non-positive c3 excluded -> 3 items in fused union
        self.assertEqual([id(h.chunk) for h in diag], [id(chunks[2]), id(chunks[1]), id(chunks[0])])
        self.assertIsInstance(diag[0], HybridRetrievalHit)

        # Verify exact math on every returned rank
        expected_c2 = (1.0 / 62.0) + (1.0 / 62.0) + (1.0 / 62.0)
        expected_c1 = (1.0 / 61.0) + (1.0 / 61.0)  # 2:1 lexical vs dense mass beats 1/61!
        expected_c0 = 1.0 / 61.0
        self.assertAlmostEqual(diag[0].score, expected_c2, places=12)
        self.assertAlmostEqual(diag[1].score, expected_c1, places=12)
        self.assertAlmostEqual(diag[2].score, expected_c0, places=12)
        self.assertAlmostEqual(diag[1].score / diag[2].score, 2.0, places=12)

        # Lexical-only c1 has None dense metadata & dense_rrf=0.0
        self.assertEqual(diag[1].bm25_rank, 1)
        self.assertEqual(diag[1].tfidf_rank, 1)
        self.assertIsNone(diag[1].dense_rank)
        self.assertEqual(diag[1].dense_rrf, 0.0)
        self.assertIsNone(diag[1].dense_score)
        self.assertIsNone(diag[1].best_window_id)
        self.assertIsNone(diag[1].best_window_index)
        self.assertIsNone(diag[1].best_window_text)
        self.assertIsNone(diag[1].best_window_token_count)

        # Dense-only c0 has None lexical metadata and keeps winning-window metadata
        self.assertIsNone(diag[2].bm25_rank)
        self.assertIsNone(diag[2].tfidf_rank)
        self.assertEqual(diag[2].bm25_rrf, 0.0)
        self.assertEqual(diag[2].tfidf_rrf, 0.0)
        self.assertEqual(diag[2].dense_rank, 1)
        self.assertEqual(diag[2].best_window_id, "c0__w1")
        self.assertEqual(diag[2].best_window_index, 1)
        self.assertEqual(diag[2].best_window_text, "winning semantic window")
        self.assertEqual(diag[2].best_window_token_count, 18)

    def test_zero_weight_scorers_skipped_and_lazy_no_onnx_init(self):
        chunks = [_chunk("c0", "sparse attention transformers"), _chunk("c1", "random routing")]
        lex_spy = _SpyLexical(chunks, [(chunks[0], 1.5)], [(chunks[0], 0.8)])
        dense_spy = _SpyDense(chunks, [])

        # dense_weight=0.0 must NEVER call dense_retriever
        h_lex_only = LexicalDenseHybridRetriever(
            chunks,
            bm25_weight=1.0,
            tfidf_weight=1.0,
            dense_weight=0.0,
            lexical_retriever=lex_spy,
            dense_retriever=dense_spy,
        )
        res = h_lex_only.retrieve("sparse attention", top_k=2)
        self.assertEqual(len(res), 1)
        self.assertEqual(dense_spy.calls, [])
        self.assertEqual(len(lex_spy.bm25_calls), 1)
        self.assertEqual(len(lex_spy.tfidf_calls), 1)

        # Without injected dense_retriever and dense_weight=0.0, dense_retriever is None
        h_default_no_dense = LexicalDenseHybridRetriever(chunks, dense_weight=0.0)
        self.assertIsNone(h_default_no_dense.dense_retriever)
        self.assertEqual(h_default_no_dense.retrieve("sparse attention", top_k=2)[0][0], chunks[0])

        # Skip inactive BM25 / TF-IDF individually
        lex_spy2 = _SpyLexical(chunks, [(chunks[0], 1.5)], [(chunks[1], 0.8)])
        h_tfidf_only = LexicalDenseHybridRetriever(
            chunks,
            bm25_weight=0.0,
            tfidf_weight=1.0,
            dense_weight=0.0,
            lexical_retriever=lex_spy2,
        )
        hits_t = h_tfidf_only.retrieve("sparse attention", top_k=2)
        self.assertEqual(lex_spy2.bm25_calls, [])
        self.assertEqual(len(lex_spy2.tfidf_calls), 1)
        self.assertIs(hits_t[0][0], chunks[1])

    def test_real_lexical_dense_only_survival_tie_break_colliding_ids_and_prefix(self):
        # Identical chunk_ids across distinct docs + dense-only chunk lacking exact query term
        c0 = _chunk("dup_p1_c1", "Unmatched semantic paraphrase concept.", page=1, doc_sha="1" * 64)
        c1 = _chunk("dup_p1_c1", "Exact keyword sliding window attention.", page=2, doc_sha="2" * 64)
        extra_chunks = [_chunk(f"x{i}", f"filler text item {i}", page=i + 3) for i in range(10)]
        all_chunks = [c0, c1, *extra_chunks]

        emb = _DeterministicEmbedderDouble()
        wcfg = WindowConfig(direct_max_content_tokens=20, target_window_content_tokens=20, overlap_content_tokens=2)

        with tempfile.TemporaryDirectory() as td:
            cache = PassageEmbeddingCache(td, enabled=True)
            hybrid = LexicalDenseHybridRetriever(
                all_chunks,
                bm25_weight=1.0,
                tfidf_weight=1.0,
                dense_weight=1.0,
                candidate_depth=12,
                embedder=emb,
                window_config=wcfg,
                embedding_cache=cache,
            )
            # Lexical has zero match on c0 ("Unmatched semantic paraphrase concept.") for query "keyword"
            self.assertNotIn(c0, [c for c, _ in hybrid.lexical_retriever.retrieve_bm25("keyword", top_k=12)])
            # Dense puts c0 at rank 1 -> survives cleanly in hybrid union without lexical gate dropping it!
            diag10 = hybrid.retrieve_with_diagnostics("keyword", top_k=10)
            diag6 = hybrid.retrieve_with_diagnostics("keyword", top_k=6)
            self.assertIn(id(c0), [id(h.chunk) for h in diag10])
            self.assertIn(id(c1), [id(h.chunk) for h in diag10])
            # Prefix consistency top_k=6 == top_k=10[:6]
            self.assertEqual([id(h.chunk) for h in diag6], [id(h.chunk) for h in diag10[:6]])
            # Parent uniqueness
            self.assertEqual(len({id(h.chunk) for h in diag10}), len(diag10))

            # Per-call query instruction override propagates cleanly
            _ = hybrid.retrieve("keyword", top_k=6, use_query_instruction=False)
            self.assertEqual(emb.query_calls[-1], "keyword")
            _ = hybrid.retrieve("keyword", top_k=6)
            self.assertEqual(emb.query_calls[-1], "PREF: keyword")

            # Cache hits reused on second retriever with matching config
            emb2 = _DeterministicEmbedderDouble()
            hybrid2 = LexicalDenseHybridRetriever(
                all_chunks,
                candidate_depth=12,
                embedder=emb2,
                window_config=wcfg,
                embedding_cache=cache,
            )
            dstats = hybrid2.get_index_stats()["dense_stats"]
            self.assertEqual(dstats["cache_stats"]["hits"], len(all_chunks))
            self.assertEqual(dstats["cache_stats"]["inference_calls"], 0)
            self.assertEqual(emb2.passage_calls, [])

        # Inter-parent tie-breaking uses lowest parent_index strictly
        t0 = _chunk("same_id", "tie zero")
        t1 = _chunk("same_id", "tie one")
        spy_tie_lex = _SpyLexical([t0, t1], [(t1, 1.0), (t0, 1.0)], [])
        spy_tie_dense = _SpyDense(
            [t0, t1],
            [
                DenseRetrievalHit(t0, 0.8, 0, "w0", 0, "tie zero", 5),
                DenseRetrievalHit(t1, 0.7, 1, "w1", 0, "tie one", 5),
            ],
        )
        # t0: lex rank 2 + dense rank 1 = 1/62 + 1/61
        # t1: lex rank 1 + dense rank 2 = 1/61 + 1/62 -> exact float tie! Lowest parent_index (t0) wins!
        tie_hybrid = LexicalDenseHybridRetriever(
            [t0, t1],
            tfidf_weight=0.0,
            candidate_depth=2,
            lexical_retriever=spy_tie_lex,
            dense_retriever=spy_tie_dense,
        )
        tie_res = tie_hybrid.retrieve_with_diagnostics("tie", top_k=2)
        self.assertIs(tie_res[0].chunk, t0)
        self.assertIs(tie_res[1].chunk, t1)

    def test_references_empty_errors_and_no_fallback_on_dense_failure(self):
        ref = _chunk("r1", "citation", section="References")
        body = _chunk("b1", "empirical result", section="Results & Findings")

        # Empty & References-only skip neural model init
        emb_unused = _DeterministicEmbedderDouble()
        with tempfile.TemporaryDirectory() as td:
            r_only = LexicalDenseHybridRetriever(
                [ref],
                embedder=emb_unused,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_only.indexed_chunks, 0)
            self.assertEqual(r_only.excluded_references_chunks, 1)
            self.assertEqual(r_only.retrieve("citation", top_k=6), [])
            self.assertEqual(emb_unused.init_calls, 0)

            r_empty = LexicalDenseHybridRetriever(
                [],
                embedder=emb_unused,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_empty.retrieve("anything"), [])
            self.assertEqual(emb_unused.init_calls, 0)

            # Empty/whitespace query skips model init on populated corpus too
            r_mixed = LexicalDenseHybridRetriever(
                [ref, body],
                embedder=emb_unused,
                window_config=WindowConfig(direct_max_content_tokens=20, target_window_content_tokens=20, overlap_content_tokens=2),
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            calls_before = emb_unused.init_calls
            self.assertEqual(r_mixed.retrieve("   \n "), [])
            self.assertEqual(emb_unused.init_calls, calls_before)

            # top_k > candidate_depth rejected deterministically
            r_small_depth = LexicalDenseHybridRetriever(
                [body],
                candidate_depth=2,
                embedder=emb_unused,
                window_config=WindowConfig(direct_max_content_tokens=20, target_window_content_tokens=20, overlap_content_tokens=2),
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            with self.assertRaises(ValueError):
                r_small_depth.retrieve("result", top_k=3)

            # exclude_references=False retains References cleanly
            r_incl = LexicalDenseHybridRetriever(
                [ref, body],
                exclude_references=False,
                embedder=emb_unused,
                window_config=WindowConfig(direct_max_content_tokens=20, target_window_content_tokens=20, overlap_content_tokens=2),
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_incl.indexed_chunks, 2)
            self.assertIn(ref, [c for c, _ in r_incl.retrieve("citation", top_k=6)])

        # Injected sub-retriever with missing chunks rejected
        orphan = _chunk("orphan", "outside canonical corpus")
        with self.assertRaises(ValueError):
            LexicalDenseHybridRetriever(
                [body],
                lexical_retriever=_SpyLexical([orphan], [], []),
                dense_weight=0.0,
            )
        with self.assertRaises(ValueError):
            LexicalDenseHybridRetriever(
                [body],
                lexical_retriever=_SpyLexical([body], [], []),
                dense_retriever=_SpyDense([orphan], []),
            )

        # Invalid configuration values
        for bad_kw in [
            {"bm25_weight": -0.1},
            {"tfidf_weight": float("nan")},
            {"dense_weight": float("inf")},
            {"bm25_weight": True},
            {"bm25_weight": 0.0, "tfidf_weight": 0.0, "dense_weight": 0.0},
            {"rrf_constant": 0.0},
            {"rrf_constant": -10.0},
            {"rrf_constant": float("nan")},
            {"candidate_depth": 0},
            {"candidate_depth": True},
        ]:
            with self.assertRaises(ValueError, msg=f"bad_kw={bad_kw}"):
                LexicalDenseHybridRetriever([body], dense_weight=bad_kw.pop("dense_weight", 0.0), **bad_kw) if "dense_weight" in bad_kw else LexicalDenseHybridRetriever([body], dense_weight=0.0, **bad_kw)

        # Dense failure propagates cleanly without silent lexical fallback
        failing_dense = _SpyDense(
            [body], [], raise_exc=EmbeddingInferenceError("dense failed")
        )
        h_fail = LexicalDenseHybridRetriever(
            [body],
            lexical_retriever=_SpyLexical([body], [(body, 2.0)], [(body, 0.5)]),
            dense_retriever=failing_dense,
        )
        with self.assertRaises(EmbeddingInferenceError):
            h_fail.retrieve("empirical")

        failing_init_dense = _SpyDense(
            [body], [], raise_exc=ModelInitializationError("onnx missing")
        )
        h_fail_init = LexicalDenseHybridRetriever(
            [body],
            lexical_retriever=_SpyLexical([body], [(body, 2.0)], [(body, 0.5)]),
            dense_retriever=failing_init_dense,
        )
        with self.assertRaises(ModelInitializationError):
            h_fail_init.retrieve("empirical")

    def test_retrieve_candidate_pool_returns_full_union_without_truncation(self):
        # candidate_depth=2 across 3 active signals -> union has 5 unique parents (> candidate_depth=2)
        chunks = [_chunk(f"c{i}", f"chunk text {i}", page=i + 1) for i in range(6)]
        lex_spy = _SpyLexical(
            chunks,
            bm25_hits=[(chunks[0], 5.0), (chunks[1], 4.0), (chunks[5], 3.0)],
            tfidf_hits=[(chunks[2], 0.9), (chunks[3], 0.8)],
        )
        dense_hits = [
            DenseRetrievalHit(chunks[4], 0.95, 4, "c4__w0", 0, "dense 4", 10),
            DenseRetrievalHit(chunks[0], 0.90, 0, "c0__w1", 1, "dense 0", 12),
        ]
        dense_spy = _SpyDense(chunks, dense_hits)
        hybrid = LexicalDenseHybridRetriever(
            chunks,
            bm25_weight=1.0,
            tfidf_weight=1.0,
            dense_weight=3.0,
            candidate_depth=2,
            lexical_retriever=lex_spy,
            dense_retriever=dense_spy,
        )

        # Empty/whitespace query returns [] without calling sub-retrievers
        self.assertEqual(hybrid.retrieve_candidate_pool("  "), [])
        self.assertEqual(dense_spy.calls, [])

        pool = hybrid.retrieve_candidate_pool("test query")
        top2_diag = hybrid.retrieve_with_diagnostics("test query", top_k=2)
        top2_std = hybrid.retrieve("test query", top_k=2)

        # Pool is NOT truncated at candidate_depth=2 (contains all 5 union parents)
        self.assertEqual(len(pool), 5)
        self.assertEqual(len({id(h.chunk) for h in pool}), 5)
        # top_k=2 outputs match exact prefix of full pool + preserve original identities
        self.assertEqual([id(h.chunk) for h in top2_diag], [id(h.chunk) for h in pool[:2]])
        self.assertEqual([(id(c), s) for c, s in top2_std], [(id(h.chunk), h.score) for h in pool[:2]])


if __name__ == "__main__":
    unittest.main()
