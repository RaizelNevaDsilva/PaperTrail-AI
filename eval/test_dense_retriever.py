"""
Deterministic unit tests for utils/dense_retriever.py.

Uses synthetic normalized vectors, synthetic ParsedChunks, and injected
BaseTextEmbedder test doubles so zero downloads or neural runs occur.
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

from utils.dense_retriever import DenseChunkRetriever, DenseRetrievalHit
from utils.embedding_cache import PassageEmbeddingCache
from utils.embedding_windows import WindowConfig
from utils.embeddings import (
    BaseTextEmbedder,
    EmbeddingInferenceError,
    EmbeddingModelConfig,
    EmbeddingValidationError,
    ModelInitializationError,
    TokenBudgetExceededError,
)
from utils.pdf_parser import ParsedChunk


class _ControlledDenseDouble(BaseTextEmbedder):
    """Injected BaseTextEmbedder test double with programmable vectors & errors."""

    def __init__(
        self,
        passage_map: dict[str, np.ndarray],
        query_map: dict[str, np.ndarray],
        *,
        dim: int = 4,
        max_tokens: int = 20,
        use_query_instruction: bool = True,
        norm_tolerance: float = 1e-4,
    ) -> None:
        self._cfg = EmbeddingModelConfig(
            model_name="mock-dense",
            hf_repo="mock/dense",
            revision="r1",
            model_file="mock.onnx",
            precision="fp32",
            embedding_dim=dim,
            max_tokens=max_tokens,
            query_instruction="PREFIX: ",
            use_query_instruction=use_query_instruction,
            cache_dir=Path("/tmp/mock-dense-cache"),
            norm_tolerance=norm_tolerance,
        )
        self.passage_map = passage_map
        self.query_map = query_map
        self.init_count = 0
        self.token_calls = 0
        self.query_calls = []
        self.passage_calls = []
        self.raise_init = False
        self.raise_inference = False

    @property
    def config(self) -> EmbeddingModelConfig:
        return self._cfg

    def count_tokens(
        self,
        text: str,
        *,
        is_query: bool = False,
        use_query_instruction: bool | None = None,
    ) -> int:
        self.token_calls += 1
        if not text:
            return 2
        words = len(text.split())
        if is_query:
            apply_p = self._cfg.use_query_instruction if use_query_instruction is None else bool(use_query_instruction)
            return words + 2 + (1 if apply_p else 0)
        return words + 2

    def embed_query(
        self,
        text: str,
        *,
        use_query_instruction: bool | None = None,
    ) -> np.ndarray:
        if self.count_tokens(text, is_query=True, use_query_instruction=use_query_instruction) > self._cfg.max_tokens:
            raise TokenBudgetExceededError("Query exceeds max_tokens")
        if self.raise_init:
            raise ModelInitializationError("Simulated model init failure")
        if self.raise_inference:
            raise EmbeddingInferenceError("Simulated query inference failure")
        self.init_count = 1
        apply_p = self._cfg.use_query_instruction if use_query_instruction is None else bool(use_query_instruction)
        prepared = f"{self._cfg.query_instruction}{text.strip()}" if apply_p else text.strip()
        self.query_calls.append(prepared)
        return self.query_map[prepared]

    def embed_passages(self, texts, batch_size: int | None = None) -> np.ndarray:
        if self.raise_init:
            raise ModelInitializationError("Simulated model init failure")
        if self.raise_inference:
            raise EmbeddingInferenceError("Simulated passage inference failure")
        self.init_count = 1
        batch = list(texts)
        self.passage_calls.append(batch)
        if not batch:
            return np.empty((0, self._cfg.embedding_dim), dtype=np.float32)
        return np.stack([self.passage_map[t] for t in batch], axis=0).astype(np.float32)

    def get_metadata(self):
        return {
            "model_name": self._cfg.model_name,
            "model_initialized": self.init_count > 0,
        }


def _vec(arr) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _chunk(cid: str, text: str, *, page: int = 1, section: str = "Methodology", doc_sha: str = "a" * 64) -> ParsedChunk:
    return ParsedChunk(
        chunk_id=cid,
        paper_title="Test Paper",
        section=section,
        page_number=page,
        text=text,
        doc_sha256=doc_sha,
    )


class TestDenseChunkRetriever(unittest.TestCase):
    def test_cosine_ranking_maxsim_negative_scores_and_diagnostics_parity(self):
        # q = [1, 0, 0, 0]
        # Parent 0 (short, negative sim): [-0.5, sqrt(0.75), 0, 0] -> -0.5
        # Parent 1 (split into 2 windows):
        #   w0 = "w1 first low." -> [0.1, sqrt(0.99), 0, 0] -> 0.1
        #   w1 = "w1 second high." -> [0.9, sqrt(0.19), 0, 0] -> 0.9  (MaxSim picks w1 = 0.9!)
        # Parent 2 (higher negative sim than Parent 0): [-0.2, sqrt(0.96), 0, 0] -> -0.2
        c0 = _chunk("c0", "neg low.", page=1)
        c1 = _chunk("c1", "win one low. win two high.", page=2)
        c2 = _chunk("c2", "neg higher.", page=3)

        p_map = {
            "neg low.": _vec([-0.5, np.sqrt(0.75), 0.0, 0.0]),
            "win one low.": _vec([0.1, np.sqrt(0.99), 0.0, 0.0]),
            "win two high.": _vec([0.9, np.sqrt(0.19), 0.0, 0.0]),
            "neg higher.": _vec([-0.2, np.sqrt(0.96), 0.0, 0.0]),
        }
        q_map = {"PREFIX: find": _vec([1.0, 0.0, 0.0, 0.0])}
        emb = _ControlledDenseDouble(p_map, q_map, max_tokens=20)
        wcfg = WindowConfig(direct_max_content_tokens=3, target_window_content_tokens=3, overlap_content_tokens=0)

        with tempfile.TemporaryDirectory() as td:
            ret = DenseChunkRetriever(
                [c0, c1, c2],
                embedder=emb,
                window_config=wcfg,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(len(ret.windows), 4)
            hits = ret.retrieve("find", top_k=6)
            diag = ret.retrieve_with_diagnostics("find", top_k=6)

            # Parity & original ParsedChunk identity
            self.assertEqual(len(hits), 3)
            self.assertEqual([(id(c), s) for c, s in hits], [(id(d.chunk), d.score) for d in diag])
            self.assertIs(diag[0].chunk, c1)
            self.assertIs(diag[1].chunk, c2)
            self.assertIs(diag[2].chunk, c0)

            # MaxSim chose w1 ("win two high.") for c1, and preserved negative scores (-0.2 > -0.5)
            self.assertIsInstance(diag[0], DenseRetrievalHit)
            self.assertEqual(diag[0].best_window_index, 1)
            self.assertEqual(diag[0].best_window_text, "win two high.")
            self.assertAlmostEqual(diag[0].score, 0.9, places=5)
            self.assertAlmostEqual(diag[1].score, -0.2, places=5)
            self.assertAlmostEqual(diag[2].score, -0.5, places=5)

    def test_float32_boundary_rounding_threshold_and_prefix_consistency(self):
        # Craft slight >1.0 norm within 1e-4 tolerance so dot product is ~1.00008 -> clipped to 1.0
        slightly_gt1 = np.array([1.00004, 0.0, 0.0, 0.0], dtype=np.float32)
        slightly_lt_neg1 = np.array([-1.00004, 0.0, 0.0, 0.0], dtype=np.float32)
        chunks = [_chunk(f"c{i}", f"text{i}", page=i + 1) for i in range(10)]
        p_map = {f"text{i}": _vec([1.0 - 0.1 * i, 0.5, 0.0, 0.0]) for i in range(10)}
        p_map["text0"] = slightly_gt1
        p_map["text9"] = slightly_lt_neg1
        q_map = {
            "PREFIX: q": np.array([1.00004, 0.0, 0.0, 0.0], dtype=np.float32),
            "q": _vec([0.0, 1.0, 0.0, 0.0]),
        }
        emb = _ControlledDenseDouble(p_map, q_map, max_tokens=20, norm_tolerance=1e-4)
        wcfg = WindowConfig(direct_max_content_tokens=10, target_window_content_tokens=10, overlap_content_tokens=0)

        with tempfile.TemporaryDirectory() as td:
            ret = DenseChunkRetriever(
                chunks,
                embedder=emb,
                window_config=wcfg,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            diag_all = ret.retrieve_with_diagnostics("q", top_k=10)
            self.assertAlmostEqual(diag_all[0].score, 1.0, places=7)
            self.assertLessEqual(diag_all[0].score, 1.0)
            self.assertGreaterEqual(diag_all[-1].score, -1.0)

            # Threshold min_score=1.0 succeeds cleanly after clipping 1.00008 -> 1.0
            thresh = ret.retrieve("q", top_k=10, min_score=1.0)
            self.assertEqual(len(thresh), 1)
            self.assertIs(thresh[0][0], chunks[0])

            # top_k=6 == top_k=10[:6] strictly
            top6 = ret.retrieve("q", top_k=6)
            top10 = ret.retrieve("q", top_k=10)
            self.assertEqual([id(c) for c, _ in top6], [id(c) for c, _ in top10[:6]])

            # Per-call query instruction override without re-initializing model
            self.assertEqual(emb.init_count, 1)
            raw_hits = ret.retrieve("q", top_k=3, use_query_instruction=False)
            self.assertEqual(emb.init_count, 1)
            self.assertEqual(emb.query_calls[-1], "q")
            self.assertEqual(len(raw_hits), 3)

    def test_tie_breaking_intra_parent_and_inter_parent_and_colliding_chunk_ids(self):
        # Two distinct chunks sharing identical chunk_id="p1_c1" across different docs
        c_a = _chunk("p1_c1", "same0", doc_sha="1" * 64)
        c_b = _chunk("p1_c1", "win0. win1.", doc_sha="2" * 64)
        # All equal vectors -> exact score tie across c_a & c_b AND across w0 & w1 in c_b
        unit = _vec([1.0, 0.0, 0.0, 0.0])
        emb = _ControlledDenseDouble(
            {"same0": unit, "win0.": unit, "win1.": unit},
            {"PREFIX: tie": unit},
            max_tokens=20,
        )
        wcfg = WindowConfig(direct_max_content_tokens=1, target_window_content_tokens=1, overlap_content_tokens=0)

        with tempfile.TemporaryDirectory() as td:
            ret = DenseChunkRetriever(
                [c_a, c_b],
                embedder=emb,
                window_config=wcfg,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            diag = ret.retrieve_with_diagnostics("tie", top_k=6)
            self.assertEqual(len(diag), 2)
            # Lowest parent_index wins inter-parent tie (c_a at index 0, c_b at index 1)
            self.assertIs(diag[0].chunk, c_a)
            self.assertIs(diag[1].chunk, c_b)
            # Lowest window_index (0) wins intra-parent tie in c_b
            self.assertEqual(diag[1].best_window_index, 0)
            self.assertEqual(diag[1].best_window_text, "win0.")

    def test_references_policy_empty_corpus_and_empty_query_skip_model_init(self):
        ref_only = [_chunk("r1", "bibliography entry", section="References")]
        body = _chunk("b1", "body finding", section="Results & Findings")
        unit = _vec([1.0, 0.0, 0.0, 0.0])

        # 1. References-only corpus with default exclude_references=True never touches model
        emb_ref = _ControlledDenseDouble({"bibliography entry": unit}, {"PREFIX: q": unit})
        with tempfile.TemporaryDirectory() as td:
            r_only = DenseChunkRetriever(
                ref_only,
                embedder=emb_ref,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_only.total_parsed_chunks, 1)
            self.assertEqual(r_only.indexed_chunks, 0)
            self.assertEqual(r_only.excluded_references_chunks, 1)
            self.assertEqual(r_only.retrieve("q"), [])
            self.assertEqual(emb_ref.init_count, 0)
            self.assertEqual(emb_ref.token_calls, 0)

        # 2. Empty corpus never touches model
        emb_empty = _ControlledDenseDouble({}, {})
        with tempfile.TemporaryDirectory() as td:
            r_empty = DenseChunkRetriever(
                [],
                embedder=emb_empty,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_empty.retrieve("q"), [])
            self.assertEqual(emb_empty.init_count, 0)

        # 3. References retained when exclude_references=False; empty query skips model init
        emb_mixed = _ControlledDenseDouble(
            {"bibliography entry": unit, "body finding": unit},
            {"PREFIX: q": unit},
        )
        wcfg_small = WindowConfig(
            direct_max_content_tokens=10,
            target_window_content_tokens=10,
            overlap_content_tokens=0,
        )
        with tempfile.TemporaryDirectory() as td:
            r_excl = DenseChunkRetriever(
                [ref_only[0], body],
                embedder=emb_mixed,
                window_config=wcfg_small,
                exclude_references=True,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_excl.indexed_chunks, 1)
            # Empty/whitespace query does NOT invoke embed_query
            prev_queries = len(emb_mixed.query_calls)
            self.assertEqual(r_excl.retrieve("   \n\t "), [])
            self.assertEqual(len(emb_mixed.query_calls), prev_queries)

            r_incl = DenseChunkRetriever(
                [ref_only[0], body],
                embedder=emb_mixed,
                window_config=wcfg_small,
                exclude_references=False,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_incl.indexed_chunks, 2)
            self.assertEqual(r_incl.excluded_references_chunks, 0)
            incl_hits = r_incl.retrieve("q", top_k=6)
            self.assertIn(ref_only[0], [h[0] for h in incl_hits])

    def test_cache_reuse_across_retrievers_and_error_handling(self):
        chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
        p_map = {"alpha": _vec([1.0, 0.0, 0.0, 0.0]), "beta": _vec([0.0, 1.0, 0.0, 0.0])}
        q_map = {"PREFIX: alpha": _vec([1.0, 0.0, 0.0, 0.0])}
        wcfg = WindowConfig(direct_max_content_tokens=10, target_window_content_tokens=10, overlap_content_tokens=0)

        with tempfile.TemporaryDirectory() as td:
            cache = PassageEmbeddingCache(td, enabled=True)
            emb1 = _ControlledDenseDouble(p_map, q_map, max_tokens=20)
            r1 = DenseChunkRetriever(chunks, embedder=emb1, window_config=wcfg, embedding_cache=cache)
            self.assertEqual(r1.get_index_stats()["cache_stats"]["misses"], 2)
            self.assertEqual(r1.get_index_stats()["cache_stats"]["inference_calls"], 1)

            emb2 = _ControlledDenseDouble(p_map, q_map, max_tokens=20)
            r2 = DenseChunkRetriever(chunks, embedder=emb2, window_config=wcfg, embedding_cache=cache)
            stats2 = r2.get_index_stats()
            self.assertEqual(stats2["cache_stats"]["hits"], 2)
            self.assertEqual(stats2["cache_stats"]["misses"], 0)
            self.assertEqual(stats2["cache_stats"]["inference_calls"], 0)
            self.assertEqual(emb2.passage_calls, [])
            np.testing.assert_array_equal(r1.window_matrix, r2.window_matrix)

            # Invalid top_k / min_score / non-str / oversized queries
            for bad_k in (0, -3, True, "6"):
                with self.assertRaises(ValueError):
                    r1.retrieve("alpha", top_k=bad_k)  # type: ignore[arg-type]
            for bad_thresh in (float("nan"), float("inf"), -1.1, 1.1, True, "0.5"):
                with self.assertRaises(ValueError):
                    r1.retrieve("alpha", min_score=bad_thresh)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                r1.retrieve(None)  # type: ignore[arg-type]
            with self.assertRaises(TokenBudgetExceededError):
                r1.retrieve(" ".join(["tok"] * 25))

            # Query vector validation failures
            for bad_q in [
                np.ones(3, dtype=np.float32),
                np.array([np.nan, 0, 0, 0], dtype=np.float32),
                np.zeros(4, dtype=np.float32),
                np.array([2.5, 0, 0, 0], dtype=np.float32),
            ]:
                emb1.query_map["PREFIX: bad"] = bad_q
                with self.assertRaises(EmbeddingValidationError):
                    r1.retrieve("bad")

            # Model init and inference failures propagate without lexical fallback
            emb_fail_init = _ControlledDenseDouble(p_map, q_map)
            emb_fail_init.raise_init = True
            with self.assertRaises(ModelInitializationError):
                DenseChunkRetriever(chunks, embedder=emb_fail_init, window_config=wcfg, embedding_cache=PassageEmbeddingCache(td, enabled=False))

            emb_fail_q = _ControlledDenseDouble(p_map, q_map, max_tokens=20)
            r_fail_q = DenseChunkRetriever(chunks, embedder=emb_fail_q, window_config=wcfg, embedding_cache=PassageEmbeddingCache(td, enabled=False))
            emb_fail_q.raise_inference = True
            with self.assertRaises(EmbeddingInferenceError):
                r_fail_q.retrieve("alpha")


if __name__ == "__main__":
    unittest.main()
