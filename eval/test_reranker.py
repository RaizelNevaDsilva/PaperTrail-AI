"""
Deterministic unit tests for utils/reranker.py (`FastEmbedCrossEncoder`,
adaptive evidence-preserving pair windowing, and `RerankedChunkRetriever`).

Uses injected test doubles, synthetic local artifact caches, and synthetic
logits; performs zero network calls or HF downloads.
"""

import hashlib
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
from utils.embedding_windows import EmbeddingWindow, TableWindowingError, WindowConfig
from utils.embeddings import (
    BaseTextEmbedder,
    EmbeddingModelConfig,
    ModelInitializationError,
)
from utils.hybrid_retriever import HybridRetrievalHit, LexicalDenseHybridRetriever
from utils.pdf_parser import ParsedChunk
from utils.reranker import (
    BaseCrossEncoder,
    CrossEncoderInferenceError,
    CrossEncoderModelConfig,
    CrossEncoderTokenBudgetError,
    CrossEncoderValidationError,
    FastEmbedCrossEncoder,
    MissingCrossEncoderCacheError,
    RerankedChunkRetriever,
    RerankRetrievalHit,
)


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
        paper_title="Paper A" if doc_sha.startswith("a") else "Paper B",
        section=section,
        page_number=page,
        text=text,
        is_table=is_table,
        doc_sha256=doc_sha,
    )


class _SpyWordTokenizer:
    """Whitespace pair-tokenizer double tracking truncation/padding reset calls."""

    def __init__(self, special_pair_tokens: int = 3):
        self.special_pair_tokens = special_pair_tokens
        self.no_trunc_called = False
        self.no_pad_called = False
        self.encode_calls = []

    def no_truncation(self):
        self.no_trunc_called = True

    def no_padding(self):
        self.no_pad_called = True

    def encode(self, query: str, passage: str):
        self.encode_calls.append((query, passage))
        q_toks = query.split()
        p_toks = passage.split()
        ids = list(range(len(q_toks) + len(p_toks) + self.special_pair_tokens))
        return type("Enc", (), {"ids": ids})()


class _FakeEmbedderDouble(BaseTextEmbedder):
    def __init__(self, *, max_tokens: int = 128):
        self._cfg = EmbeddingModelConfig(
            model_name="mock-bge",
            hf_repo="mock/bge",
            revision="r1",
            model_file="m.onnx",
            precision="fp16",
            embedding_dim=4,
            max_tokens=max_tokens,
            query_instruction="Represent this sentence for searching relevant passages: ",
            use_query_instruction=True,
            cache_dir=Path("/tmp/nonexistent"),
        )
        self.init_calls = 0
        self.query_calls = []

    @property
    def config(self):
        return self._cfg

    def count_tokens(self, text: str, *, is_query: bool = False, use_query_instruction=None) -> int:
        return len(text.split()) + (3 if is_query else 2)

    def embed_query(self, text: str, *, use_query_instruction=None) -> np.ndarray:
        self.init_calls += 1
        eff = self._cfg.use_query_instruction if use_query_instruction is None else bool(use_query_instruction)
        prepped = f"{self._cfg.query_instruction}{text.strip()}" if eff else text.strip()
        self.query_calls.append(prepped)
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def embed_passages(self, texts, batch_size=None) -> np.ndarray:
        self.init_calls += 1
        rows = []
        for idx, _ in enumerate(texts):
            v = np.array([1.0 / (idx + 1), float(idx + 1), 0.1, 0.0], dtype=np.float32)
            rows.append((v / np.linalg.norm(v)).astype(np.float32))
        return np.stack(rows, axis=0) if rows else np.empty((0, 4), dtype=np.float32)

    def get_metadata(self):
        return {"model_name": self._cfg.model_name, "model_initialized": self.init_calls > 0}


class _SpyCrossEncoderDouble(BaseCrossEncoder):
    """Deterministic cross-encoder double supporting custom scoring & negative logits."""

    def __init__(
        self,
        *,
        max_tokens: int = 32,
        batch_size: int = 8,
        scorer=None,
        special_pair_tokens: int = 3,
    ):
        self._cfg = CrossEncoderModelConfig(
            model_name="Xenova/ms-marco-MiniLM-L-6-v2",
            hf_repo="Xenova/ms-marco-MiniLM-L-6-v2",
            revision="mock-rev",
            model_file="onnx/model.onnx",
            precision="fp32",
            max_tokens=max_tokens,
            default_batch_size=batch_size,
        )
        self._scorer = scorer or (lambda q, p: -1.0)
        self.special_pair_tokens = special_pair_tokens
        self.calls = []
        self.init_count = 0

    @property
    def config(self) -> CrossEncoderModelConfig:
        return self._cfg

    def count_pair_tokens(self, query: str, passage: str) -> int:
        return len(query.split()) + len(passage.split()) + self.special_pair_tokens

    def score_pairs(self, pairs, *, batch_size=None):
        self.init_count += 1
        pair_list = [(q.strip(), p.strip()) for q, p in pairs]
        self.calls.append((pair_list, batch_size))
        out = []
        for idx, (q, p) in enumerate(pair_list):
            if self.count_pair_tokens(q, p) > self._cfg.max_tokens:
                raise CrossEncoderTokenBudgetError(f"Pair {idx} exceeds {self._cfg.max_tokens}")
            out.append(float(self._scorer(q, p)))
        return out

    def get_metadata(self):
        return {"model_name": self._cfg.model_name, "model_initialized": self.init_count > 0}


class _SpyLexical:
    def __init__(self, chunks, bm25_hits, tfidf_hits):
        self.chunks = list(chunks)
        self._bm25 = bm25_hits
        self._tfidf = tfidf_hits

    def retrieve_bm25(self, query, top_k=None):
        return list(self._bm25[:top_k] if top_k is not None else self._bm25)

    def retrieve_tfidf(self, query, top_k=None):
        return list(self._tfidf[:top_k] if top_k is not None else self._tfidf)


class _SpyDense:
    def __init__(self, chunks, windows, dense_hits, *, raise_exc=None):
        self.chunks = list(chunks)
        self.windows = list(windows)
        self._hits = list(dense_hits)
        self.raise_exc = raise_exc
        self.calls = []

    def retrieve_with_diagnostics(self, query, top_k=6, *, use_query_instruction=None, min_score=None):
        self.calls.append((query, top_k, use_query_instruction))
        if self.raise_exc is not None:
            raise self.raise_exc
        return list(self._hits[:top_k])

    def get_index_stats(self):
        return {"retriever_class": "SpyDense"}


class TestFastEmbedCrossEncoder(unittest.TestCase):
    def _create_fake_snapshot(self, root: Path, *, onnx_bytes=b"fake-onnx", tok_bytes=b"fake-tok"):
        snap = (
            root
            / "models--Xenova--ms-marco-MiniLM-L-6-v2"
            / "snapshots"
            / "rev123"
        )
        (snap / "onnx").mkdir(parents=True, exist_ok=True)
        (snap / "onnx" / "model.onnx").write_bytes(onnx_bytes)
        (snap / "tokenizer.json").write_bytes(tok_bytes)
        return (
            snap,
            hashlib.sha256(onnx_bytes).hexdigest(),
            hashlib.sha256(tok_bytes).hexdigest(),
        )

    def test_lazy_init_fingerprint_memoization_and_digest_validation(self):
        with tempfile.TemporaryDirectory() as td:
            cache_root = Path(td)
            snap, onnx_sha, tok_sha = self._create_fake_snapshot(cache_root)
            tok_spy = _SpyWordTokenizer(special_pair_tokens=3)
            model_inits = []

            class _FakeFE:
                def __init__(self, **kw):
                    model_inits.append(kw)
                    self.model = type("M", (), {"_model_dir": str(snap)})()

                def rerank_pairs(self, pairs, batch_size=8):
                    # Verify non-empty ordered batch inference and negative logits preservation
                    return [-0.25 if "neg" in p else 2.5 for _, p in pairs]

            ce = FastEmbedCrossEncoder(
                revision="rev123",
                cache_dir=cache_root,
                default_batch_size=8,
                expected_model_sha256=onnx_sha,
                expected_tokenizer_sha256=tok_sha,
                _model_factory=lambda cfg: _FakeFE(),
                _tokenizer_factory=lambda path: tok_spy,
            )

            # Empty pairs list returns [] cleanly without initializing tokenizer or ONNX
            self.assertEqual(ce.score_pairs([]), [])
            self.assertFalse(ce.get_metadata()["model_initialized"])
            self.assertFalse(ce.get_metadata()["tokenizer_initialized"])

            # Hash computation memoized once per instance across repeated calls
            hash_calls = 0
            orig_sha = FastEmbedCrossEncoder._sha256_file

            def _counting_sha(path):
                nonlocal hash_calls
                hash_calls += 1
                return orig_sha(path)

            ce._sha256_file = _counting_sha  # type: ignore[method-assign]
            fp1 = ce.get_artifact_fingerprint()
            fp2 = ce.get_artifact_fingerprint()
            self.assertEqual(fp1, fp2)
            self.assertEqual(hash_calls, 2)  # onnx/model.onnx + tokenizer.json hashed once total
            self.assertIn(onnx_sha, fp1)
            self.assertIn(tok_sha, fp1)

            # Tokenizer is configured with no_truncation() & no_padding() and includes 3 special tokens
            self.assertEqual(ce.count_pair_tokens("two words", "three word passage"), 8)
            self.assertTrue(tok_spy.no_trunc_called)
            self.assertTrue(tok_spy.no_pad_called)
            self.assertFalse(ce.get_metadata()["model_initialized"])

            # Scoring batch preserves order & handles negative logits without sigmoid
            scores = ce.score_pairs([("q", "neg passage"), ("q", "pos passage")])
            self.assertEqual(scores, [-0.25, 2.5])
            self.assertTrue(ce.get_metadata()["model_initialized"])
            # Fingerprint does NOT re-hash across queries when _model_dir matches resolved snapshot
            _ = ce.get_artifact_fingerprint()
            self.assertEqual(hash_calls, 2)

            # Mismatched expected SHA fails cleanly
            ce_bad = FastEmbedCrossEncoder(
                revision="rev123",
                cache_dir=cache_root,
                expected_model_sha256="0" * 64,
            )
            with self.assertRaises(CrossEncoderValidationError):
                ce_bad.get_artifact_fingerprint()

    def test_missing_cache_oversized_inputs_and_invalid_logits(self):
        with tempfile.TemporaryDirectory() as empty_td:
            ce_missing = FastEmbedCrossEncoder(cache_dir=empty_td, local_files_only=True)
            with self.assertRaises(MissingCrossEncoderCacheError):
                ce_missing.count_pair_tokens("hello", "world")
            with self.assertRaises(MissingCrossEncoderCacheError):
                ce_missing.score_pairs([("hello", "world")])

        tok_spy = _SpyWordTokenizer(special_pair_tokens=3)
        ce_strict = FastEmbedCrossEncoder(
            max_tokens=10,
            _model_factory=lambda cfg: type(
                "BadFE",
                (),
                {"rerank_pairs": staticmethod(lambda pairs, batch_size=8: [float("nan") for _ in pairs])},
            )(),
            _tokenizer_factory=lambda path: tok_spy,
        )
        # 5 query + 4 passage + 3 special = 12 > 10 -> rejected BEFORE calling ONNX
        with self.assertRaises(CrossEncoderTokenBudgetError):
            ce_strict.score_pairs([("one two three four five", "p1 p2 p3 p4")])

        # Non-finite logits raise CrossEncoderValidationError
        with self.assertRaises(CrossEncoderValidationError):
            ce_strict.score_pairs([("one", "two")])

        # Count mismatch raises CrossEncoderValidationError
        ce_mismatch = FastEmbedCrossEncoder(
            _model_factory=lambda cfg: type(
                "ShortFE",
                (),
                {"rerank_pairs": staticmethod(lambda pairs, batch_size=8: [1.0])},
            )(),
            _tokenizer_factory=lambda path: tok_spy,
        )
        with self.assertRaises(CrossEncoderValidationError):
            ce_mismatch.score_pairs([("q", "p1"), ("q", "p2")])

        # Inference runtime failure propagates as CrossEncoderInferenceError
        ce_err = FastEmbedCrossEncoder(
            _model_factory=lambda cfg: type(
                "ErrFE",
                (),
                {"rerank_pairs": staticmethod(lambda pairs, batch_size=8: (_ for _ in ()).throw(RuntimeError("ort boom")))},
            )(),
            _tokenizer_factory=lambda path: tok_spy,
        )
        with self.assertRaises(CrossEncoderInferenceError):
            ce_err.score_pairs([("q", "p1")])


class TestRerankedChunkRetriever(unittest.TestCase):
    def test_empty_queries_and_empty_corpora_leave_models_uninitialized(self):
        ref_only = [_chunk("r1", "citation", section="References")]
        emb_unused = _FakeEmbedderDouble()
        rer_unused = _SpyCrossEncoderDouble(max_tokens=64)

        with tempfile.TemporaryDirectory() as td:
            r_empty = RerankedChunkRetriever(
                [],
                embedder=emb_unused,
                reranker=rer_unused,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_empty.retrieve("attention", top_k=6), [])
            self.assertEqual(emb_unused.init_calls, 0)
            self.assertEqual(rer_unused.init_count, 0)

            r_refs = RerankedChunkRetriever(
                ref_only,
                embedder=emb_unused,
                reranker=rer_unused,
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
            )
            self.assertEqual(r_refs.indexed_chunks, 0)
            self.assertEqual(r_refs.retrieve("citation", top_k=6), [])
            self.assertEqual(emb_unused.init_calls, 0)
            self.assertEqual(rer_unused.init_count, 0)

            body = [_chunk("b1", "sparse attention transformers mechanism")]
            wcfg = WindowConfig(direct_max_content_tokens=30, target_window_content_tokens=20, overlap_content_tokens=4)
            cache = PassageEmbeddingCache(td, enabled=True)
            # Pre-populate cache to isolate query-time initialization check
            _ = cache.embed_texts([w.text for w in []], emb_unused)
            r_pop = RerankedChunkRetriever(
                body,
                embedder=emb_unused,
                window_config=wcfg,
                reranker=rer_unused,
                embedding_cache=cache,
            )
            calls_after_build = emb_unused.init_calls
            self.assertEqual(r_pop.retrieve("   \n\t ", top_k=6), [])
            self.assertEqual(emb_unused.init_calls, calls_after_build)
            self.assertEqual(rer_unused.init_count, 0)

    def test_multi_window_reuse_lexical_only_and_adaptive_table_preserves_trailing_notes(self):
        # Parent c0: prebuilt 2 BGE windows (dense hit chose w0, BUT exact answer lives in w1!).
        # Ensures RerankedChunkRetriever scores ALL prebuilt windows via id(parent_chunk), NOT best_window_text!
        c0 = _chunk("dup_p2_c1", "intro decoy sentence. gold scientific fact.", page=2, doc_sha="a" * 64)
        # Parent c1: colliding chunk_id across distinct doc + lexical-only (NO prebuilt windows in dense spy)
        c1 = _chunk("dup_p2_c1", "lexical exact sparse match without dense window", page=5, doc_sha="b" * 64)
        # Parent c2: oversized table needing adaptive re-windowing + preserves headers & trailing notes!
        table_text = (
            "Table 4: Dev Benchmark\n"
            "| Model | Accuracy | Latency |\n"
            "| --- | --- | --- |\n"
            "| Baseline | 71.2 | 12ms |\n"
            "| MidTierA | 78.4 | 13ms |\n"
            "| MidTierB | 80.1 | 14ms |\n"
            "| PaperTrail | 89.4 | 15ms |\n"
            "Note: Measured with batch size 1."
        )
        c2 = _chunk("t4_p7", table_text, page=7, is_table=True, doc_sha="a" * 64)

        w0_c0 = EmbeddingWindow("a"*12 + "_dup_p2_c1__w0", c0.chunk_id, c0.doc_sha256, c0.paper_title, c0.page_number, c0.section, False, 0, "intro decoy sentence.", 5, c0)
        w1_c0 = EmbeddingWindow("a"*12 + "_dup_p2_c1__w1", c0.chunk_id, c0.doc_sha256, c0.paper_title, c0.page_number, c0.section, False, 1, "gold scientific fact.", 5, c0)
        # Oversized prebuilt BGE window (~55 tokens > max_tokens=45) -> triggers adaptive re-windowing!
        w0_c2_big = EmbeddingWindow("a"*12 + "_t4_p7__w0", c2.chunk_id, c2.doc_sha256, c2.paper_title, c2.page_number, c2.section, True, 0, table_text, 55, c2)

        lex_spy = _SpyLexical(
            [c0, c1, c2],
            bm25_hits=[(c1, 6.0), (c2, 4.0)],
            tfidf_hits=[(c1, 0.8), (c2, 0.5)],
        )
        # Duplicate Stage-1 entry shouldn't appear twice even if injected hybrid pool returns duplicates
        dense_spy = _SpyDense(
            [c0, c1, c2],
            windows=[w0_c0, w1_c0, w0_c2_big],  # note: NO window for lexical-only c1!
            dense_hits=[
                DenseRetrievalHit(c0, 0.88, 0, w0_c0.window_id, 0, w0_c0.text, 5),
                DenseRetrievalHit(c2, 0.77, 2, w0_c2_big.window_id, 0, w0_c2_big.text, 55),
            ],
        )
        hybrid = LexicalDenseHybridRetriever(
            [c0, c1, c2],
            bm25_weight=1.0,
            tfidf_weight=1.0,
            dense_weight=3.0,
            candidate_depth=2,  # candidate_depth < 3 union size -> ensures full union retrieval!
            lexical_retriever=lex_spy,
            dense_retriever=dense_spy,
        )

        # Negative logits for everyone except c0's second window w1 and table c2 PaperTrail row + Note
        def _scorer(q: str, p: str) -> float:
            # Verify raw query (NO BGE prefix!)
            assert not q.startswith("Represent this sentence"), f"Prefix leaked into cross-encoder: {q!r}"
            if "gold scientific fact" in p:
                return -0.15  # still negative logit, highest overall!
            if "PaperTrail | 89.4" in p and "| Model | Accuracy | Latency |" in p:
                return -0.45
            if "lexical exact" in p:
                return -1.20
            return -5.50

        # max_tokens=45, query "query words" = 2 words -> overhead 5 -> remaining=40, target=30
        ce_spy = _SpyCrossEncoderDouble(max_tokens=45, batch_size=8, scorer=_scorer)
        reranked = RerankedChunkRetriever(
            [c0, c1, c2],
            hybrid_retriever=hybrid,
            reranker=ce_spy,
            min_passage_tokens=8,
        )

        hits = reranked.retrieve_with_diagnostics("query words", top_k=3)
        std = reranked.retrieve("query words", top_k=3)

        # Parity & single-call check (1 call each above -> 2 total score_pairs calls)
        self.assertEqual([(id(h.chunk), h.score) for h in hits], [(id(c), s) for c, s in std])
        self.assertEqual(ce_spy.init_count, 2)

        # c0 wins via its w1 window (NOT best_dense_window w0!) with negative logit -0.15
        self.assertIs(hits[0].chunk, c0)
        self.assertAlmostEqual(hits[0].score, -0.15, places=6)
        self.assertEqual(hits[0].best_rerank_window_index, 1)
        self.assertEqual(hits[0].best_rerank_window_id, w1_c0.window_id)
        self.assertEqual(hits[0].best_dense_window_index, 0)
        self.assertEqual(hits[0].scored_window_count, 2)
        self.assertEqual(hits[0].rerank_window_source, "prebuilt_bge_reused")
        self.assertEqual(hits[0].best_rerank_pair_token_count, 8)  # 2 q + 3 p + 3 special = 8

        # c2 adaptively re-windowed table keeps header + PaperTrail row, winning 2nd (-0.45),
        # and trailing notes are preserved across scored table windows!
        self.assertIs(hits[1].chunk, c2)
        self.assertAlmostEqual(hits[1].score, -0.45, places=6)
        self.assertEqual(hits[1].rerank_window_source, "adaptive_rewindowed")
        self.assertIn("| Model | Accuracy | Latency |", hits[1].best_rerank_window_text)
        self.assertTrue(any("Note: Measured with batch size 1." in p for _, p in ce_spy.calls[0][0]))
        self.assertLessEqual(hits[1].best_rerank_pair_token_count, 45)

        # Lexical-only c1 (colliding chunk_id dup_p2_c1) scored cleanly despite missing dense metadata
        self.assertIs(hits[2].chunk, c1)
        self.assertAlmostEqual(hits[2].score, -1.20, places=6)
        self.assertIsNone(hits[2].best_dense_window_id)
        self.assertEqual(hits[2].rerank_window_source, "lexical_only_windowed")
        # RRF and cross-encoder scores remain completely separate (table c2 led Stage-1 RRF
        # with 5/62=0.0806 > c0's 3/61=0.0492, yet c0 flipped ahead in Stage-2 logit!)
        self.assertGreater(hits[1].stage1_rrf_score, hits[0].stage1_rrf_score)
        self.assertLess(hits[1].score, hits[0].score)

        # Deduplication preserves unique id(chunk) for colliding chunk_ids
        self.assertEqual(len({id(h.chunk) for h in hits}), 3)

    def test_deterministic_tie_breaking_raw_query_prefix_top6_top10_and_failures(self):
        chunks = [_chunk(f"tie_{i}", f"alpha beta chunk {i}", page=i + 1) for i in range(10)]
        # Collide tie_0 across 2 windows (identical logit -> w0 must win) and tie parent 0 vs parent 1
        w0_a = EmbeddingWindow("w0a", "tie_0", "a"*64, "P", 1, "S", False, 0, "alpha beta chunk 0", 6, chunks[0])
        w1_a = EmbeddingWindow("w1a", "tie_0", "a"*64, "P", 1, "S", False, 1, "alpha beta chunk 0", 6, chunks[0])

        emb = _FakeEmbedderDouble()
        with tempfile.TemporaryDirectory() as td:
            rer_double = _SpyCrossEncoderDouble(max_tokens=64, scorer=lambda q, p: -2.0)  # all logits tie at -2.0!
            rr = RerankedChunkRetriever(
                chunks,
                candidate_depth=10,
                embedder=emb,
                window_config=WindowConfig(direct_max_content_tokens=40, target_window_content_tokens=30, overlap_content_tokens=5),
                embedding_cache=PassageEmbeddingCache(td, enabled=False),
                reranker=rer_double,
            )
            # Inject extra second window into prebuilt map for chunks[0] with identical text & score
            rr._prebuilt_windows_by_parent_id[id(chunks[0])] = [w1_a, w0_a]  # deliberately reverse order

            res10 = rr.retrieve_with_diagnostics("alpha beta", top_k=10)
            res6 = rr.retrieve_with_diagnostics("alpha beta", top_k=6)

            # BGE dense received prefixed query, while CrossEncoder received raw user query!
            self.assertTrue(emb.query_calls[0].startswith("Represent this sentence for searching relevant passages: "))
            raw_pairs = rer_double.calls[0][0]
            self.assertEqual(raw_pairs[0][0], "alpha beta")

            # Intra-parent tie: lowest window_index (0) wins over 1 despite reversed list
            self.assertEqual(res10[0].best_rerank_window_index, 0)
            # Inter-parent tie: sorted stably by ascending parent_index (0..9)
            self.assertEqual([h.parent_index for h in res10], list(range(len(res10))))
            # Exact top_k=6 == top_k=10[:6] prefix consistency
            self.assertEqual([id(h.chunk) for h in res6], [id(h.chunk) for h in res10[:6]])

            # Oversized query leaving < min_passage_tokens rejected before scoring
            with self.assertRaises(CrossEncoderTokenBudgetError):
                rr.retrieve(" ".join(["word"] * 55), top_k=6)

            # Stage-1 failure propagates without falling back
            bad_dense = _SpyDense(chunks, [], [], raise_exc=ModelInitializationError("bge broken"))
            bad_hybrid = LexicalDenseHybridRetriever(
                chunks,
                lexical_retriever=_SpyLexical(chunks, [(chunks[0], 1.0)], [(chunks[0], 1.0)]),
                dense_retriever=bad_dense,
            )
            rr_fail = RerankedChunkRetriever(chunks, hybrid_retriever=bad_hybrid, reranker=rer_double)
            with self.assertRaises(ModelInitializationError):
                rr_fail.retrieve("alpha")

            # Unpartitionable oversized table raises TableWindowingError
            huge_row_table = _chunk(
                "wide",
                "Table: Wide\n| " + " | ".join(f"Col{i}" for i in range(40)) + " |\n| "
                + " | ".join("---" for _ in range(40)) + " |\n| "
                + " | ".join(f"val{i}" for i in range(40)) + " |",
                is_table=True,
            )
            wide_hybrid = LexicalDenseHybridRetriever(
                [huge_row_table],
                lexical_retriever=_SpyLexical([huge_row_table], [(huge_row_table, 1.0)], [(huge_row_table, 1.0)]),
                dense_weight=0.0,
            )
            rr_table = RerankedChunkRetriever(
                [huge_row_table],
                hybrid_retriever=wide_hybrid,
                reranker=_SpyCrossEncoderDouble(max_tokens=16),
                min_passage_tokens=4,
            )
            with self.assertRaises(TableWindowingError):
                rr_table.retrieve("wide")


if __name__ == "__main__":
    unittest.main()