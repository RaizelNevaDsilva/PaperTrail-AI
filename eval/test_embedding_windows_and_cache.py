"""
Deterministic hermetic unit tests for utils/embedding_windows.py and utils/embedding_cache.py.

Uses purely synthetic ParsedChunks and in-memory BaseTextEmbedder doubles;
performs zero network calls or external API access.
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

from utils.embedding_cache import PassageEmbeddingCache, build_passage_cache_key
from utils.embedding_windows import (
    EmbeddingWindow,
    TableWindowingError,
    WindowConfig,
    WindowingError,
    build_embedding_windows,
)
from utils.embeddings import BaseTextEmbedder, EmbeddingModelConfig
from utils.pdf_parser import ParsedChunk


class _DeterministicWordEmbedder(BaseTextEmbedder):
    """
    Portable BaseTextEmbedder test double using word/char token counting
    (+2 special tokens) and deterministic normalized embeddings.
    """

    def __init__(self, **cfg_overrides):
        defaults = dict(
            model_name="mock-bge",
            hf_repo="mock/bge",
            revision="rev1",
            model_file="mock.onnx",
            precision="fp32",
            embedding_dim=8,
            max_tokens=32,
            cache_dir=Path("/tmp/nonexistent-mock-cache"),
            use_query_instruction=True,
            query_instruction="Query: ",
            default_batch_size=4,
            local_files_only=True,
        )
        defaults.update(cfg_overrides)
        self._cfg = EmbeddingModelConfig(**defaults)
        self.passage_calls = []
        self.fail_on_embed = False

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
        # Whitespace words, plus extra char-split cost for long unbroken tokens (>12 chars)
        # so oversized-token fallback splitting is genuinely exercised.
        if not text:
            return 2  # [CLS] + [SEP]
        total = 2
        for word in text.split():
            if len(word) <= 12:
                total += 1
            else:
                total += (len(word) + 11) // 12
        return total

    def embed_query(self, text: str, *, use_query_instruction: bool | None = None) -> np.ndarray:
        return self._hash_vec(text)

    def embed_passages(self, texts, batch_size: int | None = None) -> np.ndarray:
        batch = list(texts)
        self.passage_calls.append((batch, batch_size))
        if self.fail_on_embed:
            raise RuntimeError("simulated inference failure")
        if not batch:
            return np.empty((0, self._cfg.embedding_dim), dtype=np.float32)
        return np.stack([self._hash_vec(t) for t in batch], axis=0)

    def _hash_vec(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals = np.frombuffer(digest[: 4 * self._cfg.embedding_dim], dtype=np.uint32).astype(
            np.float32
        )
        vec = vals + np.float32(1.0)
        return (vec / np.linalg.norm(vec)).astype(np.float32)

    def get_metadata(self):
        return {"model_name": self._cfg.model_name}


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    page: int = 1,
    section: str = "Methodology",
    is_table: bool = False,
    doc_sha256: str = "abcdef1234567890" * 4,
) -> ParsedChunk:
    return ParsedChunk(
        chunk_id=chunk_id,
        paper_title="Sample Paper",
        section=section,
        page_number=page,
        text=text,
        is_table=is_table,
        doc_sha256=doc_sha256,
    )


class TestEmbeddingWindows(unittest.TestCase):
    def test_short_passages_intact_and_provenance_preserved(self):
        embedder = _DeterministicWordEmbedder(max_tokens=64)
        cfg = WindowConfig(
            direct_max_content_tokens=40,
            target_window_content_tokens=30,
            overlap_content_tokens=5,
        )
        orig_text = "## 3 Method\nShort concise method summary."
        chunk = _make_chunk("abcdef123456_p3_c1", orig_text, page=3, section="Methodology")

        windows = build_embedding_windows([chunk], embedder, cfg)
        self.assertEqual(len(windows), 1)
        w = windows[0]
        self.assertIsInstance(w, EmbeddingWindow)
        self.assertEqual(w.window_id, "abcdef123456_p3_c1__w0")
        self.assertEqual(w.parent_chunk_id, "abcdef123456_p3_c1")
        self.assertEqual(w.doc_sha256, chunk.doc_sha256)
        self.assertEqual(w.page_number, 3)
        self.assertEqual(w.section, "Methodology")
        self.assertFalse(w.is_table)
        self.assertEqual(w.window_index, 0)
        self.assertEqual(w.text, orig_text)
        self.assertEqual(w.token_count, embedder.count_tokens(orig_text))
        self.assertIs(w.parent_chunk, chunk)
        self.assertEqual(chunk.text, orig_text)

    def test_sentence_aware_prose_windowing_overlap_and_determinism(self):
        embedder = _DeterministicWordEmbedder(max_tokens=32)
        cfg = WindowConfig(
            direct_max_content_tokens=16,
            target_window_content_tokens=16,
            overlap_content_tokens=4,
        )
        prose = (
            "## 4 Analysis\n"
            "First sentence explains sparse window blocks carefully here. "
            "Second sentence measures memory bandwidth across long sequences. "
            "Third sentence compares quadratic attention against linear routing. "
            "Fourth sentence concludes with empirical throughput findings."
        )
        chunk = _make_chunk("abcdef123456_p4_c2", prose, page=4, section="Discussion")

        w1 = build_embedding_windows([chunk], embedder, cfg)
        w2 = build_embedding_windows([chunk], embedder, cfg)
        self.assertEqual([x.window_id for x in w1], [x.window_id for x in w2])
        self.assertEqual([x.text for x in w1], [x.text for x in w2])
        self.assertGreaterEqual(len(w1), 3)

        # Every window obeys hard <= max_tokens and repeats heading cleanly
        for i, win in enumerate(w1):
            self.assertLessEqual(win.token_count, embedder.config.max_tokens)
            self.assertTrue(win.text.startswith("## 4 Analysis\n"))
            self.assertEqual(win.window_index, i)
            self.assertIs(win.parent_chunk, chunk)

        # Overlap verified between consecutive windows and every content word preserved
        body_words_w0 = w1[0].text.replace("## 4 Analysis\n", "").split()
        body_words_w1 = w1[1].text.replace("## 4 Analysis\n", "").split()
        self.assertTrue(any(word in body_words_w1[:5] for word in body_words_w0[-4:]))
        all_window_text = " ".join(w.text for w in w1)
        for token in ["First", "Second", "Third", "Fourth", "throughput", "findings."]:
            self.assertIn(token, all_window_text)

    def test_long_sentence_and_unbroken_token_fallback_progress(self):
        embedder = _DeterministicWordEmbedder(max_tokens=20)
        cfg = WindowConfig(
            direct_max_content_tokens=12,
            target_window_content_tokens=12,
            overlap_content_tokens=3,
        )
        giant_token = "X" * 95
        text = f"Lead word {giant_token} trailing word end."
        chunk = _make_chunk("tok_p1_c1", text, page=1)

        windows = build_embedding_windows([chunk], embedder, cfg)
        self.assertGreaterEqual(len(windows), 2)
        for win in windows:
            self.assertLessEqual(win.token_count, embedder.config.max_tokens)
            self.assertTrue(win.text.strip())
        joined = "".join(w.text.replace(" ", "") for w in windows)
        self.assertIn("X" * 95, joined)
        self.assertIn("trailingwordend.", joined)

    def test_table_header_repetition_multilevel_and_unpartitionable_errors(self):
        embedder = _DeterministicWordEmbedder(max_tokens=48)
        cfg = WindowConfig(
            direct_max_content_tokens=30,
            target_window_content_tokens=30,
            overlap_content_tokens=4,
        )
        table_md = (
            "[Extracted Table | Page 8]\n"
            "| | Arxiv | PubMed |\n"
            "| --- | --- | --- |\n"
            "| Model | R-1 | R-1 |\n"
            "| BaseA | 41.10 | 43.20 |\n"
            "| BaseB | 42.30 | 44.10 |\n"
            "| BigBird | 46.63 | 46.32 |"
        )
        chunk = _make_chunk("abcdef123456_p8_t1", table_md, page=8, is_table=True)
        windows = build_embedding_windows([chunk], embedder, cfg)
        self.assertGreaterEqual(len(windows), 2)
        for win in windows:
            self.assertTrue(win.is_table)
            self.assertLessEqual(win.token_count, embedder.config.max_tokens)
            self.assertIn("[Extracted Table | Page 8]", win.text)
            self.assertIn("| | Arxiv | PubMed |", win.text)
            self.assertIn("| Model | R-1 | R-1 |", win.text)
        full = "\n".join(w.text for w in windows)
        for expected in ["BaseA | 41.10 | 43.20", "BaseB | 42.30 | 44.10", "BigBird | 46.63 | 46.32"]:
            self.assertIn(expected, full)

        # Oversized header exceeding model limit raises TableWindowingError
        tight_embedder = _DeterministicWordEmbedder(max_tokens=16)
        tight_cfg = WindowConfig(
            direct_max_content_tokens=12,
            target_window_content_tokens=12,
            overlap_content_tokens=2,
        )
        huge_hdr_table = _make_chunk(
            "bad_t",
            "[Extracted Table | Page 9]\n"
            "| Col1 | Col2 | Col3 | Col4 | Col5 | Col6 | Col7 | Col8 | Col9 | Col10 |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| A | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |",
            is_table=True,
        )
        with self.assertRaises(TableWindowingError):
            build_embedding_windows([huge_hdr_table], tight_embedder, tight_cfg)

    def test_table_trailing_lines_preserved_across_all_fallback_paths(self):
        # Case A: final row exceeds target_max_total (26+2=28) but fits hard_max_total (44),
        # with trailing note lines that must not be dropped.
        embedder_a = _DeterministicWordEmbedder(max_tokens=44)
        cfg_a = WindowConfig(
            direct_max_content_tokens=26,
            target_window_content_tokens=26,
            overlap_content_tokens=3,
        )
        # Header = [Table 1] (2) + | Model | C1 | C2 | C3 | (9) + | --- | --- | --- | --- | (9) + 2 special = 22
        # Row    = | LongModelName | 11.1 | 22.2 | 33.3 | (10 words) -> 22 + 10 = 32 (28 < 32 <= 44)
        tbl_single_fallback = _make_chunk(
            "tbl_single_tail",
            "[Table 1]\n"
            "| Model | C1 | C2 | C3 |\n"
            "| --- | --- | --- | --- |\n"
            "| LongModelName | 11.1 | 22.2 | 33.3 |\n"
            "Trailing footnote alpha stays preserved completely.",
            page=5,
            is_table=True,
        )
        wins_a = build_embedding_windows([tbl_single_fallback], embedder_a, cfg_a)
        for win in wins_a:
            self.assertLessEqual(win.token_count, embedder_a.config.max_tokens)
        full_a = "\n".join(w.text for w in wins_a)
        self.assertIn("LongModelName | 11.1 | 22.2 | 33.3", full_a)
        self.assertIn("Trailing footnote alpha stays preserved completely.", full_a)

        # Case B: final wide row exceeds hard_max_total (42) and falls back to
        # _split_wide_table_row_by_columns(), with trailing lines still preserved.
        embedder_b = _DeterministicWordEmbedder(max_tokens=42)
        cfg_b = WindowConfig(
            direct_max_content_tokens=34,
            target_window_content_tokens=34,
            overlap_content_tokens=3,
        )
        # 7 columns -> 15 tokens per pipe row -> header = 32 tokens, header + row = 47 > 42
        tbl_col_fallback = _make_chunk(
            "tbl_col_tail",
            "| Model | MetricA | MetricB | MetricC | MetricD | MetricE | MetricF |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| SparseNet | 91.1 | 92.2 | 93.3 | 94.4 | 95.5 | 96.6 |\n"
            "Trailing footnote beta after column split stays intact.",
            page=6,
            is_table=True,
        )
        wins_b = build_embedding_windows([tbl_col_fallback], embedder_b, cfg_b)
        self.assertGreaterEqual(len(wins_b), 2)
        for win in wins_b:
            self.assertLessEqual(win.token_count, embedder_b.config.max_tokens)
        full_b = "\n".join(w.text for w in wins_b)
        for token in ["MetricA", "91.1", "MetricF", "96.6", "Trailing footnote beta after column split stays intact."]:
            self.assertIn(token, full_b)

    def test_invalid_window_configs_and_inputs_rejected(self):
        with self.assertRaises(WindowingError):
            WindowConfig(direct_max_content_tokens=0)
        with self.assertRaises(WindowingError):
            WindowConfig(target_window_content_tokens=20, overlap_content_tokens=20)
        embedder = _DeterministicWordEmbedder(max_tokens=32)
        with self.assertRaises(WindowingError):
            build_embedding_windows([], embedder, WindowConfig(direct_max_content_tokens=31))
        with self.assertRaises(WindowingError):
            build_embedding_windows([_make_chunk("empty", "   ")], embedder)


class TestPassageEmbeddingCache(unittest.TestCase):
    def test_hit_miss_duplicates_ordering_and_no_inference_on_hits(self):
        embedder = _DeterministicWordEmbedder(max_tokens=64)
        with tempfile.TemporaryDirectory() as td:
            cache = PassageEmbeddingCache(cache_dir=td, enabled=True)

            # Empty input works cleanly with zero calls
            empty_res = cache.embed_texts([], embedder)
            self.assertEqual(empty_res.embeddings.shape, (0, 8))
            self.assertEqual(empty_res.inference_calls, 0)

            # Cold batch with duplicates: ["A", "B", "A", "C"] -> only 3 unique inferred
            inputs = ["alpha text", "beta text", "alpha text", "gamma text"]
            cold = cache.embed_texts(inputs, embedder)
            self.assertEqual(cold.total_items, 4)
            self.assertEqual(cold.cache_hits, 0)
            self.assertEqual(cold.cache_misses, 4)
            self.assertEqual(cold.unique_inferred, 3)
            self.assertEqual(cold.duplicate_items, 1)
            self.assertEqual(cold.inference_calls, 1)
            self.assertEqual(len(embedder.passage_calls), 1)
            self.assertEqual(
                embedder.passage_calls[0][0], ["alpha text", "beta text", "gamma text"]
            )
            np.testing.assert_allclose(cold.embeddings[0], cold.embeddings[2], atol=1e-7)
            self.assertFalse(np.allclose(cold.embeddings[0], cold.embeddings[1]))

            # Warm identical batch: 0 inference calls, exact vector equality
            warm = cache.embed_texts(inputs, embedder)
            self.assertEqual(warm.cache_hits, 4)
            self.assertEqual(warm.cache_misses, 0)
            self.assertEqual(warm.inference_calls, 0)
            self.assertEqual(len(embedder.passage_calls), 1)
            np.testing.assert_array_equal(cold.embeddings, warm.embeddings)

            # Mixed hit + miss preserves ordering
            mixed = cache.embed_texts(["delta text", "beta text", "alpha text", "delta text"], embedder)
            self.assertEqual(mixed.cache_hits, 2)
            self.assertEqual(mixed.cache_misses, 2)
            self.assertEqual(mixed.unique_inferred, 1)
            self.assertEqual(len(embedder.passage_calls), 2)
            self.assertEqual(embedder.passage_calls[1][0], ["delta text"])
            np.testing.assert_array_equal(mixed.embeddings[1], cold.embeddings[1])
            np.testing.assert_array_equal(mixed.embeddings[2], cold.embeddings[0])
            np.testing.assert_array_equal(mixed.embeddings[0], mixed.embeddings[3])

    def test_key_invariance_to_query_only_flags_and_invalidation_on_passage_changes(self):
        wcfg = WindowConfig()
        e_prefix_on = _DeterministicWordEmbedder(
            use_query_instruction=True,
            query_instruction="Query: ",
            default_batch_size=8,
            cache_dir=Path("/tmp/dirA"),
            local_files_only=True,
        )
        e_prefix_off = _DeterministicWordEmbedder(
            use_query_instruction=False,
            query_instruction="Different prefix: ",
            default_batch_size=64,
            cache_dir=Path("/tmp/dirB"),
            local_files_only=False,
        )
        k_on = build_passage_cache_key("same passage", e_prefix_on, window_config=wcfg)
        k_off = build_passage_cache_key("same passage", e_prefix_off, window_config=wcfg)
        self.assertEqual(k_on, k_off)

        # Changing text or passage-affecting model/window fields invalidates key
        self.assertNotEqual(
            k_on, build_passage_cache_key("modified passage", e_prefix_on, window_config=wcfg)
        )
        self.assertNotEqual(
            k_on,
            build_passage_cache_key(
                "same passage",
                _DeterministicWordEmbedder(revision="rev2"),
                window_config=wcfg,
            ),
        )
        self.assertNotEqual(
            k_on,
            build_passage_cache_key(
                "same passage",
                e_prefix_on,
                window_config=WindowConfig(overlap_content_tokens=10),
            ),
        )

    def test_corrupted_cache_recovery_failed_embedding_not_cached_and_disabled_mode(self):
        embedder = _DeterministicWordEmbedder(max_tokens=64)
        with tempfile.TemporaryDirectory() as td:
            cache = PassageEmbeddingCache(cache_dir=td, enabled=True)
            res = cache.embed_texts(["passage one"], embedder)
            entry_path = cache._entry_path(res.cache_keys[0])
            self.assertTrue(entry_path.is_file())

            # 1. Corrupt cached bytes on disk -> recovered safely as miss
            entry_path.write_bytes(b"corrupt-not-npy")
            rec1 = cache.embed_texts(["passage one"], embedder)
            self.assertEqual(rec1.corrupted_entries, 1)
            self.assertEqual(rec1.cache_misses, 1)
            self.assertEqual(rec1.inference_calls, 1)
            self.assertTrue(any("Corrupted cache entry" in ev for ev in rec1.events))
            np.testing.assert_array_equal(rec1.embeddings, res.embeddings)

            # 2. Wrong shape/norm cached array -> rejected and recomputed
            with entry_path.open("wb") as fh:
                np.save(fh, np.zeros(8, dtype=np.float32), allow_pickle=False)
            rec2 = cache.embed_texts(["passage one"], embedder)
            self.assertEqual(rec2.corrupted_entries, 1)
            self.assertEqual(rec2.inference_calls, 1)
            np.testing.assert_array_equal(rec2.embeddings, res.embeddings)

            # 3. Failed inference never creates cache entry
            embedder.fail_on_embed = True
            fail_key = build_passage_cache_key("unseen text", embedder)
            with self.assertRaises(RuntimeError):
                cache.embed_texts(["unseen text"], embedder)
            self.assertFalse(cache._entry_path(fail_key).exists())

            # 4. Disabled cache bypasses disk entirely
            embedder.fail_on_embed = False
            disabled = PassageEmbeddingCache(cache_dir=td, enabled=False)
            r_dis = disabled.embed_texts(["passage one"], embedder)
            self.assertEqual(r_dis.cache_hits, 0)
            self.assertEqual(r_dis.inference_calls, 1)

    def test_on_disk_model_artifact_change_invalidates_cache_key_and_memoizes(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from unittest import mock

        from utils.embeddings import (
            FastEmbedTextEmbedder,
            VALIDATED_HF_REPO,
            VALIDATED_MODEL_FILE,
            VALIDATED_MODEL_REVISION,
        )

        class _FakeFastModel:
            def __init__(self, fill_val: float):
                self.fill_val = fill_val

            def passage_embed(self, texts, batch_size: int = 32):
                out = []
                for _ in texts:
                    v = np.zeros(384, dtype=np.float32)
                    v[0] = self.fill_val
                    v[1] = 1.0
                    out.append((v / np.linalg.norm(v)).astype(np.float32))
                return out

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_cache = root / "fe_cache"
            emb_cache_dir = root / "emb_cache"
            snap = (
                model_cache
                / f"models--{VALIDATED_HF_REPO.replace('/', '--')}"
                / "snapshots"
                / VALIDATED_MODEL_REVISION
            )
            snap.mkdir(parents=True, exist_ok=True)
            tok = Tokenizer(WordLevel(vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "alpha": 3, "beta": 4}, unk_token="[UNK]"))
            tok.pre_tokenizer = Whitespace()
            tok.post_processor = TemplateProcessing(
                single="[CLS] $A [SEP]",
                special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
            )
            tok.save(str(snap / "tokenizer.json"))
            onnx_path = snap / VALIDATED_MODEL_FILE
            onnx_path.write_bytes(b"onnx-artifact-v1")

            cache = PassageEmbeddingCache(cache_dir=emb_cache_dir, enabled=True)
            emb1 = FastEmbedTextEmbedder(
                cache_dir=model_cache,
                _model_factory=lambda cfg: _FakeFastModel(2.0),
            )
            with mock.patch.object(
                FastEmbedTextEmbedder,
                "_sha256_file",
                wraps=FastEmbedTextEmbedder._sha256_file,
            ) as hash_spy:
                res1 = cache.embed_texts(["alpha", "beta", "alpha beta"], emb1)
                # Both onnx and tokenizer hashed once total, never once per passage
                self.assertEqual(hash_spy.call_count, 2)
                res1_repeat = cache.embed_texts(["alpha", "beta", "alpha beta"], emb1)
                # Memoized on embedder: zero re-hashing on subsequent calls
                self.assertEqual(hash_spy.call_count, 2)
                self.assertEqual(res1_repeat.cache_hits, 3)

            # Mutate underlying .onnx bytes without changing static config metadata
            onnx_path.write_bytes(b"onnx-artifact-v2-modified")
            emb2 = FastEmbedTextEmbedder(
                cache_dir=model_cache,
                _model_factory=lambda cfg: _FakeFastModel(5.0),
            )
            k1 = build_passage_cache_key("alpha", emb1)
            k2 = build_passage_cache_key("alpha", emb2)
            self.assertNotEqual(k1, k2)

            res2 = cache.embed_texts(["alpha"], emb2)
            self.assertEqual(res2.cache_hits, 0)
            self.assertEqual(res2.cache_misses, 1)
            self.assertEqual(res2.inference_calls, 1)
            self.assertFalse(np.allclose(res1.embeddings[0], res2.embeddings[0]))


if __name__ == "__main__":
    unittest.main()
