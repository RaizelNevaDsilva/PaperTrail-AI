"""
Deterministic offline unit tests for utils/embeddings.py.

Uses hermetic temporary tokenizer snapshots and mock model doubles — never
performs network calls, model downloads, or external API requests.
"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

EVAL_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVAL_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUERY_INSTRUCTION,
    VALIDATED_EMBEDDING_DIM,
    VALIDATED_HF_REPO,
    VALIDATED_MAX_TOKENS,
    VALIDATED_MODEL_FILE,
    VALIDATED_MODEL_REVISION,
    BaseTextEmbedder,
    EmbeddingInferenceError,
    EmbeddingValidationError,
    FastEmbedTextEmbedder,
    MissingModelCacheError,
    ModelInitializationError,
    TokenBudgetExceededError,
)


def _create_synthetic_snapshot(
    root: Path,
    *,
    hf_repo: str = VALIDATED_HF_REPO,
    revision: str = VALIDATED_MODEL_REVISION,
    include_model_file: bool = True,
    enable_file_truncation: bool = True,
) -> Path:
    """Create a hermetic WordLevel tokenizer.json (and optional dummy ONNX file)."""
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "represent": 4,
        "this": 5,
        "sentence": 6,
        "for": 7,
        "searching": 8,
        "relevant": 9,
        "passages": 10,
        ":": 11,
        "sparse": 12,
        "attention": 13,
        "transformer": 14,
        "alpha": 15,
        "beta": 16,
        "gamma": 17,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    if enable_file_truncation:
        tok.enable_truncation(max_length=512)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")

    snap = root / f"models--{hf_repo.replace('/', '--')}" / "snapshots" / revision
    snap.mkdir(parents=True, exist_ok=True)
    tok.save(str(snap / "tokenizer.json"))
    if include_model_file:
        (snap / VALIDATED_MODEL_FILE).write_bytes(b"dummy-onnx-bytes")
    return snap


def _unit_vec(seed_val: float, dim: int = VALIDATED_EMBEDDING_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[0] = seed_val
    vec[1] = 1.0
    vec /= np.linalg.norm(vec)
    return vec.astype(np.float32)


class _RecordingFakeModel:
    def __init__(self, *, mode: str = "valid"):
        self.query_calls = []
        self.passage_calls = []
        self.mode = mode

    def query_embed(self, query: str):
        self.query_calls.append(query)
        if self.mode == "raise":
            raise RuntimeError("boom query")
        if self.mode == "bad_dim":
            return [np.ones(128, dtype=np.float32)]
        if self.mode == "nan":
            v = _unit_vec(1.0)
            v[5] = np.nan
            return [v]
        if self.mode == "zero":
            return [np.zeros(VALIDATED_EMBEDDING_DIM, dtype=np.float32)]
        if self.mode == "unnormalized":
            v = np.zeros(VALIDATED_EMBEDDING_DIM, dtype=np.float32)
            v[0] = 3.5
            return [v]
        if self.mode == "wrong_count":
            return []
        seed = float(len(query))
        return [_unit_vec(seed)]

    def passage_embed(self, texts, batch_size: int = 32):
        batch = list(texts)
        self.passage_calls.append((batch, batch_size))
        if self.mode == "raise":
            raise RuntimeError("boom passage")
        if self.mode == "wrong_count":
            return [_unit_vec(1.0)] if len(batch) > 1 else []
        return [_unit_vec(float(i + 1) + 0.01 * len(t)) for i, t in enumerate(batch)]


class TestFastEmbedTextEmbedder(unittest.TestCase):
    def test_lazy_init_reuse_and_offline_cpu_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            _create_synthetic_snapshot(cache_dir)
            factory_calls = []
            fake_model = _RecordingFakeModel()

            def model_factory(cfg):
                factory_calls.append(cfg)
                return fake_model

            embedder = FastEmbedTextEmbedder(
                cache_dir=cache_dir,
                _model_factory=model_factory,
            )
            self.assertIsInstance(embedder, BaseTextEmbedder)

            meta0 = embedder.get_metadata()
            self.assertEqual(meta0["model_name"], DEFAULT_EMBEDDING_MODEL)
            self.assertEqual(meta0["hf_repo"], VALIDATED_HF_REPO)
            self.assertEqual(meta0["revision"], VALIDATED_MODEL_REVISION)
            self.assertEqual(meta0["embedding_dim"], 384)
            self.assertEqual(meta0["max_tokens"], 512)
            self.assertTrue(meta0["local_files_only"])
            self.assertEqual(meta0["providers"], ["CPUExecutionProvider"])
            self.assertFalse(meta0["model_initialized"])
            self.assertFalse(meta0["tokenizer_initialized"])
            self.assertEqual(len(factory_calls), 0)

            # Empty passage list must return immediately without loading model or tokenizer
            empty = embedder.embed_passages([])
            self.assertEqual(empty.shape, (0, 384))
            self.assertEqual(empty.dtype, np.float32)
            self.assertFalse(embedder.get_metadata()["model_initialized"])
            self.assertFalse(embedder.get_metadata()["tokenizer_initialized"])

            # Token counting loads only the offline tokenizer, not the ONNX model
            tok_count = embedder.count_tokens("sparse attention")
            self.assertEqual(tok_count, 4)  # [CLS], sparse, attention, [SEP]
            self.assertFalse(embedder.get_metadata()["model_initialized"])
            self.assertTrue(embedder.get_metadata()["tokenizer_initialized"])

            # Model initializes once and is reused across query + passage calls
            q_vec = embedder.embed_query("sparse attention")
            p_mat = embedder.embed_passages(["alpha", "beta", "gamma"], batch_size=2)
            self.assertEqual(len(factory_calls), 1)
            self.assertTrue(embedder.get_metadata()["model_initialized"])
            self.assertEqual(q_vec.shape, (384,))
            self.assertEqual(q_vec.dtype, np.float32)
            self.assertAlmostEqual(float(np.linalg.norm(q_vec)), 1.0, places=5)
            self.assertEqual(p_mat.shape, (3, 384))
            self.assertEqual(p_mat.dtype, np.float32)
            self.assertEqual(fake_model.passage_calls[0][1], 2)

            # Verify ordering is preserved: outputs strictly match input index seeds
            expected = np.stack(
                [_unit_vec(1.05), _unit_vec(2.04), _unit_vec(3.05)], axis=0
            )
            np.testing.assert_allclose(p_mat, expected, atol=1e-6)

    def test_query_instruction_exact_once_per_call_override_and_passages_unprefixed(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            _create_synthetic_snapshot(cache_dir)
            factory_calls = []
            fake_model = _RecordingFakeModel()

            embedder = FastEmbedTextEmbedder(
                cache_dir=cache_dir,
                use_query_instruction=True,
                _model_factory=lambda cfg: factory_calls.append(cfg) or fake_model,
            )

            embedder.embed_query("sparse attention")
            embedder.embed_query("sparse attention", use_query_instruction=False)
            embedder.embed_query(f"{DEFAULT_QUERY_INSTRUCTION}sparse attention")
            embedder.embed_passages(["sparse attention"])

            # Single model instance reused across all overrides
            self.assertEqual(len(factory_calls), 1)
            self.assertEqual(
                fake_model.query_calls,
                [
                    f"{DEFAULT_QUERY_INSTRUCTION}sparse attention",
                    "sparse attention",
                    f"{DEFAULT_QUERY_INSTRUCTION}sparse attention",
                ],
            )
            self.assertEqual(fake_model.passage_calls[0][0], ["sparse attention"])

            # Reverse default: False, overridden with True
            fake2 = _RecordingFakeModel()
            embedder_raw = FastEmbedTextEmbedder(
                cache_dir=cache_dir,
                use_query_instruction=False,
                _model_factory=lambda cfg: fake2,
            )
            embedder_raw.embed_query("sparse attention")
            embedder_raw.embed_query("sparse attention", use_query_instruction=True)
            self.assertEqual(
                fake2.query_calls,
                ["sparse attention", f"{DEFAULT_QUERY_INSTRUCTION}sparse attention"],
            )

    def test_token_counting_no_truncation_query_overhead_and_budget_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            # Save truncation=512 inside tokenizer.json to verify embedder disables it cleanly
            _create_synthetic_snapshot(cache_dir, enable_file_truncation=True)
            fake_model = _RecordingFakeModel()
            embedder = FastEmbedTextEmbedder(
                cache_dir=cache_dir,
                _model_factory=lambda cfg: fake_model,
            )

            # Empty passage token count reflects [CLS] + [SEP]
            self.assertEqual(embedder.count_tokens(""), 2)
            # Query instruction overhead ("represent this sentence for searching relevant passages :" = 8 tokens)
            raw_q_toks = embedder.count_tokens(
                "sparse attention", is_query=True, use_query_instruction=False
            )
            prefixed_q_toks = embedder.count_tokens(
                "sparse attention", is_query=True, use_query_instruction=True
            )
            self.assertEqual(raw_q_toks, 4)
            self.assertEqual(prefixed_q_toks - raw_q_toks, 8)
            self.assertEqual(embedder._tokenizer.truncation, None)
            self.assertEqual(embedder._tokenizer.padding, None)

            # 510 content tokens + 2 special tokens = 512 (allowed for passage)
            at_limit_passage = " ".join(["sparse"] * 510)
            self.assertEqual(embedder.count_tokens(at_limit_passage), 512)
            out_ok = embedder.embed_passages([at_limit_passage])
            self.assertEqual(out_ok.shape, (1, 384))

            # 511 content tokens -> 513 total tokens (must report 513, NOT capped at 512, and reject)
            over_passage = " ".join(["sparse"] * 511)
            self.assertEqual(embedder.count_tokens(over_passage), 513)
            with self.assertRaises(TokenBudgetExceededError):
                embedder.embed_passages(["sparse", over_passage])

            # Prefix pushes a 505-token query (4 + 503? 505 content + 2 special + 8 prefix = 515) over 512
            near_limit_query = " ".join(["sparse"] * 505)
            self.assertEqual(
                embedder.count_tokens(near_limit_query, is_query=True, use_query_instruction=False),
                507,
            )
            self.assertEqual(
                embedder.count_tokens(near_limit_query, is_query=True, use_query_instruction=True),
                515,
            )
            # Fits without prefix, rejected with prefix
            self.assertEqual(
                embedder.embed_query(near_limit_query, use_query_instruction=False).shape,
                (384,),
            )
            with self.assertRaises(TokenBudgetExceededError):
                embedder.embed_query(near_limit_query, use_query_instruction=True)

            # No oversized call ever reached fake_model
            self.assertEqual(len(fake_model.passage_calls), 1)
            self.assertEqual(len(fake_model.query_calls), 1)

    def test_invalid_inputs_and_validation_errors(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            _create_synthetic_snapshot(cache_dir)

            embedder = FastEmbedTextEmbedder(
                cache_dir=cache_dir,
                _model_factory=lambda cfg: _RecordingFakeModel(),
            )
            for bad_q in ["", "   \n\t  "]:
                with self.assertRaises(ValueError):
                    embedder.embed_query(bad_q)
                with self.assertRaises(ValueError):
                    embedder.count_tokens(bad_q, is_query=True)

            with self.assertRaises(ValueError):
                embedder.embed_passages("not a sequence of passages")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                embedder.embed_passages(["valid passage", "   "])
            with self.assertRaises(ValueError):
                embedder.embed_passages(["valid passage"], batch_size=0)

            for mode in ["bad_dim", "nan", "zero", "unnormalized", "wrong_count"]:
                bad_embedder = FastEmbedTextEmbedder(
                    cache_dir=cache_dir,
                    _model_factory=lambda cfg, m=mode: _RecordingFakeModel(mode=m),
                )
                with self.assertRaises(EmbeddingValidationError, msg=f"mode={mode}"):
                    bad_embedder.embed_query("sparse attention")

            err_embedder = FastEmbedTextEmbedder(
                cache_dir=cache_dir,
                _model_factory=lambda cfg: _RecordingFakeModel(mode="raise"),
            )
            with self.assertRaises(EmbeddingInferenceError):
                err_embedder.embed_query("sparse attention")
            with self.assertRaises(EmbeddingInferenceError):
                err_embedder.embed_passages(["sparse attention"])

    def test_missing_cache_and_model_init_errors(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            missing = FastEmbedTextEmbedder(cache_dir=empty_dir, local_files_only=True)
            with self.assertRaises(MissingModelCacheError):
                missing.count_tokens("sparse attention")
            with self.assertRaises(MissingModelCacheError):
                missing._get_model()

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            # tokenizer present, model file missing
            _create_synthetic_snapshot(cache_dir, include_model_file=False)
            missing_onnx = FastEmbedTextEmbedder(cache_dir=cache_dir, local_files_only=True)
            self.assertEqual(missing_onnx.count_tokens("sparse"), 3)
            with self.assertRaises(MissingModelCacheError):
                missing_onnx._get_model()

            def failing_factory(cfg):
                raise OSError("corrupt onnx weights")

            broken = FastEmbedTextEmbedder(
                cache_dir=cache_dir,
                _model_factory=failing_factory,
            )
            with self.assertRaises(ModelInitializationError):
                broken.embed_query("sparse")


if __name__ == "__main__":
    unittest.main()
