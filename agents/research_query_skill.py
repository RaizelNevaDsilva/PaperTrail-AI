"""
Research Query Skill for PaperTrail AI.

Answers user questions over parsed paper chunks using local hybrid retrieval
(rank-bm25 + pure-Python/NumPy TF-IDF cosine similarity) and gemini-3.5-flash-lite
with inline [Paper, Sec, p.X] citations and explicit abstention when evidence
is missing. Includes exponential backoff on 429 and a deterministic fallback.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from google.genai import types
from rank_bm25 import BM25Okapi

from utils.llm_client import (
    MODEL_QA,
    create_genai_client,
    generate_with_backoff,
)
from utils.pdf_parser import ParsedChunk
from utils.schemas import (
    CitationRef,
    CrossPaperComparison,
    GroundedAnswer,
    PaperProfile,
)

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "in", "into", "is", "it", "its", "may", "might", "more", "most", "of",
    "on", "or", "our", "paper", "papers", "say", "says", "should", "study",
    "studies", "such", "that", "the", "their", "them", "there", "these",
    "they", "this", "those", "to", "use", "used", "using", "was", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
}


def _tokenize(text: str) -> List[str]:
    clean = re.sub(r'[^a-z0-9%.\s]', ' ', (text or "").lower())
    tokens = []
    for raw in clean.split():
        tok = raw.strip(".")
        if len(tok) >= 2 and tok not in _STOP_WORDS:
            tokens.append(tok)
    return tokens


class HybridChunkRetriever:
    """
    Completely local hybrid retriever combining BM25Okapi and TF-IDF cosine
    similarity over provenance-tagged ParsedChunk objects.
    """

    def __init__(
        self,
        chunks: Sequence[ParsedChunk],
        exclude_references: bool = True,
    ):
        self.exclude_references: bool = bool(exclude_references)
        source_chunks: List[ParsedChunk] = list(chunks)
        self.total_parsed_chunks: int = len(source_chunks)

        if self.exclude_references:
            self.chunks: List[ParsedChunk] = [
                c for c in source_chunks if c.section != "References"
            ]
        else:
            self.chunks = source_chunks

        self.indexed_chunks: int = len(self.chunks)
        self.excluded_references_chunks: int = (
            self.total_parsed_chunks - self.indexed_chunks
        )
        self._tokenized_docs: List[List[str]] = [_tokenize(c.text) for c in self.chunks]
        self._bm25: Optional[BM25Okapi] = None
        self._vocab: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._tfidf_matrix: Optional[np.ndarray] = None

        if self.chunks and any(self._tokenized_docs):
            # rank-bm25 fails on completely empty corpus; ensure non-empty placeholder if needed
            safe_docs = [doc if doc else ["_empty_"] for doc in self._tokenized_docs]
            self._bm25 = BM25Okapi(safe_docs)
            self._build_tfidf(self._tokenized_docs)

    def _build_tfidf(self, docs: List[List[str]]) -> None:
        df: Counter = Counter()
        for doc in docs:
            for term in set(doc):
                df[term] += 1

        self._vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        if not self._vocab:
            return

        n_docs = len(docs)
        vocab_size = len(self._vocab)
        idf = np.zeros(vocab_size, dtype=np.float64)
        for term, idx in self._vocab.items():
            idf[idx] = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
        self._idf = idf

        mat = np.zeros((n_docs, vocab_size), dtype=np.float64)
        for r, doc in enumerate(docs):
            if not doc:
                continue
            tf = Counter(doc)
            doc_len = float(len(doc))
            for term, count in tf.items():
                c = self._vocab[term]
                mat[r, c] = (count / doc_len) * idf[c]
            norm = np.linalg.norm(mat[r])
            if norm > 0.0:
                mat[r] /= norm
        self._tfidf_matrix = mat

    def _query_tfidf_scores(self, query_tokens: List[str]) -> np.ndarray:
        n_docs = len(self.chunks)
        if self._tfidf_matrix is None or self._idf is None or not self._vocab or not query_tokens:
            return np.zeros(n_docs, dtype=np.float64)

        q_vec = np.zeros(len(self._vocab), dtype=np.float64)
        tf = Counter(query_tokens)
        q_len = float(len(query_tokens))
        for term, count in tf.items():
            idx = self._vocab.get(term)
            if idx is not None:
                q_vec[idx] = (count / q_len) * self._idf[idx]

        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0.0:
            return np.zeros(n_docs, dtype=np.float64)
        q_vec /= q_norm
        return self._tfidf_matrix @ q_vec

    @staticmethod
    def _minmax_norm(arr: np.ndarray) -> np.ndarray:
        if arr.size == 0:
            return arr
        max_v = float(np.max(arr))
        min_v = float(np.min(arr))
        if max_v <= min_v or max_v <= 0.0:
            return np.zeros_like(arr)
        return (arr - min_v) / (max_v - min_v)

    def retrieve_bm25(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Tuple[ParsedChunk, float]]:
        """
        Return positive-scoring BM25Okapi matches (`score > 0.0`) sorted
        descending with deterministic lower-index tie-breaking.

        Excludes zero or negative BM25 scores without applying `min_overlap` /
        `min_tfidf` gating so hybrid RRF fusion never drops weak partial matches
        or dense-only candidates. Does not alter `retrieve()` behavior.
        """
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            raise ValueError(f"top_k must be a positive integer or None, got {top_k!r}.")
        if not self.chunks or self._bm25 is None:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        bm25_raw = np.array(self._bm25.get_scores(q_tokens), dtype=np.float64)
        order = np.argsort(-bm25_raw, kind="stable")
        results: List[Tuple[ParsedChunk, float]] = []
        for raw_idx in order:
            idx = int(raw_idx)
            score = float(bm25_raw[idx])
            if score <= 0.0:
                continue
            results.append((self.chunks[idx], score))
            if top_k is not None and len(results) >= top_k:
                break
        return results

    def retrieve_tfidf(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Tuple[ParsedChunk, float]]:
        """
        Return positive-scoring L2-normalized TF-IDF cosine matches (`score > 0.0`)
        sorted descending with deterministic lower-index tie-breaking.

        Excludes zero matches without applying `min_overlap` / `min_tfidf` gating
        so hybrid RRF fusion can combine partial lexical signals alongside dense
        retrieval. Does not alter `retrieve()` behavior.
        """
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            raise ValueError(f"top_k must be a positive integer or None, got {top_k!r}.")
        if not self.chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        tfidf_raw = self._query_tfidf_scores(q_tokens)
        order = np.argsort(-tfidf_raw, kind="stable")
        results: List[Tuple[ParsedChunk, float]] = []
        for raw_idx in order:
            idx = int(raw_idx)
            score = float(tfidf_raw[idx])
            if score <= 0.0:
                continue
            results.append((self.chunks[idx], score))
            if top_k is not None and len(results) >= top_k:
                break
        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        min_overlap: int = 1,
        min_tfidf: float = 0.04,
    ) -> List[Tuple[ParsedChunk, float]]:
        """
        Returns up to `top_k` relevant (ParsedChunk, score) pairs sorted descending.
        Filters out chunks that lack any meaningful lexical/TF-IDF signal so
        out-of-corpus queries cleanly yield an empty list and trigger abstention.
        """
        if not self.chunks:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        q_set = set(q_tokens)
        bm25_raw = np.array(self._bm25.get_scores(q_tokens), dtype=np.float64) if self._bm25 else np.zeros(len(self.chunks))
        tfidf_raw = self._query_tfidf_scores(q_tokens)

        bm25_norm = self._minmax_norm(np.maximum(bm25_raw, 0.0))
        tfidf_norm = self._minmax_norm(np.maximum(tfidf_raw, 0.0))

        # Reciprocal rank fusion bonus for stable hybrid ranking
        bm25_order = np.argsort(-bm25_raw)
        tfidf_order = np.argsort(-tfidf_raw)
        rrf = np.zeros(len(self.chunks), dtype=np.float64)
        for rank, idx in enumerate(bm25_order):
            rrf[idx] += 1.0 / (60.0 + rank + 1.0)
        for rank, idx in enumerate(tfidf_order):
            rrf[idx] += 1.0 / (60.0 + rank + 1.0)
        rrf_norm = self._minmax_norm(rrf)

        combined = 0.45 * bm25_norm + 0.45 * tfidf_norm + 0.10 * rrf_norm

        candidates: List[Tuple[ParsedChunk, float]] = []
        for idx, chunk in enumerate(self.chunks):
            doc_set = set(self._tokenized_docs[idx])
            overlap = len(q_set.intersection(doc_set))
            if overlap < min_overlap or float(tfidf_raw[idx]) < min_tfidf:
                continue
            candidates.append((chunk, float(combined[idx]) + float(tfidf_raw[idx]) * 0.25))

        candidates.sort(key=lambda item: -item[1])
        return candidates[:top_k]


class ResearchQuerySkill:
    """
    Hybrid-retrieval grounded Q&A over uploaded papers with explicit abstention
    and inline `[Paper, Sec, p.X]` citations.
    """

    _COMPARISON_HINTS = re.compile(
        r'\b(compar(?:e|ing|ison)|differ(?:ence|ences|ent)?|versus|vs\.?|'
        r'contradict(?:ion|s|ory)?|agree|consensus|disagree|conflict)\b',
        re.IGNORECASE,
    )

    def __init__(self):
        self.client, self.key_source, self.client_error = create_genai_client()
        self.last_execution_mode = "fallback"
        self.last_fallback_reason = self.client_error
        self.last_model = MODEL_QA

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer_question(
        self,
        question: str,
        paper_analyses: List[Union[PaperProfile, dict]],
        chunks: Optional[List[ParsedChunk]] = None,
        comparison_result: Optional[CrossPaperComparison] = None,
    ) -> str:
        """Returns the formatted Markdown grounded answer string."""
        result = self.answer_question_structured(
            question,
            paper_analyses,
            chunks=chunks,
            comparison_result=comparison_result,
        )
        return self.format_markdown(question, result)

    def answer_question_structured(
        self,
        question: str,
        paper_analyses: List[Union[PaperProfile, dict]],
        chunks: Optional[List[ParsedChunk]] = None,
        comparison_result: Optional[CrossPaperComparison] = None,
        top_k: int = 6,
    ) -> GroundedAnswer:
        """
        Retrieves relevant chunks via local hybrid retrieval and produces a
        GroundedAnswer with inline `[Paper, Sec, p.X]` citations or explicit
        abstention when evidence is missing.
        """
        if not question or not question.strip():
            return GroundedAnswer(
                answer="Please enter a question.",
                abstained=True,
                abstention_reason="Empty question.",
                execution_mode="fallback",
            )

        corpus_chunks = list(chunks or [])
        if not corpus_chunks and paper_analyses:
            corpus_chunks = self._chunks_from_analyses(paper_analyses)

        if not corpus_chunks:
            self.last_execution_mode = "fallback"
            self.last_fallback_reason = "No parsed chunks or paper analyses available."
            return GroundedAnswer(
                answer="I cannot answer this question because no analyzed paper content is available.",
                abstained=True,
                abstention_reason="Empty corpus.",
                execution_mode="fallback",
            )

        retriever = HybridChunkRetriever(corpus_chunks)
        hits = retriever.retrieve(question, top_k=top_k)

        if not hits:
            self.last_execution_mode = "gemini" if self.client else "fallback"
            self.last_fallback_reason = None
            return GroundedAnswer(
                answer=(
                    "Insufficient evidence: none of the uploaded papers contain matching evidence "
                    f"to answer \"{question.strip()}\"."
                ),
                abstained=True,
                abstention_reason="No retrieved chunks met the minimum lexical and TF-IDF relevance threshold.",
                citations=[],
                execution_mode="gemini" if self.client else "fallback",
            )

        self.last_execution_mode = "fallback"
        self.last_fallback_reason = self.client_error or "Gemini client unavailable"
        self.last_model = MODEL_QA

        if self.client:
            try:
                grounded = self._call_gemini_qa(
                    question=question,
                    hits=hits,
                    comparison_result=comparison_result,
                )
                if grounded is not None:
                    grounded = self._sanitize_citations(grounded, corpus_chunks)
                    grounded.execution_mode = "gemini"
                    self.last_execution_mode = "gemini"
                    self.last_fallback_reason = None
                    return grounded
                self.last_fallback_reason = "Gemini returned an empty GroundedAnswer payload."
            except Exception as exc:
                self.last_fallback_reason = str(exc)
                print(f"Gemini-powered Q&A failed: {exc}. Falling back to local extractive Q&A.")

        return self._fallback_answer(question, hits, comparison_result)

    # ------------------------------------------------------------------
    # Gemini grounded Q&A
    # ------------------------------------------------------------------

    def _call_gemini_qa(
        self,
        *,
        question: str,
        hits: List[Tuple[ParsedChunk, float]],
        comparison_result: Optional[CrossPaperComparison],
    ) -> Optional[GroundedAnswer]:
        evidence_blocks = []
        for idx, (chunk, score) in enumerate(hits, start=1):
            evidence_blocks.append(
                f"[Evidence {idx}] Paper: {chunk.paper_title} | Section: {chunk.section} | Page: {chunk.page_number} | Relevance: {score:.3f}\n"
                f"{chunk.text}"
            )

        comp_block = ""
        if comparison_result and self._COMPARISON_HINTS.search(question):
            comp_block = (
                "\n\n=== Cross-Paper Comparison Summary ===\n"
                + comparison_result.model_dump_json(indent=2)[:4000]
            )

        prompt = (
            "You are a strictly grounded scientific research assistant.\n"
            "Answer the user's question ONLY using the retrieved evidence chunks below.\n"
            "Rules:\n"
            "1. Cite every factual statement inline using the exact format `[Paper Title, Section, p.X]`, "
            "matching the Paper, Section, and Page metadata on each chunk.\n"
            "2. If the retrieved evidence does NOT contain enough information to answer the question reliably, "
            "you MUST abstain: set `abstained=true`, explain what is missing in `abstention_reason`, and "
            "clearly state in `answer` that the uploaded papers do not provide sufficient evidence.\n"
            "3. Never fabricate numbers, citations, or claims not present in the evidence.\n\n"
            f"Question: {question}\n\n"
            "=== Retrieved Evidence Chunks ===\n"
            + "\n\n".join(evidence_blocks)
            + comp_block
        )

        response = generate_with_backoff(
            self.client,
            model=MODEL_QA,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GroundedAnswer,
                temperature=0.0,
            ),
        )
        return response.parsed

    def _sanitize_citations(
        self, grounded: GroundedAnswer, corpus_chunks: List[ParsedChunk]
    ) -> GroundedAnswer:
        valid_pairs = {(c.paper_title, c.page_number) for c in corpus_chunks}
        valid_titles = {c.paper_title for c in corpus_chunks}
        verified: List[CitationRef] = []
        for ref in grounded.citations:
            if (ref.paper_title, ref.page_number) in valid_pairs or ref.paper_title in valid_titles:
                verified.append(ref)
        grounded.citations = verified
        return grounded

    # ------------------------------------------------------------------
    # Deterministic extractive fallback + virtual chunk adapter
    # ------------------------------------------------------------------

    def _chunks_from_analyses(
        self, paper_analyses: List[Union[PaperProfile, dict]]
    ) -> List[ParsedChunk]:
        virtual: List[ParsedChunk] = []
        for p_idx, item in enumerate(paper_analyses, start=1):
            p = item if isinstance(item, PaperProfile) else PaperProfile(**item)
            fields = [
                ("Abstract", p.abstract),
                ("Methodology", p.methodology),
                ("Results & Findings", p.key_findings),
                ("Limitations", p.limitations),
                ("Conclusion", p.conclusion),
            ]
            for sec, val in fields:
                if val and val != "Not Found":
                    virtual.append(
                        ParsedChunk(
                            chunk_id=f"virt_{p_idx}_{sec}",
                            paper_title=p.title or f"Paper {p_idx}",
                            section=sec,
                            page_number=1,
                            text=val,
                        )
                    )
            for c_idx, cl in enumerate(p.claims, start=1):
                virtual.append(
                    ParsedChunk(
                        chunk_id=f"virt_{p_idx}_cl_{c_idx}",
                        paper_title=p.title or f"Paper {p_idx}",
                        section=cl.section,
                        page_number=cl.page_number,
                        text=cl.claim_text,
                    )
                )
        return virtual

    def _fallback_answer(
        self,
        question: str,
        hits: List[Tuple[ParsedChunk, float]],
        comparison_result: Optional[CrossPaperComparison],
    ) -> GroundedAnswer:
        q_tokens = set(_tokenize(question))
        best_snippets: List[str] = []
        citations: List[CitationRef] = []
        seen_cite_keys = set()

        for chunk, _ in hits[:4]:
            body = re.sub(r'(?m)^##\s+.*$', '', chunk.text).strip()
            sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', body)
            scored_sents = []
            for s in sentences:
                s_clean = re.sub(r'\s+', ' ', s).strip()
                if len(s_clean) < 15:
                    continue
                overlap = len(q_tokens.intersection(set(_tokenize(s_clean))))
                scored_sents.append((overlap, s_clean))
            scored_sents.sort(key=lambda x: -x[0])

            chosen = scored_sents[0][1] if scored_sents else re.sub(r'\s+', ' ', body)[:320]
            cite_tag = f"[{chunk.paper_title}, {chunk.section}, p.{chunk.page_number}]"
            best_snippets.append(f"- {chosen} {cite_tag}")

            ckey = (chunk.paper_title, chunk.section, chunk.page_number)
            if ckey not in seen_cite_keys:
                seen_cite_keys.add(ckey)
                citations.append(
                    CitationRef(
                        paper_title=chunk.paper_title,
                        section=chunk.section,
                        page_number=chunk.page_number,
                    )
                )

        if not best_snippets:
            return GroundedAnswer(
                answer="Insufficient evidence in the uploaded papers to answer this question.",
                abstained=True,
                abstention_reason="No extractable sentences matched the query.",
                citations=[],
                execution_mode="fallback",
            )

        extra_comp = ""
        if comparison_result and self._COMPARISON_HINTS.search(question) and comparison_result.findings:
            comp_lines = [
                f"- **{f.classification} ({f.topic})**: {f.summary}"
                for f in comparison_result.findings[:3]
            ]
            extra_comp = "\n\n**Cross-Paper Comparison Highlights:**\n" + "\n".join(comp_lines)

        answer_text = "Based on the retrieved sections from the uploaded papers:\n" + "\n".join(best_snippets) + extra_comp
        return GroundedAnswer(
            answer=answer_text,
            abstained=False,
            citations=citations,
            execution_mode="fallback",
        )

    def format_markdown(self, question: str, result: GroundedAnswer) -> str:
        header = f"**Question:** {question}\n\n---\n\n"
        if result.abstained:
            reason = f"\n\n*Reason:* {result.abstention_reason}" if result.abstention_reason else ""
            return f"{header}> **Abstained (Insufficient Grounded Evidence)**\n>\n> {result.answer}{reason}"

        cite_footer = ""
        if result.citations:
            unique = []
            seen = set()
            for c in result.citations:
                key = (c.paper_title, c.section, c.page_number)
                if key not in seen:
                    seen.add(key)
                    unique.append(f"- `{c.paper_title}` — {c.section}, p.{c.page_number}")
            cite_footer = "\n\n**Verified Sources:**\n" + "\n".join(unique)

        return f"{header}{result.answer}{cite_footer}"
