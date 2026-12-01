"""
PDF Analysis Agent for PaperTrail AI.

Extracts a structured PaperProfile (title, authors, research question, abstract,
methodology, key findings, limitations, conclusion, and provenance-tagged claims)
using a single gemini-3.5-flash-lite structured call per PDF, with exponential
backoff on HTTP 429 and a section-aware rule-based fallback.
"""

import re
from typing import Dict, List, Optional

from google.genai import types

from utils.llm_client import (
    BaseAgent,
    MODEL_EXTRACTION,
    create_genai_client,
    generate_with_backoff,
)
from utils.pdf_parser import ParsedChunk, ParsedDocument
from utils.schemas import ClaimItem, PaperProfile


class PDFAnalysisAgent(BaseAgent):
    """
    Analyzes a single PDF (either a provenance-tagged ParsedDocument or raw text)
    and returns a typed PaperProfile.
    """

    _MAX_LLM_CHARS = 320_000

    _RESULT_VERBS = re.compile(
        r'\b(showed?|shows?|demonstrates?|demonstrated|found|reveals?|revealed|'
        r'achieved?|achieves?|outperformed?|outperforms?|improved?|improves?|'
        r'increased?|increases?|decreased?|decreases?|reduced?|reduces?|'
        r'confirmed?|confirms?|suggested?|indicated?|established?|identified?|'
        r'reported?|observed?|concluded?|supports?|refutes?|contradicts?|'
        r'significantly|yields?|yielded|fails?|failed)\b',
        re.IGNORECASE,
    )

    _POSITIVE_SIGNALS = re.compile(
        r'\b(improv(?:e|es|ed|ing)|increas(?:e|es|ed)|outperform(?:s|ed)?|'
        r'superior|better|higher|effective|gain|boost|'
        r'supports?|confirms?|robust|accurate|reduces?\s+(?:error|loss|latency|memory|cost))\b',
        re.IGNORECASE,
    )

    _NEGATIVE_SIGNALS = re.compile(
        r'\b(worsen(?:s|ed)?|decreas(?:e|es|ed)|declin(?:e|es|ed)|ineffective|'
        r'not\s+(?:effective|significant|improve)|insignificant|underperform(?:s|ed)?|'
        r'inferior|worse|lower|refutes?|contradicts?|unreliable|inaccurate|'
        r'inconsistent|overfit(?:s|ting)?|fails?|failed|limitation|degrad(?:e|es|ed))\b',
        re.IGNORECASE,
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.client, self.key_source, self.client_error = create_genai_client()
        self.api_key = bool(self.client)
        self.last_execution_mode = "fallback"
        self.last_fallback_reason = self.client_error
        self.last_model = MODEL_EXTRACTION
        if self.client_error and self.key_source:
            print(f"Warning: {self.client_error}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_document(self, parsed_doc: ParsedDocument) -> PaperProfile:
        """
        Extracts a structured PaperProfile from a ParsedDocument in a single
        gemini-3.5-flash-lite structured call, falling back to section-aware
        heuristics if Gemini is unavailable or fails after 429 backoff.
        """
        if not parsed_doc or not parsed_doc.chunks:
            self.last_execution_mode = "fallback"
            self.last_fallback_reason = "No extractable PDF chunks."
            return PaperProfile(title=(parsed_doc.paper_title if parsed_doc else "Not Found"))

        self.last_execution_mode = "fallback"
        self.last_fallback_reason = self.client_error or "Gemini client unavailable"
        self.last_model = MODEL_EXTRACTION

        if self.client:
            prompt_text = self._format_chunks_for_prompt(parsed_doc)
            try:
                profile = self._call_gemini_extraction(prompt_text)
                if profile is not None:
                    if not profile.title or profile.title == "Not Found":
                        profile.title = parsed_doc.paper_title
                    if not profile.authors and parsed_doc.authors:
                        profile.authors = parsed_doc.authors
                    self.last_execution_mode = "gemini"
                    self.last_fallback_reason = None
                    return profile
                self.last_fallback_reason = "Gemini returned an empty PaperProfile payload."
            except Exception as exc:
                self.last_fallback_reason = str(exc)
                print(f"Gemini-powered extraction failed: {exc}. Falling back to rule-based extraction.")

        return self._fallback_from_chunks(parsed_doc)

    def analyze_text(self, text: str) -> PaperProfile:
        """
        Backward-compatible entrypoint accepting raw text when ParsedDocument
        is not provided. Runs a single structured Gemini call or rule-based scan.
        """
        if not text or not isinstance(text, str) or not text.strip():
            self.last_execution_mode = "fallback"
            self.last_fallback_reason = "Empty text input."
            return PaperProfile(title="Not Found")

        self.last_execution_mode = "fallback"
        self.last_fallback_reason = self.client_error or "Gemini client unavailable"
        self.last_model = MODEL_EXTRACTION

        if self.client:
            try:
                profile = self._call_gemini_extraction(text[: self._MAX_LLM_CHARS])
                if profile is not None:
                    self.last_execution_mode = "gemini"
                    self.last_fallback_reason = None
                    return profile
                self.last_fallback_reason = "Gemini returned an empty PaperProfile payload."
            except Exception as exc:
                self.last_fallback_reason = str(exc)
                print(f"Gemini-powered text analysis failed: {exc}. Falling back to rule-based extraction.")

        return self._fallback_from_raw_text(text)

    # ------------------------------------------------------------------
    # Gemini single-call structured extraction
    # ------------------------------------------------------------------

    def _format_chunks_for_prompt(self, parsed_doc: ParsedDocument) -> str:
        """
        Formats provenance-tagged chunks into one prompt document while prioritizing
        core sections over References/Appendix if length approaches budget.
        """
        header = (
            f"Document Title Hint: {parsed_doc.paper_title}\n"
            f"Total Pages: {parsed_doc.page_count}\n\n"
        )
        prioritized = [c for c in parsed_doc.chunks if c.section not in ("References", "Acknowledgments")]
        trailing = [c for c in parsed_doc.chunks if c.section in ("References", "Acknowledgments")]

        parts: List[str] = [header]
        total_len = len(header)

        for chunk in prioritized + trailing:
            block = f"[Section: {chunk.section} | Page: {chunk.page_number}]\n{chunk.text}\n\n"
            if total_len + len(block) > self._MAX_LLM_CHARS:
                if chunk in trailing:
                    break
                continue
            parts.append(block)
            total_len += len(block)

        return "".join(parts)

    def _call_gemini_extraction(self, document_text: str) -> Optional[PaperProfile]:
        prompt = (
            "Analyze the following research paper (annotated with [Section: ... | Page: ...]). "
            "Extract the PaperProfile fields in one pass. "
            "For `claims`, extract 4 to 10 concrete empirical or methodological claims, "
            "each with `topic_or_task`, `metric_or_outcome`, `dataset_or_condition`, "
            "`polarity` ('positive', 'negative', 'neutral', or 'mixed'), and exact `section` and `page_number` "
            "matching the annotations. Use 'Not Found' for any text field absent from the document."
        )

        response = generate_with_backoff(
            self.client,
            model=MODEL_EXTRACTION,
            contents=[prompt, document_text],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PaperProfile,
                temperature=0.1,
            ),
        )
        return response.parsed

    # ------------------------------------------------------------------
    # Deterministic fallbacks (chunk-based and raw-text)
    # ------------------------------------------------------------------

    def _extract_claims_from_chunks(self, chunks: List[ParsedChunk]) -> List[ClaimItem]:
        claims: List[ClaimItem] = []
        seen = set()
        target_sections = {"Results & Findings", "Discussion", "Limitations", "Conclusion", "Abstract"}

        for chunk in chunks:
            if chunk.section not in target_sections:
                continue
            body_text = re.sub(r'(?m)^##\s+.*$', '', chunk.text).strip()
            sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', body_text)
            for sent in sentences:
                sent = re.sub(r'\s+', ' ', sent).strip()
                if len(sent) < 25 or not self._RESULT_VERBS.search(sent):
                    continue
                norm = sent.lower()
                if norm in seen:
                    continue
                seen.add(norm)

                pos = bool(self._POSITIVE_SIGNALS.search(sent))
                neg = bool(self._NEGATIVE_SIGNALS.search(sent))
                if pos and not neg:
                    polarity = "positive"
                elif neg and not pos:
                    polarity = "negative"
                elif pos and neg:
                    polarity = "mixed"
                else:
                    polarity = "neutral"

                metric_match = re.search(
                    r'(\d+(?:\.\d+)?\s*%|\b(?:accuracy|f1|bleu|rouge|auc|rmse|latency|memory|loss|p\s*[<=>]\s*0\.\d+)\b)',
                    sent,
                    re.IGNORECASE,
                )
                claims.append(
                    ClaimItem(
                        claim_text=sent[:400],
                        topic_or_task=chunk.section,
                        metric_or_outcome=metric_match.group(0) if metric_match else "",
                        polarity=polarity,
                        section=chunk.section,
                        page_number=chunk.page_number,
                    )
                )
                if len(claims) >= 15:
                    return claims
        return claims

    def _fallback_from_chunks(self, parsed_doc: ParsedDocument) -> PaperProfile:
        grouped: Dict[str, List[str]] = {
            "Abstract": [],
            "Introduction": [],
            "Methodology": [],
            "Results & Findings": [],
            "Discussion": [],
            "Limitations": [],
            "Conclusion": [],
        }
        for chunk in parsed_doc.chunks:
            if chunk.section in grouped:
                # Strip synthetic heading prefix lines for cleaner summaries
                body = re.sub(r'^##\s+[^\n]+\n*', '', chunk.text).strip()
                if body:
                    grouped[chunk.section].append(body)

        abstract_text = "\n\n".join(grouped["Abstract"]).strip() or "Not Found"
        intro_text = "\n\n".join(grouped["Introduction"]).strip()
        methodology_text = "\n\n".join(grouped["Methodology"]).strip() or "Not Found"
        findings_parts = grouped["Results & Findings"] + grouped["Discussion"]
        key_findings_text = "\n\n".join(findings_parts).strip() or "Not Found"
        limitations_text = "\n\n".join(grouped["Limitations"]).strip() or "Not Found"
        conclusion_text = "\n\n".join(grouped["Conclusion"]).strip() or "Not Found"

        # Derive research_question from Abstract/Introduction sentences when explicit field absent
        rq_source = (abstract_text if abstract_text != "Not Found" else "") + "\n" + intro_text
        rq_sentences = [
            s.strip()
            for s in re.split(r'(?<=[.!?])\s+(?=[A-Z])', rq_source)
            if re.search(r'\b(we\s+(?:propose|investigate|study|address|explore|ask)|research\s+question|this\s+paper)\b', s, re.IGNORECASE)
        ]
        research_question = rq_sentences[0] if rq_sentences else (
            abstract_text.split(".")[0].strip() + "." if abstract_text != "Not Found" and "." in abstract_text else "Not Found"
        )

        # Harvest limitations from conclusion if no dedicated Limitations section existed
        if limitations_text == "Not Found" and conclusion_text != "Not Found":
            lim_sents = [
                s.strip()
                for s in re.split(r'(?<=[.!?])\s+(?=[A-Z])', conclusion_text)
                if re.search(r'\b(limitation|caveat|future\s+work|drawback|constraint)\b', s, re.IGNORECASE)
            ]
            if lim_sents:
                limitations_text = " ".join(lim_sents)

        # Layer 3 sentence harvesting if any core field is still missing
        if any(x == "Not Found" for x in (methodology_text, key_findings_text, conclusion_text)):
            raw_profile = self._fallback_from_raw_text(parsed_doc.full_text)
            if methodology_text == "Not Found":
                methodology_text = raw_profile.methodology
            if key_findings_text == "Not Found":
                key_findings_text = raw_profile.key_findings
            if conclusion_text == "Not Found":
                conclusion_text = raw_profile.conclusion

        claims = self._extract_claims_from_chunks(parsed_doc.chunks)

        return PaperProfile(
            title=parsed_doc.paper_title or "Not Found",
            authors=parsed_doc.authors,
            research_question=research_question,
            abstract=abstract_text,
            methodology=methodology_text,
            key_findings=key_findings_text,
            limitations=limitations_text,
            conclusion=conclusion_text,
            claims=claims,
        )

    def _fallback_from_raw_text(self, text: str) -> PaperProfile:
        """
        Raw-text rule-based fallback with isolated `other` bucket for Introduction,
        Related Work, References, Acknowledgments, and Appendix so they never bleed
        into abstract or conclusion.
        """
        lines = text.split("\n")
        sections_text: Dict[str, List[str]] = {
            "title": [],
            "abstract": [],
            "methodology": [],
            "key_findings": [],
            "limitations": [],
            "conclusion": [],
            "other": [],
        }

        heading_map = [
            (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?abstract\b', re.IGNORECASE), "abstract"),
            (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?(?:introduction|related\s+work|background|references|bibliography|acknowledg(?:e)?ments?|appendix)\b', re.IGNORECASE), "other"),
            (re.compile(
                r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
                r'(?:methodology|methods?|approach|framework|model\s+architecture|architecture|'
                r'system\s+design|proposed\s+(?:method|approach|model)|training\s+(?:details|setup)|'
                r'experimental\s+(?:setup|design)|implementation|datasets?)\b',
                re.IGNORECASE,
            ), "methodology"),
            (re.compile(
                r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
                r'(?:results?|findings?|key\s+findings?|experiments?\s+and\s+results?|'
                r'experimental\s+results?|evaluation|performance|benchmarks?|ablation|discussion|analysis)\b',
                re.IGNORECASE,
            ), "key_findings"),
            (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?limitations?\b', re.IGNORECASE), "limitations"),
            (re.compile(
                r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
                r'(?:conclusions?|summary|future\s+work|contributions?|takeaways?)\b',
                re.IGNORECASE,
            ), "conclusion"),
        ]

        metadata_re = re.compile(
            r'^(?:\s*[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\s*$|'
            r'\s*arxiv:\s*\d{4}\.\d{4,5}.*$|'
            r'^\s*[\d\s\-\|]+\s*$|'
            r'^\s*(?:©|\(c\)|copyright|doi:|https?://))',
            re.IGNORECASE,
        )

        current_section = "title"
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            matched = None
            for pattern, bucket in heading_map:
                if pattern.match(stripped) and len(stripped.split()) <= 12:
                    matched = bucket
                    break
            if matched is not None:
                current_section = matched
                continue
            if metadata_re.match(stripped):
                continue
            if current_section == "title" and len(stripped) < 12:
                continue
            sections_text[current_section].append(stripped)

        title = sections_text["title"][0] if sections_text["title"] else "Not Found"
        abstract = "\n".join(sections_text["abstract"]).strip() or "Not Found"
        methodology = "\n".join(sections_text["methodology"]).strip() or "Not Found"
        key_findings = "\n".join(sections_text["key_findings"]).strip() or "Not Found"
        limitations = "\n".join(sections_text["limitations"]).strip() or "Not Found"
        conclusion = "\n".join(sections_text["conclusion"]).strip() or "Not Found"

        # Sentence-signal recovery for missing fields
        all_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        signal_map = [
            ("methodology", re.compile(r'\b(we\s+(?:use|train|propose|implement|design)|our\s+(?:model|method|approach)|trained\s+on)\b', re.IGNORECASE)),
            ("key_findings", re.compile(r'\b(we\s+(?:show|find|demonstrate|achieve|obtain)|outperforms?|accuracy\s+of|significant(?:ly)?)\b', re.IGNORECASE)),
            ("conclusion", re.compile(r'\b(we\s+(?:conclude|summarize)|in\s+(?:conclusion|summary)|future\s+work)\b', re.IGNORECASE)),
        ]
        values = {"methodology": methodology, "key_findings": key_findings, "conclusion": conclusion}
        for field, pat in signal_map:
            if values[field] == "Not Found":
                harvested = [s.strip() for s in all_sentences if pat.search(s) and len(s.strip()) > 35]
                if harvested:
                    values[field] = "\n".join(harvested[:15])

        # Build synthetic chunks for claim extraction
        synth_chunks = [
            ParsedChunk(chunk_id="raw_rf", paper_title=title, section="Results & Findings", page_number=1, text=values["key_findings"]),
            ParsedChunk(chunk_id="raw_concl", paper_title=title, section="Conclusion", page_number=1, text=values["conclusion"]),
        ]
        claims = self._extract_claims_from_chunks(synth_chunks)

        return PaperProfile(
            title=title,
            research_question=abstract.split(".")[0].strip() + "." if abstract != "Not Found" and "." in abstract else "Not Found",
            abstract=abstract,
            methodology=values["methodology"],
            key_findings=values["key_findings"],
            limitations=limitations,
            conclusion=values["conclusion"],
            claims=claims,
        )
