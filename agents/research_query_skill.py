"""
Research Query Skill for PaperTrail AI.

Answers user questions about uploaded papers using already-extracted paper analyses.
Does not reprocess PDFs. Operates entirely on the structured analysis dicts produced
by PDFAnalysisAgent.
"""

import re


class ResearchQuerySkill:
    """
    Routes a natural-language question to the most relevant answer strategy:

      - abstract      — research topic / aim / purpose
      - methodology   — methods / approach / technique / training
      - key_findings  — results / outcomes / performance / metrics
      - conclusion    — conclusions / limitations / future work
      - comparison    — compare / differ / improve / versus / vs / advantage
      - fallback      — cross-field summary when no intent matches
    """

    # ---------------------------------------------------------------------------
    # Intent routing vocabulary
    # ---------------------------------------------------------------------------

    # Comparison intent — checked with short-circuit priority in _detect_intent
    # so that "compare methodologies" resolves as comparison, not methodology.
    _COMPARISON_PATTERN = re.compile(
        r'\b(compar(?:e|ing|ison|isons?)|differ(?:ence|ences|ent|s)?|'
        r'versus|vs\.?|'
        r'introduc(?:e|es|ed|ing)|introduc(?:tion)?s?|'
        r'improv(?:e|es|ed|ing|ement|ements?)|'
        r'better\s+than|over(?:\s+bert|\s+gpt|\s+the\s+baseline)?|'
        r'advantage[s]?|'
        r'contrast(?:s|ing|ed)?|'
        r'distinguish(?:es|ed|ing)?|'
        r'between\s+(?:the\s+)?(?:two|these|those|papers?|models?|approaches?))\b',
        re.IGNORECASE,
    )

    _INTENT_PATTERNS = [
        (
            "abstract",
            re.compile(
                r'\b(research question|topic|aim|objective|purpose|about|focus|'
                r'investigat|study|address|problem|motivat)\b',
                re.IGNORECASE,
            ),
        ),
        (
            "methodology",
            re.compile(
                r'\b(method|methodology|approach|technique|algorithm|model|'
                r'framework|design|procedure|implement|experiment|train|dataset|'
                r'data\s+collect|evaluat|tool|instrument)\b',
                re.IGNORECASE,
            ),
        ),
        (
            "key_findings",
            re.compile(
                r'\b(findings?|results?|outcomes?|performances?|accuracy|'
                r'metrics?|scores?|achiev|shows?|demonstrat|reports?|measur|'
                r'compars?|outperforms?|significant|discovers?|observ)\b',
                re.IGNORECASE,
            ),
        ),
        (
            "conclusion",
            re.compile(
                r'\b(conclusions?|recommends?|implications?|future|limitations?|'
                r'suggests?|contribut|impacts?|takeaways?|lessons?|next\s+steps?)\b',
                re.IGNORECASE,
            ),
        ),
    ]

    # Human-readable labels used in formatted output
    _SECTION_LABELS = {
        "abstract":     "Research Question / Topic",
        "methodology":  "Methodology",
        "key_findings": "Key Findings",
        "conclusion":   "Conclusion",
    }

    # Sections included in a comparison answer, in display order
    _COMPARISON_SECTIONS = [
        ("methodology",  "Methodology"),
        ("key_findings", "Key Findings"),
        ("conclusion",   "Conclusions & Contributions"),
    ]

    # Phrases that signal a contribution or differentiating claim within a sentence.
    # Used by _extract_comparison_highlights to surface the most relevant sentences.
    _CONTRIBUTION_SIGNALS = re.compile(
        r'\b(we\s+(?:introduce|present|propose|show|demonstrate|find|achieve|'
        r'improve|extend|outperform|train|develop)|'
        r'unlike\s+(?:previous|prior|existing|bert|gpt|\w+)|'
        r'in\s+contrast\s+to|compared\s+to|'
        r'our\s+(?:model|approach|method|framework|results?|key|main)|'
        r'the\s+(?:key|main|primary|novel|core)\s+(?:contribution|difference|'
        r'improvement|advantage|innovation)|'
        r'improves?\s+(?:over|upon)|'
        r'outperforms?\s+(?:bert|gpt|roberta|prior|previous|existing|all)|'
        r'better\s+than|superior\s+to|'
        r'does\s+not\s+(?:use|require|rely)|'
        r'removes?|replaces?|eliminates?|avoids?)\b',
        re.IGNORECASE,
    )

    # ---------------------------------------------------------------------------
    # Public interface
    # ---------------------------------------------------------------------------

    def answer_question(self, question: str, paper_analyses: list) -> str:
        """
        Answers a natural-language question using pre-extracted paper analyses.

        Args:
            question (str): The user's question.
            paper_analyses (list): List of analysis dicts from PDFAnalysisAgent.

        Returns:
            str: A formatted markdown answer.
        """
        if not question or not question.strip():
            return "_Please enter a question._"

        if not paper_analyses:
            return "_No paper analyses are available to answer from._"

        intent = self._detect_intent(question)

        if intent == "comparison":
            return self._answer_comparison(question, paper_analyses)
        elif intent:
            return self._answer_from_section(question, intent, paper_analyses)
        else:
            return self._answer_cross_section(question, paper_analyses)

    # ---------------------------------------------------------------------------
    # Intent detection
    # ---------------------------------------------------------------------------

    def _detect_intent(self, question: str) -> str | None:
        """
        Returns the best-matching intent key, or None if no pattern matches.

        Comparison is checked first with short-circuit priority: if any comparison
        keyword appears in the question, comparison wins regardless of how many
        methodology/findings keywords also appear.  This ensures questions like
        "how do their methodologies differ?" resolve as comparison, not methodology.

        For all other intents, the pattern that produces the most matches wins.
        """
        # Short-circuit: any comparison signal takes priority
        if self._COMPARISON_PATTERN.search(question):
            return "comparison"

        best_intent = None
        best_count = 0

        for intent, pattern in self._INTENT_PATTERNS:
            matches = pattern.findall(question)
            if len(matches) > best_count:
                best_count = len(matches)
                best_intent = intent

        return best_intent

    # ---------------------------------------------------------------------------
    # Comparison answer
    # ---------------------------------------------------------------------------

    def _answer_comparison(self, question: str, paper_analyses: list) -> str:
        """
        Produces a side-by-side comparison of all papers across methodology,
        key findings, and conclusions.

        Structure:
          1. Question header
          2. For each compared section: per-paper content blocks
          3. For exactly two papers: explicit "Key Differences" bullet list
             derived from contribution-signal sentence extraction
          4. For 3+ papers: a high-level summary note instead of pairwise diffs
        """
        lines = [f"**Question:** {question}\n"]
        lines.append("---")

        # ---- Section-by-section side-by-side breakdown ----------------------
        for section_key, section_label in self._COMPARISON_SECTIONS:
            lines.append(f"## {section_label}\n")

            for paper in paper_analyses:
                title = paper.get("title", "Untitled Paper")
                content = paper.get(section_key, "").strip()

                if not content or content == "Not Found":
                    lines.append(f"**{title}**\n_Not extracted._\n")
                    continue

                # Show up to 500 chars per paper per section — enough context
                # for a comparison without overwhelming the reader
                display = (
                    content if len(content) <= 500
                    else content[:500].rsplit(" ", 1)[0] + "…"
                )
                lines.append(f"**{title}**\n{display}\n")

            lines.append("---")

        # ---- Key differences / contributions --------------------------------
        if len(paper_analyses) == 2:
            lines.append("## Key Differences & Contributions\n")
            diff_bullets = self._extract_pairwise_highlights(
                paper_analyses[0], paper_analyses[1]
            )
            if diff_bullets:
                lines.extend(diff_bullets)
            else:
                lines.append(
                    "_No explicit contribution or differentiating sentences "
                    "were detected — refer to the section breakdowns above._"
                )

        elif len(paper_analyses) > 2:
            lines.append("## Contributions Summary\n")
            lines.append(
                "_Comparing more than two papers — per-paper contribution "
                "highlights are shown below._\n"
            )
            for paper in paper_analyses:
                title = paper.get("title", "Untitled Paper")
                highlights = self._extract_single_paper_highlights(paper)
                if highlights:
                    lines.append(f"**{title}**")
                    lines.extend(highlights)
                    lines.append("")

        return "\n".join(lines)

    # ---------------------------------------------------------------------------
    # Contribution / highlight extraction helpers
    # ---------------------------------------------------------------------------

    def _extract_single_paper_highlights(self, paper: dict) -> list[str]:
        """
        Extracts up to 3 sentences from a single paper's methodology, findings,
        and conclusion fields that contain contribution-signal phrases.
        Returns a list of markdown bullet strings.
        """
        combined_text = " ".join([
            paper.get("methodology",  "") or "",
            paper.get("key_findings", "") or "",
            paper.get("conclusion",   "") or "",
        ])

        return self._highlight_sentences(combined_text, max_sentences=3)

    def _extract_pairwise_highlights(
        self, paper_a: dict, paper_b: dict
    ) -> list[str]:
        """
        For a two-paper comparison, extracts contribution-signal sentences from
        each paper and labels them so the reader can see what each paper claims
        as its own advance.

        Returns a list of markdown bullet strings interleaved by paper.
        """
        bullets = []

        for paper in (paper_a, paper_b):
            title = paper.get("title", "Untitled Paper")
            highlights = self._extract_single_paper_highlights(paper)
            if highlights:
                bullets.append(f"**{title}:**")
                bullets.extend(highlights)
                bullets.append("")

        return bullets

    def _highlight_sentences(self, text: str, max_sentences: int = 3) -> list[str]:
        """
        Splits text into sentences, filters to those containing a contribution
        signal, and returns up to max_sentences as markdown bullet strings.

        Uses a simple sentence splitter that avoids breaking on abbreviations
        by requiring the next token to start with a capital letter.
        """
        if not text or text.strip() == "Not Found":
            return []

        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text.strip())

        selected = []
        for sentence in sentences:
            sentence = sentence.strip()
            if (
                len(sentence) > 40
                and self._CONTRIBUTION_SIGNALS.search(sentence)
            ):
                # Trim very long sentences to keep bullets scannable
                display = (
                    sentence if len(sentence) <= 200
                    else sentence[:200].rsplit(" ", 1)[0] + "…"
                )
                selected.append(f"- {display}")
                if len(selected) >= max_sentences:
                    break

        return selected

    # ---------------------------------------------------------------------------
    # Focused single-section answer (unchanged from original)
    # ---------------------------------------------------------------------------

    def _answer_from_section(
        self, question: str, section: str, paper_analyses: list
    ) -> str:
        """
        Builds an answer by extracting the target section from each paper
        and composing a per-paper response block.
        """
        label = self._SECTION_LABELS[section]
        lines = [f"**Question:** {question}\n"]
        lines.append(f"_Answering from the **{label}** section of each paper._\n")
        lines.append("---")

        any_content = False

        for paper in paper_analyses:
            title = paper.get("title", "Untitled Paper")
            content = paper.get(section, "").strip()

            if not content or content == "Not Found":
                lines.append(f"**{title}**\n_This section was not extracted for this paper._\n")
                continue

            any_content = True
            display = content if len(content) <= 600 else content[:600].rsplit(" ", 1)[0] + "…"
            lines.append(f"**{title}**\n{display}\n")

        if not any_content:
            lines.append(
                "_None of the uploaded papers had extractable content "
                f"in the {label} section._"
            )

        return "\n".join(lines)

    # ---------------------------------------------------------------------------
    # Cross-section fallback answer (unchanged from original)
    # ---------------------------------------------------------------------------

    def _answer_cross_section(self, question: str, paper_analyses: list) -> str:
        """
        When no single section clearly matches the question, produces a compact
        per-paper summary hitting all four sections.
        """
        lines = [f"**Question:** {question}\n"]
        lines.append(
            "_No specific section matched your question — showing a full summary "
            "of each paper._\n"
        )
        lines.append("---")

        for paper in paper_analyses:
            title = paper.get("title", "Untitled Paper")
            lines.append(f"### {title}\n")

            for section, label in self._SECTION_LABELS.items():
                content = paper.get(section, "").strip()
                if content and content != "Not Found":
                    display = (
                        content if len(content) <= 300
                        else content[:300].rsplit(" ", 1)[0] + "…"
                    )
                    lines.append(f"**{label}:** {display}\n")

        return "\n".join(lines)
