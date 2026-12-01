"""
Synthesis Agent for PaperTrail AI.

Synthesizes PaperProfiles and CrossPaperComparison into a typed SynthesisReport
using gemini-3.8-flash structured outputs (with exponential backoff on 429) and
a deterministic Markdown fallback, preserving exact (section, page) citations.
"""

from typing import List, Union

from google.genai import types

from utils.llm_client import (
    BaseAgent,
    MODEL_SYNTHESIS,
    create_genai_client,
    generate_with_backoff,
)
from utils.schemas import (
    ComparativeFinding,
    CrossPaperComparison,
    PaperProfile,
    SynthesisDraft,
    SynthesisReport,
)


class SynthesisAgent(BaseAgent):
    """
    Produces a structured SynthesisReport and rendered Markdown report from
    CrossPaperComparison and PaperProfiles.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.client, self.key_source, self.client_error = create_genai_client()
        self.api_key = bool(self.client)
        self.last_execution_mode = "fallback"
        self.last_fallback_reason = self.client_error
        self.last_model = MODEL_SYNTHESIS
        if self.client_error and self.key_source:
            print(f"Warning: {self.client_error}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_report(
        self,
        comparison_results: Union[CrossPaperComparison, dict],
        paper_analyses: List[Union[PaperProfile, dict]],
    ) -> SynthesisReport:
        """
        Generates a structured SynthesisReport (with `markdown_report` populated).
        Attempts gemini-3.8-flash structured synthesis first, falling back to
        deterministic report formatting when unavailable.
        """
        profiles = [
            p if isinstance(p, PaperProfile) else PaperProfile(**p)
            for p in (paper_analyses or [])
        ]
        comparison = (
            comparison_results
            if isinstance(comparison_results, CrossPaperComparison)
            else self._coerce_legacy_comparison(comparison_results or {})
        )
        titles = [p.title or f"Document {idx + 1}" for idx, p in enumerate(profiles)]

        if len(profiles) < 2:
            self.last_execution_mode = "skipped"
            self.last_fallback_reason = "Fewer than 2 papers provided."
            return self._fallback_synthesis(comparison, profiles, titles, mode="fallback")

        self.last_execution_mode = "fallback"
        self.last_fallback_reason = self.client_error or "Gemini client unavailable"
        self.last_model = MODEL_SYNTHESIS

        if self.client:
            try:
                context = self._build_synthesis_context(comparison, profiles)
                prompt = (
                    "Synthesize the cross-paper comparison and per-paper profiles into a structured SynthesisDraft.\n"
                    "- `executive_summary`: concise, cohesive overview of the corpus and primary takeaway.\n"
                    "- `consensus_highlights`: items classified as 'Consensus'.\n"
                    "- `conditional_divergences`: items classified as 'Conditional Divergence' explaining the condition.\n"
                    "- `direct_contradictions`: items classified as 'Direct Contradiction'.\n"
                    "- Preserve exact `(paper_title, section, page_number)` CitationRef objects in `evidence` for every finding.\n"
                    "- `overall_conclusions`: actionable synthesis conclusion grounded in the evidence."
                )

                response = generate_with_backoff(
                    self.client,
                    model=MODEL_SYNTHESIS,
                    contents=[prompt, context],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SynthesisDraft,
                        temperature=0.1,
                    ),
                )
                draft: SynthesisDraft = response.parsed
                if draft:
                    self.last_execution_mode = "gemini"
                    self.last_fallback_reason = None
                    report = SynthesisReport(
                        executive_summary=draft.executive_summary,
                        consensus_highlights=draft.consensus_highlights,
                        conditional_divergences=draft.conditional_divergences,
                        direct_contradictions=draft.direct_contradictions,
                        methodology_differences=draft.methodology_differences,
                        overall_conclusions=draft.overall_conclusions,
                        paper_titles=titles,
                        execution_mode="gemini",
                    )
                    report.markdown_report = self._render_markdown(report, profiles)
                    return report
                self.last_fallback_reason = "Gemini returned an empty SynthesisDraft payload."
            except Exception as exc:
                self.last_fallback_reason = str(exc)
                print(f"Gemini-powered synthesis failed: {exc}. Falling back to deterministic synthesis.")

        return self._fallback_synthesis(comparison, profiles, titles, mode="fallback")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _coerce_legacy_comparison(self, legacy: dict) -> CrossPaperComparison:
        findings: List[ComparativeFinding] = []
        for item in legacy.get("common_topics", []):
            findings.append(ComparativeFinding(classification="Consensus", topic="Common Topic", summary=str(item)))
        for item in legacy.get("contradictions", []):
            if "no contradiction" not in str(item).lower() and "no direct contradiction" not in str(item).lower():
                findings.append(ComparativeFinding(classification="Direct Contradiction", topic="Contradiction", summary=str(item)))
        return CrossPaperComparison(
            overall_summary="Legacy comparison summary.",
            methodology_differences=[str(d) for d in legacy.get("differences", [])],
            findings=findings,
        )

    def _build_synthesis_context(
        self, comparison: CrossPaperComparison, profiles: List[PaperProfile]
    ) -> str:
        paper_lines = []
        for p in profiles:
            paper_lines.append(
                f"Paper: {p.title}\n"
                f"  RQ: {p.research_question}\n"
                f"  Methodology: {p.methodology[:800]}\n"
                f"  Key Findings: {p.key_findings[:1000]}\n"
                f"  Limitations: {p.limitations[:600]}\n"
                f"  Conclusion: {p.conclusion[:600]}"
            )
        return (
            "=== Paper Profiles ===\n"
            + "\n\n".join(paper_lines)
            + "\n\n=== CrossPaperComparison JSON ===\n"
            + comparison.model_dump_json(indent=2)
        )

    def _fallback_synthesis(
        self,
        comparison: CrossPaperComparison,
        profiles: List[PaperProfile],
        titles: List[str],
        mode: str = "fallback",
    ) -> SynthesisReport:
        consensus = [f for f in comparison.findings if f.classification == "Consensus"]
        divergences = [f for f in comparison.findings if f.classification == "Conditional Divergence"]
        contradictions = [f for f in comparison.findings if f.classification == "Direct Contradiction"]

        if len(profiles) < 2:
            exec_summary = (
                "Single-document profile generated. Upload at least two PDF research papers "
                "to perform cross-paper comparison and contradiction synthesis."
            )
            conclusions = "Upload one or more additional papers to compile a comparative synthesis."
        else:
            exec_summary = comparison.overall_summary or (
                f"Comparative analysis completed across {len(profiles)} documents: "
                f"{len(consensus)} consensus point(s), {len(divergences)} conditional divergence(s), "
                f"and {len(contradictions)} direct contradiction(s)."
            )
            if contradictions:
                conclusions = (
                    f"The corpus exhibits {len(contradictions)} direct contradiction(s) alongside "
                    f"{len(divergences)} conditional divergence(s). Inspect the cited sections and pages "
                    "below to reconcile opposing outcomes."
                )
            elif divergences:
                conclusions = (
                    f"No direct contradictions were detected; however, {len(divergences)} conditional "
                    "divergence(s) highlight differences attributable to datasets, scale, or experimental design."
                )
            else:
                conclusions = (
                    "The analyzed papers demonstrate consistent findings and compatible methodologies "
                    "with no direct contradictions detected."
                )

        report = SynthesisReport(
            executive_summary=exec_summary,
            consensus_highlights=consensus,
            conditional_divergences=divergences,
            direct_contradictions=contradictions,
            methodology_differences=comparison.methodology_differences,
            overall_conclusions=conclusions,
            paper_titles=titles,
            execution_mode=mode,
        )
        report.markdown_report = self._render_markdown(report, profiles)
        return report

    def _format_citations(self, finding: ComparativeFinding) -> str:
        if not finding.evidence:
            return ""
        refs = [
            f"[{ref.paper_title}, {ref.section}, p.{ref.page_number}]"
            for ref in finding.evidence
        ]
        return " " + " ".join(refs)

    def _format_finding_bullets(self, items: List[ComparativeFinding], empty_msg: str) -> str:
        if not items:
            return empty_msg
        lines = []
        for item in items:
            cites = self._format_citations(item)
            cond = f" *(Condition: {item.condition_or_explanation})*" if item.condition_or_explanation else ""
            lines.append(f"- **{item.topic}**: {item.summary}{cond}{cites}")
        return "\n".join(lines)

    def _render_markdown(self, report: SynthesisReport, profiles: List[PaperProfile]) -> str:
        papers_md = "\n".join(
            f"- **{p.title}** — *RQ:* {p.research_question[:220]}"
            for p in profiles
        ) or "- No documents provided."

        consensus_md = self._format_finding_bullets(
            report.consensus_highlights,
            "No cross-paper consensus findings were identified.",
        )
        divergence_md = self._format_finding_bullets(
            report.conditional_divergences,
            "No conditional divergences were flagged.",
        )
        contradiction_md = self._format_finding_bullets(
            report.direct_contradictions,
            "No direct contradictions were detected across comparable claims.",
        )
        method_md = (
            "\n".join(f"- {m}" for m in report.methodology_differences)
            if report.methodology_differences
            else "No significant methodology differences were flagged."
        )

        return (
            "# PaperTrail AI — Document Synthesis Report\n\n"
            "## 1. Executive Summary\n"
            f"{report.executive_summary}\n\n"
            "### Analyzed Corpus\n"
            f"{papers_md}\n\n"
            "## 2. Consensus\n"
            f"{consensus_md}\n\n"
            "## 3. Conditional Divergence\n"
            f"{divergence_md}\n\n"
            "## 4. Direct Contradiction\n"
            f"{contradiction_md}\n\n"
            "## 5. Methodology Differences\n"
            f"{method_md}\n\n"
            "## 6. Overall Conclusions\n"
            f"{report.overall_conclusions}\n"
        )
