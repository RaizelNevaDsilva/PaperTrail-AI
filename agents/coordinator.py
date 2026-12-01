"""
Coordinator Agent for PaperTrail AI.

Orchestrates provenance-preserving PDF parsing, single-call PaperProfile extraction,
cross-paper comparison, and typed synthesis reporting.
"""

import os
from typing import List

from utils.llm_client import BaseAgent
from utils.pdf_parser import ParsedChunk, ParsedDocument, parse_pdf_to_chunks
from utils.schemas import CrossPaperComparison, PaperProfile, SynthesisReport
from agents.pdf_agent import PDFAnalysisAgent
from agents.comparison_agent import ComparisonAgent
from agents.synthesis_agent import SynthesisAgent


class PaperTrailCoordinator(BaseAgent):
    """
    PaperTrailCoordinator manages the end-to-end research synthesis workflow:
    1. Parse each PDF into provenance-tagged chunks (`paper_title`, `section`, `page_number`).
    2. Extract a typed `PaperProfile` per PDF via `PDFAnalysisAgent` (gemini-3.5-flash-lite).
    3. Compare `PaperProfile`s via `ComparisonAgent` (gemini-3.8-flash).
    4. Synthesize the final `SynthesisReport` via `SynthesisAgent` (gemini-3.8-flash).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.analysis_agent = PDFAnalysisAgent(*args, **kwargs)
        self.comparison_agent = ComparisonAgent(*args, **kwargs)
        self.synthesis_agent = SynthesisAgent(*args, **kwargs)

        self.parsed_documents: List[ParsedDocument] = []
        self.all_chunks: List[ParsedChunk] = []
        self.paper_profiles: List[PaperProfile] = []
        self.paper_analyses: List[dict] = []
        self.comparison_result: CrossPaperComparison | None = None
        self.synthesis_report: SynthesisReport | None = None
        self.execution_status: dict = {}

    def analyze_papers(self, pdf_paths: list) -> str:
        """
        Coordinates parsing, extraction, comparison, and synthesis for `pdf_paths`.

        Returns:
            str: Rendered Markdown synthesis report.
        """
        self.parsed_documents = []
        self.all_chunks = []
        self.paper_profiles = []
        self.paper_analyses = []
        self.comparison_result = None
        self.synthesis_report = None

        if not pdf_paths:
            self.execution_status = {
                "overall_mode": "fallback",
                "key_source": getattr(self.analysis_agent, "key_source", None),
                "stages": {},
                "reasons": ["No PDF files were provided for analysis."],
            }
            return "# PaperTrail AI — Document Synthesis Report\n\nNo PDF files were provided for analysis."

        extraction_stages = []

        for path in pdf_paths:
            parsed_doc = parse_pdf_to_chunks(path)
            self.parsed_documents.append(parsed_doc)
            self.all_chunks.extend(parsed_doc.chunks)

            profile = self.analysis_agent.analyze_document(parsed_doc)
            if not profile.title or profile.title == "Not Found":
                profile.title = parsed_doc.paper_title or os.path.basename(path)

            self.paper_profiles.append(profile)
            self.paper_analyses.append(profile.model_dump())

            extraction_stages.append({
                "paper": profile.title,
                "mode": getattr(self.analysis_agent, "last_execution_mode", "fallback"),
                "model": getattr(self.analysis_agent, "last_model", None),
                "reason": getattr(self.analysis_agent, "last_fallback_reason", None),
                "chunks": len(parsed_doc.chunks),
            })

        comparison_result = self.comparison_agent.compare_papers(self.paper_profiles)
        self.comparison_result = comparison_result
        comparison_stage = {
            "mode": getattr(self.comparison_agent, "last_execution_mode", "fallback"),
            "model": getattr(self.comparison_agent, "last_model", None),
            "reason": getattr(self.comparison_agent, "last_fallback_reason", None),
        }

        synthesis_report = self.synthesis_agent.generate_report(
            comparison_result, self.paper_profiles
        )
        self.synthesis_report = synthesis_report
        synthesis_stage = {
            "mode": getattr(self.synthesis_agent, "last_execution_mode", "fallback"),
            "model": getattr(self.synthesis_agent, "last_model", None),
            "reason": getattr(self.synthesis_agent, "last_fallback_reason", None),
        }

        active_modes = [s["mode"] for s in extraction_stages] + [
            stage["mode"]
            for stage in (comparison_stage, synthesis_stage)
            if stage["mode"] != "skipped"
        ]
        if active_modes and all(m == "gemini" for m in active_modes):
            overall_mode = "gemini"
        elif any(m == "gemini" for m in active_modes):
            overall_mode = "partial"
        else:
            overall_mode = "fallback"

        reasons = []
        for s in extraction_stages:
            if s["mode"] == "fallback" and s["reason"]:
                reasons.append(f"Extraction ({s['paper']}): {s['reason']}")
        if comparison_stage["mode"] == "fallback" and comparison_stage["reason"]:
            reasons.append(f"Comparison: {comparison_stage['reason']}")
        if synthesis_stage["mode"] == "fallback" and synthesis_stage["reason"]:
            reasons.append(f"Synthesis: {synthesis_stage['reason']}")

        self.execution_status = {
            "overall_mode": overall_mode,
            "key_source": getattr(self.analysis_agent, "key_source", None),
            "stages": {
                "extraction": extraction_stages,
                "comparison": comparison_stage,
                "synthesis": synthesis_stage,
            },
            "reasons": reasons,
        }

        return synthesis_report.markdown_report
