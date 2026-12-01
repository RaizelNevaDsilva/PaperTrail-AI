"""
Typed Pydantic contracts shared across PDF parsing, extraction, comparison,
synthesis, and grounded research Q&A.
"""

from typing import List, Literal
from pydantic import BaseModel, Field


class CitationRef(BaseModel):
    """Exact provenance pointer to a section and page within a paper."""

    paper_title: str
    section: str
    page_number: int


class ClaimItem(BaseModel):
    """A single atomic finding or claim extracted from a paper with provenance."""

    claim_text: str
    topic_or_task: str = ""
    metric_or_outcome: str = ""
    dataset_or_condition: str = ""
    polarity: Literal["positive", "negative", "neutral", "mixed"] = "neutral"
    section: str = "Results & Findings"
    page_number: int = 1


class PaperProfile(BaseModel):
    """Structured per-paper profile extracted in a single LLM or fallback pass."""

    title: str
    authors: List[str] = Field(default_factory=list)
    research_question: str = "Not Found"
    abstract: str = "Not Found"
    methodology: str = "Not Found"
    key_findings: str = "Not Found"
    limitations: str = "Not Found"
    conclusion: str = "Not Found"
    claims: List[ClaimItem] = Field(default_factory=list)


class ComparativeFinding(BaseModel):
    """A cross-paper comparison finding classified by agreement/divergence type."""

    classification: Literal[
        "Consensus",
        "Conditional Divergence",
        "Direct Contradiction",
    ]
    topic: str
    summary: str
    condition_or_explanation: str = ""
    evidence: List[CitationRef] = Field(default_factory=list)


class CrossPaperComparison(BaseModel):
    """Structured output of ComparisonAgent across two or more PaperProfiles."""

    overall_summary: str
    methodology_differences: List[str] = Field(default_factory=list)
    findings: List[ComparativeFinding] = Field(default_factory=list)


class SynthesisDraft(BaseModel):
    """Structured synthesis narrative returned by SynthesisAgent's LLM call."""

    executive_summary: str
    consensus_highlights: List[ComparativeFinding] = Field(default_factory=list)
    conditional_divergences: List[ComparativeFinding] = Field(default_factory=list)
    direct_contradictions: List[ComparativeFinding] = Field(default_factory=list)
    methodology_differences: List[str] = Field(default_factory=list)
    overall_conclusions: str


class SynthesisReport(SynthesisDraft):
    """Final SynthesisAgent output including rendered Markdown report."""

    paper_titles: List[str] = Field(default_factory=list)
    markdown_report: str = ""
    execution_mode: Literal["gemini", "fallback"] = "fallback"


class GroundedAnswer(BaseModel):
    """Structured response produced by ResearchQuerySkill with citation grounding."""

    answer: str
    abstained: bool = False
    abstention_reason: str = ""
    citations: List[CitationRef] = Field(default_factory=list)
    execution_mode: Literal["gemini", "fallback"] = "fallback"
