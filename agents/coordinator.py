"""
Coordinator Agent for PaperTrail AI.

Orchestrates the multi-agent system by receiving requests, delegating PDF analysis,
comparison, and synthesis tasks to their respective agents, and returning the final results.
"""

import os

try:
    from google.antigravity import Agent
    HAS_ANTIGRAVITY = True
except ImportError:
    # Pure Python fallback Mock class to allow standalone execution on Windows ARM64
    # without the google-antigravity package installed.
    class Agent:
        def __init__(self, *args, **kwargs):
            pass
    HAS_ANTIGRAVITY = False

# Import local modules for parser and agents
from utils.pdf_parser import extract_text_from_pdf
from agents.pdf_agent import PDFAnalysisAgent
from agents.comparison_agent import ComparisonAgent
from agents.synthesis_agent import SynthesisAgent

class PaperTrailCoordinator(Agent):
    """
    PaperTrailCoordinator manages the overall document workflow:
    1. Parsing PDF files to extract text.
    2. Analyzing each document individually using PDFAnalysisAgent.
    3. Comparing the documents pairwise using ComparisonAgent.
    4. Synthesizing the comparison details and analyses into a final report using SynthesisAgent.
    """

    def __init__(self, *args, **kwargs):
        """
        Initializes the coordinator and instantiates the sub-agents,
        passing configuration parameters down to remain compatible with
        the Google Antigravity SDK architecture.
        """
        super().__init__(*args, **kwargs)

        # Instantiate child agents
        self.analysis_agent = PDFAnalysisAgent(*args, **kwargs)
        self.comparison_agent = ComparisonAgent(*args, **kwargs)
        self.synthesis_agent = SynthesisAgent(*args, **kwargs)

    def analyze_papers(self, pdf_paths: list) -> str:
        """
        Coordinates the parsing, analysis, comparison, and report generation processes
        for a list of PDF documents.

        Args:
            pdf_paths (list): A list of paths (strings) to PDF files to analyze.

        Returns:
            str: A formatted markdown synthesis report summarizing the documents.
        """
        # Handle cases where no files are provided
        if not pdf_paths:
            return "# PaperTrail AI - Document Synthesis Report\n\nNo PDF files were provided for analysis."

        # List to collect analysis results for each paper.
        # Also stored on self so the caller (app.py) can read it via
        # coordinator.paper_analyses without us returning a second value.
        paper_analyses = []
        self.paper_analyses = []

        # Process each document
        for path in pdf_paths:
            # 1. Parse PDF file to extract text
            extracted_text = extract_text_from_pdf(path)

            # 2. Analyze the extracted text using the PDF Analysis Agent
            analysis = self.analysis_agent.analyze_text(extracted_text)

            # 3. Fallback: If no title was found by the agent, default to the file name
            if analysis.get("title") == "Not Found" or not analysis.get("title"):
                analysis["title"] = os.path.basename(path)

            # Append the analysis results to both the local list and the instance
            # attribute so app.py can access it via coordinator.paper_analyses
            paper_analyses.append(analysis)
            self.paper_analyses.append(analysis)

        # 4. Compare all analyzed papers using the Comparison Agent
        comparison_results = self.comparison_agent.compare_papers(paper_analyses)

        # 5. Synthesize comparison results and individual analyses into a final report
        final_report = self.synthesis_agent.generate_report(comparison_results, paper_analyses)

        return final_report
