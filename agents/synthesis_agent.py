"""
Synthesis Agent for PaperTrail AI.

Responsible for synthesizing analysis and comparison results into a cohesive final report,
executive summary, or structured markdown output.
"""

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

class SynthesisAgent(Agent):
    """
    SynthesisAgent synthesizes the individual document analyses and the comparison results
    into a structured markdown report.
    """

    def __init__(self, *args, **kwargs):
        """
        Initializes the SynthesisAgent.
        Passes all configuration arguments to the parent Google Antigravity Agent.
        """
        super().__init__(*args, **kwargs)

    def generate_report(self, comparison_results: dict, paper_analyses: list) -> str:
        """
        Generates a readable, structured markdown report by formatting and summarizing
        comparison details and paper metadata.

        Args:
            comparison_results (dict): The output dictionary from ComparisonAgent.compare_papers().
            paper_analyses (list): The list of analyzed paper dictionaries from PDFAnalysisAgent.

        Returns:
            str: A formatted markdown report.
        """
        # Extract titles of all papers
        titles = [paper.get("title", f"Document {idx + 1}") for idx, paper in enumerate(paper_analyses)]

        # --- 1. Executive Summary Section ---
        exec_summary_lines = [
            "This synthesis report covers the analysis of the following document(s):"
        ]
        for title in titles:
            exec_summary_lines.append(f"- **{title}**")
        
        if len(paper_analyses) < 2:
            exec_summary_lines.append("\n*Note: At least two documents are required for a full comparative synthesis.*")
        else:
            exec_summary_lines.append("\nOur agents performed a cross-document analysis mapping methodology overlaps, comparing key findings, and flagging contradictions.")

        executive_summary = "\n".join(exec_summary_lines)

        # --- 2. Common Topics Section ---
        common_topics_list = comparison_results.get("common_topics", [])
        if common_topics_list:
            common_topics = "\n".join([f"- {item}" for item in common_topics_list])
        else:
            common_topics = "No major methodology or findings overlaps were detected."

        # --- 3. Key Differences Section ---
        differences_list = comparison_results.get("differences", [])
        if differences_list:
            key_differences = "\n".join([f"- {item}" for item in differences_list])
        else:
            key_differences = "No significant differences in methodology or findings were flagged."

        # --- 4. Potential Contradictions Section ---
        contradictions_list = comparison_results.get("contradictions", [])

        real_contradictions = [
            item for item in contradictions_list
            if "no direct contradiction" not in item.lower()
            and "no contradiction" not in item.lower()
        ]

        if real_contradictions:
            potential_contradictions = "\n".join([f"- {item}" for item in real_contradictions])
        else:
            potential_contradictions = "No potential contradictions or opposing metrics were detected."

        # --- 5. Conclusions Section ---
        if len(paper_analyses) >= 2:
            if real_contradictions:
                conclusions = (
                    f"The documents discuss closely aligned subject matter but display {len(real_contradictions)} potential "
                    f"contradiction(s) in their findings. Closer human inspection is recommended to verify the opposing trends."
                )
            else:
                conclusions = (
                    "The documents display consistent findings and compatible methodologies. There is a high degree "
                    "of alignment across the corpus, suggesting robust consensus among the analyzed sources."
                )
        else:
            conclusions = "Upload more documents to compile a comparative consensus and final synthesis conclusion."

        # Constructing the full report using formatted strings
        report_template = """# PaperTrail AI - Document Synthesis Report

## 1. Executive Summary
{executive_summary}

## 2. Common Topics & Similarities
{common_topics}

## 3. Key Differences
{key_differences}

## 4. Potential Contradictions
{potential_contradictions}

## 5. Conclusions
{conclusions}
"""

        return report_template.format(
            executive_summary=executive_summary,
            common_topics=common_topics,
            key_differences=key_differences,
            potential_contradictions=potential_contradictions,
            conclusions=conclusions
        )

