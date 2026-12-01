# PaperTrail AI

## Multi-Agent Research Paper Analysis & Grounded Synthesis System

PaperTrail AI is a multi-agent research paper analysis system that parses multi-column academic PDFs with page/section provenance, extracts structured paper profiles, classifies cross-paper consensus, conditional divergences, and direct contradictions, generates synthesis reports, and answers questions with inline `[Paper, Sec, p.X]` citations and explicit abstention when evidence is missing.

The system is designed to run **100% free** on a Google AI Studio free-tier API key (`gemini-3.5-flash-lite` + `gemini-3.8-flash`) and local open-source Python libraries (`PyMuPDF`, `Pydantic`, `rank-bm25`, and local TF-IDF), with exponential backoff on HTTP 429 rate limits and a deterministic rule-based fallback.

---

# Problem Statement

Researchers studying multiple papers for a literature review must manually:

* Read lengthy, two-column academic PDFs and parse tables
* Extract research questions, methodologies, findings, limitations, and conclusions
* Distinguish true contradictions from differences in datasets, scale, or setup
* Track exact section and page provenance for every claim
* Answer targeted follow-up questions without hallucinating unsupported claims

PaperTrail AI automates this workflow using a typed multi-agent pipeline with provenance tracking, grounded synthesis, and local hybrid retrieval.

---

# Solution & Key Features

1. **Provenance-Preserving PDF Parsing (`PyMuPDF` / `fitz`)**: Reconstructs two-column reading order, extracts ruled/booktabs tables as Markdown, isolates `Introduction`, `Related Work`, `References`, and `Appendix`, and emits `ParsedChunk` objects tagged with `paper_title`, `section`, and `page_number`.
2. **Single-Call Structured Extraction (`gemini-3.5-flash-lite`)**: Extracts a typed `PaperProfile` per PDF (title, authors, research question, abstract, methodology, key findings, limitations, conclusion, and atomic `ClaimItem` records with section/page provenance) in one structured call.
3. **Claim-Level Cross-Paper Comparison (`gemini-3.8-flash`)**: Produces a `CrossPaperComparison` classifying cross-paper findings into **Consensus**, **Conditional Divergence**, and **Direct Contradiction** with `CitationRef(paper_title, section, page_number)` pointers.
4. **Grounded Synthesis Reporting (`gemini-3.8-flash`)**: Generates a `SynthesisReport` and structured Markdown report preserving exact `[Paper, Section, p.X]` citations.
5. **Grounded Q&A with Abstention (`rank-bm25` + Local TF-IDF + `gemini-3.5-flash-lite`)**: Retrieves top-$k$ evidence chunks locally in Python and generates answers with inline `[Paper, Sec, p.X]` citations—or explicitly abstains when supporting evidence is absent.
6. **Config Visibility, 429 Backoff & Deterministic Fallback**: Supports both `GEMINI_API_KEY` and `GOOGLE_API_KEY`, retries HTTP 429 rate limits with exponential backoff, surfaces an explicit UI execution-mode banner (`Gemini AI` vs. `Partial` vs. `Rule-Based Fallback`), and falls back cleanly to local heuristics when offline or rate-limited.

---

# Technology Stack

| Component | Technology |
| :--- | :--- |
| Programming Language | Python 3.11 |
| Frontend | Streamlit |
| Extraction & Q&A LLM | Google Gemini API (`gemini-3.5-flash-lite`, free tier) |
| Comparison & Synthesis LLM | Google Gemini API (`gemini-3.8-flash`, free tier) |
| Typed Agent Contracts | Pydantic (`PaperProfile`, `CrossPaperComparison`, `SynthesisReport`, `GroundedAnswer`) |
| Local Hybrid Retrieval | `rank-bm25` (`BM25Okapi`) + Local TF-IDF Cosine Similarity + RRF |
| PDF Processing | PyMuPDF (`fitz`) |
| Evaluation Harness | `eval/benchmark.py` (offline + optional `--live` mode) |
| State Management | Streamlit Session State |

---

# System Architecture

> [!NOTE]
> The architecture diagram and UI screenshots below are from the **v1 release**. The backend has since been upgraded across Milestones 1–4 (PyMuPDF provenance chunking, typed Pydantic schemas, `gemini-3.5-flash-lite` / `gemini-3.8-flash` routing, 429 backoff, execution-mode status banners, and local BM25 + TF-IDF grounded Q&A with abstention). A UI redesign and updated screenshots are planned for a separate phase.

## Architecture Diagram (v1 Reference)

![Architecture](images/architecture.png)

---

## Architecture Components (Current v2 Backend)

### 1. Streamlit User Interface ([app.py](app.py))
* Uploads multiple PDFs safely into temporary storage and runs `PaperTrailCoordinator`.
* Displays an explicit **Execution Mode Banner** indicating whether Gemini AI (`gemini-3.5-flash-lite` / `gemini-3.8-flash`) or the Rule-Based Fallback handled the run (and any fallback reason).
* Persists `report`, `paper_analyses`, `paper_chunks`, `comparison_result`, and `query_answer` in `st.session_state`.

### 2. Coordinator ([agents/coordinator.py](agents/coordinator.py))
* Orchestrates `parse_pdf_to_chunks` → `PDFAnalysisAgent.analyze_document` → `ComparisonAgent.compare_papers` → `SynthesisAgent.generate_report`.
* Aggregates per-stage `execution_status` (`gemini`, `partial`, or `fallback`) and retains `all_chunks` for downstream grounded Q&A.

### 3. PDF Parser ([utils/pdf_parser.py](utils/pdf_parser.py))
* Uses PyMuPDF (`fitz`) block geometry to reconstruct two-column academic reading order across spanning and columnar bands.
* Extracts ruled tables as Markdown (`is_table=True`) and segments pages into canonical sections (`Abstract`, `Introduction`, `Related Work`, `Methodology`, `Results & Findings`, `Discussion`, `Limitations`, `Conclusion`, `References`, `Appendix`).
* Outputs `ParsedDocument` and `ParsedChunk(chunk_id, paper_title, section, page_number, text, is_table)`.

### 4. PDF Analysis Agent ([agents/pdf_agent.py](agents/pdf_agent.py))
* Consumes provenance-tagged chunks and extracts a typed `PaperProfile` (including atomic `ClaimItem` objects) in a single `gemini-3.5-flash-lite` structured call per PDF.
* Falls back to section-grouped chunk aggregation and sentence-level claim harvesting when Gemini is unavailable or rate-limited after backoff.

### 5. Comparison Agent ([agents/comparison_agent.py](agents/comparison_agent.py))
* Uses `gemini-3.8-flash` structured outputs (`CrossPaperComparison`)—or a topic/metric claim-aligned heuristic fallback—to classify cross-paper findings into:
  * **Consensus**
  * **Conditional Divergence**
  * **Direct Contradiction**
* Attaches `CitationRef(paper_title, section, page_number)` evidence pointers to each finding.

### 6. Synthesis Agent ([agents/synthesis_agent.py](agents/synthesis_agent.py))
* Uses `gemini-3.8-flash` (`SynthesisDraft` → `SynthesisReport`) or a deterministic Markdown formatter to assemble the final report with Executive Summary, Consensus, Conditional Divergence, Direct Contradiction, Methodology Differences, and Overall Conclusions—preserving inline `[Paper, Section, p.X]` citations.

### 7. Research Query Skill ([agents/research_query_skill.py](agents/research_query_skill.py))
* Runs completely local hybrid retrieval (`HybridChunkRetriever` combining `BM25Okapi` + TF-IDF cosine similarity + RRF) over parsed chunks.
* Answers questions via `gemini-3.5-flash-lite` (`GroundedAnswer`) with inline `[Paper, Sec, p.X]` citations, verified against corpus chunk metadata.
* Enforces **explicit abstention** (`abstained=True`) both at the retrieval threshold gate and in the LLM prompt when evidence is missing.

### 8. Shared LLM Client, Backoff & Typed Schemas ([utils/llm_client.py](utils/llm_client.py), [utils/schemas.py](utils/schemas.py))
* Resolves `GEMINI_API_KEY` or `GOOGLE_API_KEY` from `.env`.
* Wraps all Gemini calls in `generate_with_backoff` (exponential backoff with proportional jitter on HTTP 429 / `RESOURCE_EXHAUSTED`).
* Defines shared Pydantic contracts across all agents.

---

# Project Structure

```text
PaperTrail-AI/
│
├── agents/
│   ├── comparison_agent.py
│   ├── coordinator.py
│   ├── pdf_agent.py
│   ├── research_query_skill.py
│   └── synthesis_agent.py
│
├── eval/
│   └── benchmark.py
│
├── images/
│   └── ... (v1 UI & architecture visuals)
│
├── utils/
│   ├── llm_client.py
│   ├── pdf_parser.py
│   └── schemas.py
│
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

---

# Installation & Setup

## Prerequisites

* Python **3.11+** (tested with Python 3.11.18 in Conda/Miniforge on Ubuntu WSL `aarch64`)
* Free Google AI Studio Gemini API Key (optional for offline/fallback testing)

### 1. Create Environment & Install Dependencies

```bash
conda create -n papertrail python=3.11 pip -y
conda activate papertrail
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root directory and set **either** `GEMINI_API_KEY` or `GOOGLE_API_KEY` (both are supported across all agents):

```env
GEMINI_API_KEY=your_gemini_api_key
# Or alternatively:
# GOOGLE_API_KEY=your_gemini_api_key
```

Replace `your_gemini_api_key` with your free Google AI Studio Gemini API key. If neither variable is set (or if HTTP 429 rate limits persist after exponential backoff), the UI banner indicates that the run used the rule-based fallback.

### 3. Run the Verification Benchmark

```bash
python eval/benchmark.py         # Offline suite (zero API cost)
python eval/benchmark.py --live  # Optional live free-tier Gemini pass
```

### 4. Run the Application

```bash
streamlit run app.py
```

---

# Usage

1. Launch the application with `streamlit run app.py`.
2. Upload two or more research papers in PDF format.
3. Click **Analyze Papers** to run provenance parsing, extraction, comparison, and synthesis.
4. Check the status banner above the report to confirm whether **Gemini AI** or the **Rule-Based Fallback** ran.
5. Review **Consensus**, **Conditional Divergence**, **Direct Contradiction**, and **Methodology Differences** with `[Paper, Section, p.X]` citations.
6. Use the **Research Query Skill** to ask questions over the uploaded corpus; grounded answers include inline citations, and unsupported questions trigger explicit abstention.

---

# Application Screenshots (v1 UI)

> [!NOTE]
> The screenshots below show the original **v1 UI** before the upcoming frontend redesign. Current backend runs additionally include the execution-mode banner, the v2 synthesis report structure (`Consensus`, `Conditional Divergence`, `Direct Contradiction`), and inline `[Paper, Sec, p.X]` citations + abstention indicators in Q&A.

## Home Screen (v1 UI)

The landing page allows users to upload multiple PDF research papers and start the multi-agent workflow.

![Home Screen](images/home_screen.png)

## Executive Summary (v1 UI)

High-level overview of the analyzed papers generated after document processing.

![Executive Summary](images/executive_summary.png)

## Common Topics & Similarities (v1 UI)

Cross-paper overlap view (superseded in the v2 backend by the **Consensus** section with `(section, page)` citations).

![Common Topics & Similarities](images/common_topics.png)

## Key Differences & Contradictions (v1 UI)

Cross-paper divergence view (superseded in the v2 backend by **Conditional Divergence**, **Direct Contradiction**, and **Methodology Differences**).

![Key Differences & Contradictions](images/key_differences_contradictions.png)

## Research Query Skill (v1 UI)

Natural-language Q&A interface below the synthesis report (now backed by local BM25 + TF-IDF hybrid retrieval, inline citations, and explicit abstention).

![Research Query Skill](images/conclusion_query_skill.png)

### Methodology & Key Findings Response (v1 UI)

![Methodology & Key Findings](images/methodology_key_findings.png)

### Conclusions & Contributions Response (v1 UI)

![Conclusions & Contributions](images/contributions_analysis.png)

---

# Future Enhancements

* Frontend UI redesign and updated v2 application screenshots (rendering provenance cards, table previews, and filterable claim classifications)
* Optional local dense vector embeddings (e.g., local sentence-transformers) alongside `rank-bm25` and TF-IDF
* Export synthesis reports as PDF or DOCX
* Interactive cross-paper citation graph and metric comparison visualizations
