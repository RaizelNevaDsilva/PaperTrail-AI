# PaperTrail AI

## Multi-Agent Research Paper Analysis System

PaperTrail AI is a multi-agent research paper analysis system that helps researchers, students, and professionals analyze, compare, and synthesize information from multiple research papers.

The application extracts methodologies, key findings, conclusions, and contributions from uploaded PDF documents, compares multiple papers to identify similarities, differences, and contradictions, generates synthesis reports, and enables users to ask research-related questions through an AI-powered interface.

---

# Problem Statement

Researchers often need to study multiple research papers before understanding a topic or performing a literature review. This process is time-consuming because users must:

* Read lengthy research papers
* Extract methodologies and key findings
* Compare multiple papers manually
* Identify similarities and differences
* Detect conflicting conclusions
* Prepare consolidated summaries

PaperTrail AI automates this workflow using a multi-agent architecture that performs document analysis, comparison, synthesis, and question answering.

---

# Solution

PaperTrail AI provides an intelligent workflow for research paper analysis.

The system allows users to:

1. Upload two or more research papers in PDF format.
2. Analyze each paper individually.
3. Extract methodologies, key findings, conclusions, and contributions.
4. Compare multiple papers to identify common topics, similarities, and differences.
5. Detect contradictions across research findings.
6. Generate a consolidated synthesis report.
7. Ask questions about the uploaded papers using AI-powered analysis.

To improve reliability, the application includes a rule-based fallback mechanism that performs basic document analysis whenever AI-powered services are temporarily unavailable.

---

# Key Features

* Upload and analyze multiple research papers in PDF format
* Automated methodology extraction
* Key findings extraction
* Conclusions and contributions summarization
* Cross-paper comparison
* Similarity and difference detection
* Contradiction detection
* AI-generated synthesis reports
* Research question answering
* Rule-based fallback mechanism for improved reliability

---

# Technology Stack

| Component            | Technology                                              |
| -------------------- | ------------------------------------------------------- |
| Programming Language | Python 3.11                                             |
| Frontend             | Streamlit                                               |
| AI Service           | Google Gemini API                                       |
| Development Tool     | Google Antigravity(used during project development)     |
| PDF Processing       | pypdf                                                   |
| State Management     | Streamlit Session State                                 |

---

# System Architecture

The application follows a multi-agent architecture where specialized agents perform different stages of the research paper analysis workflow.

## Architecture Diagram

The following diagram illustrates the overall architecture of PaperTrail AI, showing the interaction between the Streamlit interface, coordinator, specialized agents, Gemini API, and supporting components.

![Architecture](images/architecture.png)

---

## Architecture Components

### 1. Streamlit User Interface

Provides an interactive interface that allows users to:

* Upload research papers
* View extracted information
* Compare multiple papers
* Generate synthesis reports
* Ask research-related questions

---

### 2. Coordinator

The coordinator manages the complete workflow by:

* Receiving user requests
* Managing uploaded documents
* Routing tasks to specialized agents
* Coordinating responses between different modules

---

### 3. PDF Analysis Agent

Responsible for analyzing individual research papers.

**Functions**

* Methodology extraction
* Key findings extraction
* Conclusions extraction
* Contributions extraction

---

### 4. Comparison Agent

Responsible for cross-document analysis.

**Functions**

* Identify common topics
* Detect similarities
* Highlight differences
* Detect contradictions

---

### 5. Synthesis Agent

Responsible for generating comprehensive synthesis reports.

**Functions**

* Executive summaries
* Common themes
* Cross-paper insights
* Overall conclusions

---

### 6. Research Query Skill

Responsible for answering user questions based on the uploaded research papers.

**Functions**

* Context-aware question answering
* Cross-document reasoning
* AI-powered responses

---

### 7. Google Gemini API

The Gemini API powers the AI capabilities of the application, including:

* Research paper analysis
* Information extraction
* Cross-paper comparison
* Synthesis generation
* Research question answering

---

### 8. Rule-Based Fallback

Whenever Gemini API requests cannot be processed, the application automatically falls back to a rule-based extraction mechanism that uses heading detection, keyword heuristics, and pattern matching to extract meaningful information from research papers.

---

### 9. Supporting Components

#### PDF Parser

* Extracts text from uploaded PDF documents

#### Document Processor

* Cleans and prepares extracted text for analysis

#### Session State Management

* Stores uploaded papers
* Maintains analysis results
* Preserves synthesis reports throughout the session

#### Error Handling

* Handles runtime exceptions gracefully
* Displays informative messages to the user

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
├── utils/
│   └── pdf_parser.py
│
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

---

# Installation & Setup

## Prerequisites

* Python **3.11+** (Tested with Python 3.11.1)
* Google Gemini API Key

---

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 2. Configure Environment Variables

Create a `.env` file in the project root directory.

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Replace `your_gemini_api_key` with your own Google Gemini API key.

---

### 3. Run the Application

```bash
streamlit run app.py
```

The application will automatically open in your default web browser.

---

# Usage

1. Launch the application.
2. Upload two or more research papers in PDF format.
3. Click **Analyze Papers** to process the uploaded documents.
4. Review the extracted methodologies, key findings, conclusions, and contributions.
5. Compare multiple papers to identify common topics, similarities, differences, and contradictions.
6. Generate a synthesis report summarizing insights across all uploaded papers.
7. Use the **Research Query Skill** to ask questions about the analyzed research papers.

---

# Application Screenshots

## Home Screen

The landing page allows users to upload two or more research papers in PDF format and initiate the multi-agent analysis workflow.

![Home Screen](images/home_screen.png)

---

## Executive Summary

After processing the uploaded documents, the Synthesis Agent generates an executive summary that provides a high-level overview of the analyzed papers and their key insights.

![Executive Summary](images/executive_summary.png)

---

## Common Topics & Similarities

The Comparison Agent identifies common research themes, shared methodologies, and overlapping concepts across the uploaded papers.

![Common Topics & Similarities](images/common_topics.png)

---

## Key Differences & Contradictions

The system highlights significant differences between the research papers and detects potential contradictions in their methodologies, findings, or conclusions.

![Key Differences & Contradictions](images/key_differences_contradictions.png)

---

## Research Query Skill

Users can ask natural language questions about the uploaded research papers. Based on the analyzed content, the system generates context-aware responses that include relevant methodologies, key findings, conclusions, and contributions.

The screenshot below shows the conclusion of the synthesis report together with the Research Query interface, where users can submit questions about the analyzed papers.

![Research Query Skill](images/conclusion_query_skill.png)

---

### Methodology & Key Findings (Research Query Response)

As part of the generated response, the system summarizes the methodologies and key findings from the uploaded papers that are relevant to the user's question.

![Methodology & Key Findings](images/methodology_key_findings.png)

---

### Conclusions & Contributions (Research Query Response)

The response also presents the conclusions and major contributions from each paper, enabling users to quickly understand their significance and compare the research outcomes.

![Conclusions & Contributions](images/contributions_analysis.png)


---

# Future Enhancements

* Support for larger collections of research papers
* Semantic search across uploaded documents
* Citation and reference extraction
* Export reports as PDF or DOCX
* Interactive analytics and visualizations
* Support for additional large language models

