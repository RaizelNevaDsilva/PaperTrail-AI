"""
Streamlit Frontend Application for PaperTrail AI.

Provides the user interface for uploading PDF files, triggering agentic analysis,
and displaying comparison and synthesis reports.
"""

import os
import traceback
import streamlit as st

# ---------------------------------------------------------------------------
# Session state initialisation — must happen before set_page_config
# ---------------------------------------------------------------------------

if "report" not in st.session_state:
    st.session_state.report = None

if "paper_analyses" not in st.session_state:
    st.session_state.paper_analyses = None

if "query_answer" not in st.session_state:
    st.session_state.query_answer = None

if "query_status" not in st.session_state:
    st.session_state.query_status = None

if "paper_chunks" not in st.session_state:
    st.session_state.paper_chunks = []

if "comparison_result" not in st.session_state:
    st.session_state.comparison_result = None

if "execution_status" not in st.session_state:
    st.session_state.execution_status = None

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PaperTrail AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Inter:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
    }

    .title-text {
        font-size: 3.25rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B 0%, #FF8F8F 50%, #4B8EFF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }

    .subtitle-text {
        font-size: 1.25rem;
        font-weight: 300;
        color: #888888;
        margin-bottom: 2rem;
    }

    .report-container {
        background-color: rgba(255, 255, 255, 0.02);
        border-left: 4px solid #FF4B4B;
        border-radius: 4px;
        padding: 24px;
        margin-top: 15px;
    }

    .query-container {
        background-color: rgba(255, 255, 255, 0.02);
        border-left: 4px solid #4B8EFF;
        border-radius: 4px;
        padding: 24px;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown('<div class="title-text">PaperTrail AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Multi-Agent Research Paper Analysis System</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

col1, col2 = st.columns([1, 2], gap="large")

# ---------------------------------------------------------------------------
# Left column — upload + trigger
# ---------------------------------------------------------------------------

with col1:
    st.subheader("Upload Research Papers")
    st.write("Upload PDF research papers to analyze, compare, and synthesize.")

    uploaded_files = st.file_uploader(
        "Select PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        help="You can upload multiple files to compare methodologies and findings."
    )

    analyze_button = st.button("Analyze Papers", type="primary", use_container_width=True)

    # If new files are uploaded after a previous analysis, offer a reset so the
    # user is not looking at stale results.
    if st.session_state.report is not None and uploaded_files:
        if st.button("Clear Results", use_container_width=True):
            st.session_state.report = None
            st.session_state.paper_analyses = None
            st.session_state.paper_chunks = []
            st.session_state.comparison_result = None
            st.session_state.query_answer = None
            st.session_state.query_status = None
            st.session_state.execution_status = None
            st.rerun()

# ---------------------------------------------------------------------------
# Right column — synthesis report + research query skill
#
# IMPORTANT DESIGN RULE:
#   The `if analyze_button:` block ONLY runs analysis and writes to session_state.
#   The report display and query UI are OUTSIDE that block and render on EVERY
#   rerun, gated solely on whether session_state.report is populated.
#   This prevents the report from disappearing when the user types a question.
# ---------------------------------------------------------------------------

with col2:
    st.subheader("Synthesis Report")

    # ---- Step A: Run analysis when button is pressed -------------------------
    if analyze_button:
        if not uploaded_files:
            st.warning("⚠️ Please upload at least one PDF file to start the analysis.")
        else:
            with st.spinner("Processing documents with AI Agents..."):
                temp_dir = os.path.join(os.getcwd(), "temp_uploads")
                os.makedirs(temp_dir, exist_ok=True)

                pdf_paths = []
                for idx, uploaded_file in enumerate(uploaded_files):
                    safe_name = os.path.basename(uploaded_file.name) or f"upload_{idx}.pdf"
                    temp_path = os.path.join(temp_dir, f"{idx}_{safe_name}")
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    pdf_paths.append(temp_path)

                try:
                    from agents.coordinator import PaperTrailCoordinator
                    coordinator = PaperTrailCoordinator()

                    # Run analysis pipeline
                    report = coordinator.analyze_papers(pdf_paths)

                    # Persist results in session_state so they survive reruns
                    st.session_state.report = report
                    st.session_state.paper_analyses = coordinator.paper_analyses
                    st.session_state.paper_chunks = coordinator.all_chunks
                    st.session_state.comparison_result = coordinator.comparison_result
                    st.session_state.execution_status = coordinator.execution_status
                    # Clear any previous query answer when a new analysis runs
                    st.session_state.query_answer = None
                    st.session_state.query_status = None

                    st.success("✅ Analysis completed successfully!")

                except Exception as e:
                    st.error(f"An error occurred during agent analysis: {e}")
                    st.code(traceback.format_exc())

                finally:
                    for path in pdf_paths:
                        if os.path.exists(path):
                            try:
                                os.remove(path)
                            except Exception:
                                pass

    # ---- Step B: Display report (always, if available) -----------------------
    #
    # This block is intentionally OUTSIDE `if analyze_button:`.
    # It runs on every Streamlit rerun, including reruns triggered by the
    # question input below, so the report is never lost.

    if st.session_state.report is not None:
        exec_status = st.session_state.get("execution_status") or {}
        overall_mode = exec_status.get("overall_mode", "fallback")
        key_source = exec_status.get("key_source")
        reasons = exec_status.get("reasons", [])

        if overall_mode == "gemini":
            st.success(
                f"🤖 **Execution Mode: Gemini AI** "
                f"(API key loaded from `{key_source}`; extraction: `gemini-3.5-flash-lite`, "
                f"comparison & synthesis: `gemini-3.8-flash`)"
            )
        elif overall_mode == "partial":
            detail = " | ".join(reasons[:2]) if reasons else "One or more stages fell back to heuristics."
            st.warning(
                f"⚠️ **Execution Mode: Partial Gemini + Rule-Based Fallback** — {detail}"
            )
        else:
            detail = " | ".join(reasons[:2]) if reasons else "No Gemini API key configured."
            st.warning(
                f"🛠️ **Execution Mode: Rule-Based Fallback** — {detail}"
            )

        st.markdown('<div class="report-container">', unsafe_allow_html=True)
        st.markdown(st.session_state.report)
        st.markdown('</div>', unsafe_allow_html=True)

        # ---- Step C: Research Query Skill ------------------------------------
        #
        # Also unconditional — renders on every rerun as long as report exists.
        # The answer is stored in session_state so it persists across the rerun
        # triggered when the user submits a question.

        st.divider()
        st.subheader("Research Query Skill")
        st.caption("Ask a question about the uploaded papers based on the analysis above.")

        question = st.text_input(
            "Your question",
            placeholder="e.g. What methodology did each paper use?",
            key="research_question"
        )

        ask_button = st.button("Ask", type="secondary")

        if ask_button and question.strip():
            from agents.research_query_skill import ResearchQuerySkill
            skill = ResearchQuerySkill()
            structured_ans = skill.answer_question_structured(
                question,
                st.session_state.paper_analyses or [],
                chunks=st.session_state.get("paper_chunks") or [],
                comparison_result=st.session_state.get("comparison_result"),
            )
            st.session_state.query_answer = skill.format_markdown(question, structured_ans)
            st.session_state.query_status = {
                "mode": getattr(skill, "last_execution_mode", "fallback"),
                "model": getattr(skill, "last_model", None),
                "reason": getattr(skill, "last_fallback_reason", None),
                "abstained": structured_ans.abstained,
            }

        # Display the answer if one exists (persists across reruns)
        if st.session_state.query_answer:
            q_status = st.session_state.get("query_status") or {}
            if q_status.get("mode") == "gemini":
                st.caption("🤖 Q&A Mode: Gemini (`gemini-3.5-flash-lite`) + Local Hybrid Retrieval (BM25 + TF-IDF)")
            else:
                reason = q_status.get("reason") or "Rule-based extractive retrieval"
                st.caption(f"🛠️ Q&A Mode: Local Hybrid Retrieval Fallback — {reason}")
            st.markdown('<div class="query-container">', unsafe_allow_html=True)
            st.markdown(st.session_state.query_answer)
            st.markdown('</div>', unsafe_allow_html=True)

    else:
        # Shown only when no analysis has been run yet
        if not analyze_button:
            st.info("Upload PDF files on the left pane and click 'Analyze Papers' to begin the agentic synthesis.")
