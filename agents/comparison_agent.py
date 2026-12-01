"""
Comparison Agent for PaperTrail AI.

Compares multiple PaperProfile objects using gemini-3.8-flash structured outputs
(with exponential backoff on 429) and a claim-aligned deterministic fallback.
Classifies cross-paper findings into Consensus, Conditional Divergence, and
Direct Contradiction with exact (section, page_number) citations.
"""

import re
from typing import Dict, List, Set, Tuple, Union

from google.genai import types

from utils.llm_client import (
    BaseAgent,
    MODEL_SYNTHESIS,
    create_genai_client,
    generate_with_backoff,
)
from utils.schemas import (
    CitationRef,
    ClaimItem,
    ComparativeFinding,
    CrossPaperComparison,
    PaperProfile,
)


class ComparisonAgent(BaseAgent):
    """
    Compares multiple analyzed PaperProfiles to produce a CrossPaperComparison.
    """

    _STOP_WORDS = {
        "the", "and", "to", "of", "in", "a", "is", "that", "for", "on", "with",
        "as", "at", "by", "an", "be", "this", "are", "from", "it", "was", "were",
        "or", "but", "not", "we", "they", "our", "these", "those", "their", "have",
        "has", "had", "been", "which", "who", "how", "why", "what", "also", "such",
        "more", "very", "can", "used", "using", "use", "based", "paper", "study",
        "research", "proposed", "approach", "method", "result", "results", "show",
        "shows", "data", "one", "two", "three", "each", "across", "other", "than",
        "into", "its", "both", "found", "work", "here", "however", "thus", "while",
        "between", "within", "among", "model", "models", "method", "methods",
    }

    _METHOD_CATEGORIES = [
        ("quantitative analysis", ["quantitative", "regression", "correlation", "hypothesis test", "anova", "t-test", "p-value", "confidence interval"]),
        ("qualitative analysis", ["qualitative", "thematic analysis", "grounded theory", "ethnograph", "interview", "focus group", "case study"]),
        ("machine learning / deep learning", ["machine learning", "deep learning", "neural network", "transformer", "bert", "gpt", "llm", "cnn", "rnn", "lstm", "xgboost", "reinforcement learning", "fine-tun", "pre-train"]),
        ("controlled experiment", ["randomized", "controlled trial", "rct", "clinical trial", "treatment group", "control group", "placebo", "ablation"]),
        ("survey / questionnaire", ["survey", "questionnaire", "likert", "self-report", "respondent"]),
        ("systematic review / meta-analysis", ["systematic review", "meta-analysis", "literature review", "prisma"]),
        ("simulation / numerical modeling", ["simulation", "agent-based", "monte carlo", "finite element", "computational model"]),
        ("benchmark / dataset evaluation", ["benchmark", "test set", "evaluation set", "ground truth", "longbench", "mmlu", "glue", "imagenet"]),
    ]

    _POLARITY_STEMS = [
        (r'\bimprov(?:e|es|ed|ing|ement)\b', r'\bworsen(?:s|ed|ing)?\b'),
        (r'\bimprov(?:e|es|ed|ing|ement)\b', r'\bdegrad(?:e|es|ed|ing|ation)\b'),
        (r'\bincreas(?:e|es|ed|ing)\b', r'\bdecreas(?:e|es|ed|ing)\b'),
        (r'\bincreas(?:e|es|ed|ing)\b', r'\bdeclin(?:e|es|ed|ing)\b'),
        (r'\beffective\b', r'\b(?:ineffective|not\s+effective)\b'),
        (r'\bsignificant(?:ly)?\b', r'\b(?:insignificant|not\s+significant)\b'),
        (r'\boutperform(?:s|ed|ing)?\b', r'\bunderperform(?:s|ed|ing)?\b'),
        (r'\bsuperior\b', r'\binferior\b'),
        (r'\bbetter\b', r'\bworse\b'),
        (r'\bhigher\b', r'\blower\b'),
        (r'\bsupports?\b', r'\brefutes?\b'),
        (r'\bconfirms?\b', r'\bcontradicts?\b'),
        (r'\bpositive\b', r'\bnegative\b'),
        (r'\brobust\b', r'\bunreliable\b'),
        (r'\bgeneraliz(?:e|es|ed|ing)\b', r'\boverfit(?:s|ted|ting)?\b'),
    ]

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

    def compare_papers(
        self, paper_profiles: List[Union[PaperProfile, dict]]
    ) -> CrossPaperComparison:
        """
        Compares two or more PaperProfiles using gemini-3.8-flash structured output,
        falling back to claim-aligned deterministic heuristics when unavailable.
        """
        profiles = [
            p if isinstance(p, PaperProfile) else PaperProfile(**p)
            for p in (paper_profiles or [])
        ]

        if len(profiles) < 2:
            self.last_execution_mode = "skipped"
            self.last_fallback_reason = "Fewer than 2 papers provided."
            return CrossPaperComparison(
                overall_summary="At least two papers are required for cross-paper comparison.",
            )

        self.last_execution_mode = "fallback"
        self.last_fallback_reason = self.client_error or "Gemini client unavailable"
        self.last_model = MODEL_SYNTHESIS

        if self.client:
            try:
                papers_context = self._serialize_profiles(profiles)
                prompt = (
                    "Compare the following research paper profiles and their provenance-tagged claims. "
                    "Classify every notable cross-paper finding into exactly one of:\n"
                    "1. 'Consensus': papers align on a finding, mechanism, or conclusion.\n"
                    "2. 'Conditional Divergence': papers report differing results explained by dataset, scale, experimental setup, or scope conditions.\n"
                    "3. 'Direct Contradiction': papers make directly incompatible or opposing claims under comparable conditions.\n\n"
                    "For EVERY finding in `findings`, populate `evidence` with exact CitationRef objects "
                    "(`paper_title`, `section`, `page_number`) grounded in the provided profiles/claims. "
                    "Also list concrete `methodology_differences` and write `overall_summary`."
                )

                response = generate_with_backoff(
                    self.client,
                    model=MODEL_SYNTHESIS,
                    contents=[prompt, papers_context],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=CrossPaperComparison,
                        temperature=0.1,
                    ),
                )
                parsed = response.parsed
                if parsed:
                    self.last_execution_mode = "gemini"
                    self.last_fallback_reason = None
                    return parsed
                self.last_fallback_reason = "Gemini returned an empty CrossPaperComparison payload."
            except Exception as exc:
                self.last_fallback_reason = str(exc)
                print(f"Gemini-powered comparison failed: {exc}. Falling back to claim-aligned heuristic comparison.")

        return self._heuristic_compare(profiles)

    # ------------------------------------------------------------------
    # Serialization helper
    # ------------------------------------------------------------------

    def _serialize_profiles(self, profiles: List[PaperProfile]) -> str:
        blocks = []
        for idx, p in enumerate(profiles, start=1):
            claims_str = "\n".join(
                f"  - [{c.section}, p.{c.page_number}] ({c.polarity}) "
                f"topic={c.topic_or_task or 'general'} | metric={c.metric_or_outcome or 'n/a'} | "
                f"condition={c.dataset_or_condition or 'n/a'} :: {c.claim_text}"
                for c in p.claims
            ) or "  - No granular claims extracted."

            blocks.append(
                f"=== Paper {idx}: {p.title} ===\n"
                f"Research Question: {p.research_question}\n"
                f"Abstract: {p.abstract}\n"
                f"Methodology: {p.methodology}\n"
                f"Key Findings: {p.key_findings}\n"
                f"Limitations: {p.limitations}\n"
                f"Conclusion: {p.conclusion}\n"
                f"Provenance Claims:\n{claims_str}\n"
            )
        return "\n".join(blocks)

    # ------------------------------------------------------------------
    # Deterministic claim-aligned fallback
    # ------------------------------------------------------------------

    def _tokenize_topic(self, text: str) -> Set[str]:
        clean = re.sub(r'[^a-z0-9\s]', ' ', (text or "").lower())
        return {
            t for t in clean.split()
            if len(t) >= 3 and not t.isdigit() and t not in self._STOP_WORDS
        }

    def _classify_methodology(self, methodology_text: str) -> Set[str]:
        if not methodology_text or methodology_text == "Not Found":
            return set()
        lower = methodology_text.lower()
        return {
            label
            for label, phrases in self._METHOD_CATEGORIES
            if any(re.search(r'\b' + re.escape(p), lower) for p in phrases)
        }

    def _claims_contradict(self, claim_a: ClaimItem, claim_b: ClaimItem) -> bool:
        """
        Checks whether two topic-aligned claims express opposing polarity or
        incompatible polarity stems without whole-paper cancellation.
        """
        if (claim_a.polarity == "positive" and claim_b.polarity == "negative") or (
            claim_a.polarity == "negative" and claim_b.polarity == "positive"
        ):
            return True

        txt_a = claim_a.claim_text.lower()
        txt_b = claim_b.claim_text.lower()
        for pos_re, neg_re in self._POLARITY_STEMS:
            a_pos = bool(re.search(pos_re, txt_a))
            a_neg = bool(re.search(neg_re, txt_a))
            b_pos = bool(re.search(pos_re, txt_b))
            b_neg = bool(re.search(neg_re, txt_b))
            if (a_pos and not a_neg and b_neg and not b_pos) or (b_pos and not b_neg and a_neg and not a_pos):
                return True

        # Detect large divergence in reported percentages for aligned topic/metric claims
        pct_a = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*%', txt_a)]
        pct_b = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*%', txt_b)]
        if pct_a and pct_b and abs(pct_a[0] - pct_b[0]) >= 15.0:
            return True
        return False

    def _heuristic_compare(self, profiles: List[PaperProfile]) -> CrossPaperComparison:
        findings: List[ComparativeFinding] = []
        methodology_differences: List[str] = []

        method_sets = [self._classify_methodology(p.methodology) for p in profiles]
        domain_sets = [
            self._tokenize_topic(f"{p.abstract} {p.key_findings}")
            for p in profiles
        ]

        for i in range(len(profiles)):
            for j in range(i + 1, len(profiles)):
                pa, pb = profiles[i], profiles[j]
                shared_methods = method_sets[i].intersection(method_sets[j])
                only_a = method_sets[i] - method_sets[j]
                only_b = method_sets[j] - method_sets[i]

                if shared_methods:
                    findings.append(
                        ComparativeFinding(
                            classification="Consensus",
                            topic="Shared Methodology",
                            summary=(
                                f"Both '{pa.title}' and '{pb.title}' employ "
                                f"{', '.join(sorted(shared_methods))}."
                            ),
                            evidence=[
                                CitationRef(paper_title=pa.title, section="Methodology", page_number=1),
                                CitationRef(paper_title=pb.title, section="Methodology", page_number=1),
                            ],
                        )
                    )

                if only_a or only_b:
                    methodology_differences.append(
                        f"'{pa.title}' uses {', '.join(sorted(only_a)) or 'unspecified methods'}, "
                        f"whereas '{pb.title}' uses {', '.join(sorted(only_b)) or 'unspecified methods'}."
                    )

                # Shared domain theme fallback if granular claims are sparse
                shared_terms = sorted(domain_sets[i].intersection(domain_sets[j]))
                if shared_terms and not (pa.claims and pb.claims):
                    sample = ", ".join(shared_terms[:6])
                    findings.append(
                        ComparativeFinding(
                            classification="Consensus",
                            topic="Shared Research Themes",
                            summary=f"'{pa.title}' and '{pb.title}' share core domain concepts: {sample}.",
                            evidence=[
                                CitationRef(paper_title=pa.title, section="Abstract", page_number=1),
                                CitationRef(paper_title=pb.title, section="Abstract", page_number=1),
                            ],
                        )
                    )

                # Claim-level topic-aligned comparison
                aligned_pairs: List[Tuple[int, ClaimItem, ClaimItem, Set[str]]] = []
                for ca in pa.claims:
                    toks_a = self._tokenize_topic(f"{ca.topic_or_task} {ca.metric_or_outcome} {ca.claim_text}")
                    for cb in pb.claims:
                        toks_b = self._tokenize_topic(f"{cb.topic_or_task} {cb.metric_or_outcome} {cb.claim_text}")
                        overlap = toks_a.intersection(toks_b)
                        if len(overlap) >= 2:
                            aligned_pairs.append((len(overlap), ca, cb, overlap))

                aligned_pairs.sort(key=lambda item: -item[0])
                seen_pair_keys = set()

                for _, ca, cb, overlap in aligned_pairs[:8]:
                    key = (ca.claim_text[:60], cb.claim_text[:60])
                    if key in seen_pair_keys:
                        continue
                    seen_pair_keys.add(key)

                    topic_label = ", ".join(sorted(overlap)[:4])
                    evidence = [
                        CitationRef(paper_title=pa.title, section=ca.section, page_number=ca.page_number),
                        CitationRef(paper_title=pb.title, section=cb.section, page_number=cb.page_number),
                    ]

                    if self._claims_contradict(ca, cb):
                        cond_diff = (
                            ca.dataset_or_condition != cb.dataset_or_condition
                            and bool(ca.dataset_or_condition or cb.dataset_or_condition)
                        )
                        if cond_diff or (only_a and only_b):
                            findings.append(
                                ComparativeFinding(
                                    classification="Conditional Divergence",
                                    topic=topic_label,
                                    summary=(
                                        f"'{pa.title}' ({ca.polarity}) vs. '{pb.title}' ({cb.polarity}) "
                                        f"diverge on {topic_label}: {ca.claim_text[:140]} | {cb.claim_text[:140]}"
                                    ),
                                    condition_or_explanation="Papers differ in experimental setup, dataset, or methodology scope.",
                                    evidence=evidence,
                                )
                            )
                        else:
                            findings.append(
                                ComparativeFinding(
                                    classification="Direct Contradiction",
                                    topic=topic_label,
                                    summary=(
                                        f"'{pa.title}' reports: \"{ca.claim_text[:150]}\", whereas "
                                        f"'{pb.title}' reports: \"{cb.claim_text[:150]}\"."
                                    ),
                                    condition_or_explanation="Opposing polarity on overlapping subject/metric terms.",
                                    evidence=evidence,
                                )
                            )
                    elif ca.polarity == cb.polarity and ca.polarity in ("positive", "negative"):
                        findings.append(
                            ComparativeFinding(
                                classification="Consensus",
                                topic=topic_label,
                                summary=(
                                    f"Both papers align ({ca.polarity}) on {topic_label}: "
                                    f"'{pa.title}' ({ca.claim_text[:110]}) and '{pb.title}' ({cb.claim_text[:110]})."
                                ),
                                evidence=evidence,
                            )
                        )
                    else:
                        findings.append(
                            ComparativeFinding(
                                classification="Conditional Divergence",
                                topic=topic_label,
                                summary=(
                                    f"Papers examine {topic_label} from complementary angles: "
                                    f"'{pa.title}' notes \"{ca.claim_text[:110]}\" vs. "
                                    f"'{pb.title}' notes \"{cb.claim_text[:110]}\"."
                                ),
                                condition_or_explanation="Distinct outcome emphasis or conditions.",
                                evidence=evidence,
                            )
                        )

        consensus_n = sum(1 for f in findings if f.classification == "Consensus")
        div_n = sum(1 for f in findings if f.classification == "Conditional Divergence")
        contra_n = sum(1 for f in findings if f.classification == "Direct Contradiction")

        overall_summary = (
            f"Heuristic claim-aligned comparison across {len(profiles)} papers identified "
            f"{consensus_n} consensus point(s), {div_n} conditional divergence(s), and "
            f"{contra_n} direct contradiction(s)."
        )

        return CrossPaperComparison(
            overall_summary=overall_summary,
            methodology_differences=methodology_differences,
            findings=findings,
        )
