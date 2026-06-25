"""
PDF Agent for PaperTrail AI.

Responsible for analyzing individual PDF documents. Extracts metadata, key sections,
and specific content from a single PDF using parsed text.
"""

import os
import re
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types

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

class GeminiAnalysisSchema(BaseModel):
    title: str
    research_question: str
    abstract: str
    methodology: str
    key_findings: str
    limitations: str
    conclusion: str

class PDFAnalysisAgent(Agent):
    """
    An agent responsible for analyzing extracted PDF text.
    It segments the document into key sections: Title, Abstract, Methodology, 
    Key Findings, and Conclusion using Gemini, with a rule-based keyword extraction fallback.
    """

    def __init__(self, *args, **kwargs):
        """
        Initializes the PDFAnalysisAgent.
        Loads environment variables and initializes the Google GenAI client if an API key exists.
        """
        super().__init__(*args, **kwargs)
        # Load environment variables from .env
        load_dotenv()
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.client = None
        
        # Initialize Google GenAI client if API key is present
        if self.api_key:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"Warning: Failed to initialize Google GenAI Client: {e}")


    def analyze_text(self, text: str) -> dict:
        """
        Analyzes the provided PDF text. Attempts Gemini-powered extraction first,
        and falls back to rule-based keyword heuristics if Gemini fails or is unconfigured.
        
        Args:
            text (str): The raw text extracted from the PDF file.
            
        Returns:
            dict: A dictionary mapping section names to their extracted content,
                  or "Not Found" if a section is absent.
        """
        # If the input text is empty or invalid, return default "Not Found" values
        if not text or not isinstance(text, str):
            return {
                "title": "Not Found",
                "abstract": "Not Found",
                "methodology": "Not Found",
                "key_findings": "Not Found",
                "conclusion": "Not Found"
            }

        # Try Gemini-powered extraction if client is available
        if self.client:
            try:
                prompt = (
                    "Analyze the following research paper text. Extract the details to populate the requested schema. "
                    "Make sure to specifically extract the research question and limitations. If a field cannot be determined "
                    "from the text, output 'Not Found'."
                )
                
                response = self.client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=[prompt, text],
                    config=types.GenerateContentConfig(
                        response_mime_type='application/json',
                        response_schema=GeminiAnalysisSchema,
                    )
                )
                
                parsed = response.parsed
                if parsed:
                    # Construct and format output to match the original structure, integrating the new fields
                    return {
                        "title": parsed.title or "Not Found",
                        "abstract": f"Research Question: {parsed.research_question or 'Not Found'}\n\nAbstract: {parsed.abstract or 'Not Found'}",
                        "methodology": parsed.methodology or "Not Found",
                        "key_findings": f"Key Findings: {parsed.key_findings or 'Not Found'}\n\nLimitations: {parsed.limitations or 'Not Found'}",
                        "conclusion": parsed.conclusion or "Not Found"
                    }
            except Exception as e:
                print(f"Gemini-powered text analysis failed: {e}. Falling back to rule-based keyword extraction.")

        # --- Rule-Based Fallback Implementation ---
        # Split the text into lines for line-by-line scanning
        lines = text.split('\n')

        # Accumulator buckets for each target section
        sections_text = {
            "title":       [],
            "abstract":    [],
            "methodology": [],
            "key_findings":[],
            "conclusion":  [],
            "other":       [],   # truly unrelated content (references, acknowledgements, etc.)
        }

        # ------------------------------------------------------------------
        # PRE-PROCESSING: Author Block Detection & Marking
        #
        # Author information (names, affiliations, emails) typically appears
        # as a consecutive block BEFORE the Abstract heading. This pre-processing
        # pass identifies and marks those lines to be completely skipped during
        # the main line-scanning loop.
        #
        # This is more effective than line-level regex matching because it:
        # 1. Uses context (location before Abstract)
        # 2. Recognizes author BLOCKS (not just individual lines)
        # 3. Catches varied author name formats without keyword lists
        # ------------------------------------------------------------------
        
        skip_line_indices = set()  # Line indices to skip during main loop
        
        # Find the Abstract heading (if it exists)
        abstract_line_idx = None
        for idx, line in enumerate(lines):
            if re.match(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?abstract\b', line, re.IGNORECASE):
                abstract_line_idx = idx
                break
        
        # Determine scan boundary:
        # - If Abstract found: scan from 20 lines before Abstract to Abstract
        # - If Abstract NOT found: scan first 25 lines (fallback for arXiv PDFs)
        if abstract_line_idx is not None:
            scan_end = abstract_line_idx
            scan_start = max(1, abstract_line_idx - 20)
        else:
            # Fallback: Abstract not found - scan first 25 lines instead
            # This catches author blocks in papers without explicit Abstract heading
            scan_end = min(25, len(lines))
            scan_start = max(1, scan_end - 20)
        
        # Scan for author blocks
        for idx in range(scan_start, scan_end):
            line = lines[idx].strip()
            
            # Skip empty lines
            if not line:
                continue
            
            is_author_line = False
            
            # Check 1: Contains email/affiliation markers
            if '@' in line or '{' in line or '}' in line:
                is_author_line = True
            
            # Check 2: Name pattern detection
            # Pattern: 1-4 words, >25% uppercase letters, <40 chars
            words = line.split()
            if 1 <= len(words) <= 4 and len(line) < 40:
                capital_count = sum(1 for c in line if c.isupper())
                if capital_count > len(line) * 0.25:
                    is_author_line = True
            
            # Check 3: Affiliation without research content
            institution_keywords = ['Google', 'Meta', 'OpenAI', 'Microsoft', 'Apple', 
                                   'Facebook', 'University', 'Institute', 'Laboratory',
                                   'Department', 'School']
            research_keywords = ['model', 'method', 'approach', 'algorithm', 'proposed',
                                'results', 'performance', 'training', 'learned']
            
            has_institution = any(inst in line for inst in institution_keywords)
            has_research = any(kw in line.lower() for kw in research_keywords)
            
            if has_institution and not has_research:
                is_author_line = True
            
            if is_author_line:
                skip_line_indices.add(idx)
        # ------------------------------------------------------------------
        # LAYER 1 — Explicit heading-to-bucket mapping
        #
        # Each entry is (compiled_regex, target_bucket).
        # Ordered from most specific to least specific so that e.g.
        # "key findings" matches before the bare "findings" fallback.
        # "discussion" and "analysis" now map to key_findings instead of
        # being discarded as they were in the original implementation.
        # ------------------------------------------------------------------
        HEADING_MAP = [
            # Abstract
            (re.compile(r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?abstract\b', re.IGNORECASE),
             "abstract"),

            # Methodology bucket — explicit heading variants used by ML/NLP papers
            (re.compile(
                r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
                r'(methodology|methods?|approach|framework|'
                r'model\s+architecture|architecture|'
                r'system\s+design|system\s+overview|'
                r'proposed\s+method|proposed\s+approach|proposed\s+model|'
                r'pre.?training\s+procedure|pre.?training\s+details|'
                r'training\s+details|training\s+procedure|training\s+setup|'
                r'fine.?tuning|fine.?tuning\s+details|'
                r'experimental\s+setup|experimental\s+design|'
                r'implementation\s+details|implementation|'
                r'data\s+collection|data\s+preprocessing|'
                r'dataset|datasets|'
                r'model\s+details|model\s+description|'
                r'technical\s+approach|technical\s+details)\b',
                re.IGNORECASE),
             "methodology"),

            # Key findings bucket — results, evaluation, discussion, analysis
            (re.compile(
                r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
                r'(results?|findings?|key\s+findings?|'
                r'experiments?\s+and\s+results?|experimental\s+results?|'
                r'evaluation|evaluations?|'
                r'performance|performance\s+analysis|'
                r'benchmarks?|benchmark\s+results?|'
                r'quantitative\s+results?|qualitative\s+results?|'
                r'ablation\s+stud(?:y|ies)|ablation|'
                r'discussion|analysis|analyses|'
                r'observations?|main\s+results?|'
                r'comparison|comparisons?)\b',
                re.IGNORECASE),
             "key_findings"),

            # Conclusion bucket
            (re.compile(
                r'^\s*(?:[\dIVX]+[\.\d]*\s*\.?\s*)?'
                r'(conclusions?|'
                r'summary|summarization|'
                r'future\s+work|future\s+direction|'
                r'limitations|contribution|contributions|'
                r'impact|implications?|'
                r'lessons|remarks|outlook|takeaway|takeaways)\b',
                re.IGNORECASE),
             "conclusion"),
        ]

        # Heading detector: pattern that matches lines that look like section headings
        # Short, starts with capital, no sentence-ending punctuation mid-line
        _HEADING_DETECTOR = re.compile(
            r'^(?:[\dIVX]+[\.\d]*[\s\.]+)?[A-Z][^.!?]{0,80}$'
        )

        # ------------------------------------------------------------------
        # METADATA FILTERING — Detects and filters metadata patterns
        #
        # This regex identifies lines that are PRIMARILY metadata patterns:
        # author names, email addresses, affiliations, arXiv IDs, copyright notices,
        # page headers/footers, and conference metadata.
        #
        # These lines should be skipped during content accumulation to prevent
        # metadata pollution in extracted sections.
        # ------------------------------------------------------------------
        _METADATA_DETECTOR = re.compile(
            r'^(?:'
            # Pure email addresses (entire line)
            r'\s*[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\s*$|'
            # arXiv IDs
            r'\s*arxiv:\s*\d{4}\.\d{4,5}\s*$|'
            # Lines STARTING with Author/Affiliation/Email indicators
            r'^\s*(?:author|authors|affiliation|affiliations|email|corresponding)s?\s*[:*]|'
            # Institution names (Common patterns in author blocks)
            r'^(?:Department|School|University|Institute|Laboratory|Company|Google|Meta|OpenAI|Microsoft|Apple|Facebook)\b[^.!?]*$|'
            # Copyright/License lines
            r'^[*\s]*(?:©|\(c\)|copyright|all\s+rights|licensed|license)|'
            # Proceedings/Conference/Workshop/Journal metadata
            r'(?:proceedings|conference|workshop|journal)\b|'
            # Pure page numbers or headers with only numbers/dashes
            r'^\s*[\d\s\-\|]+\s*$|'
            # DOI/ISBN/ISSN/URL alone
            r'^\s*(?:doi|isbn|issn|url|https?://)[:\s]'
            r')',
            re.IGNORECASE
        )

        METHODOLOGY_VOCAB = {
            'train', 'training', 'architecture', 'model', 'network', 'layer',
            'encoder', 'decoder', 'transformer', 'attention', 'embedding',
            'optimizer', 'learning', 'rate', 'batch', 'epoch', 'parameter',
            'weight', 'gradient', 'loss', 'function', 'objective', 'pretrain',
            'finetune', 'fine-tune', 'procedure', 'pipeline', 'framework',
            'implementation', 'setup', 'configuration', 'hyperparameter',
            'dataset', 'corpus', 'preprocessing', 'tokenization', 'sampling',
            'baseline', 'approach', 'method', 'technique', 'algorithm',
            'design', 'strategy', 'workflow', 'protocol', 'instrument',
        }

        FINDINGS_VOCAB = {
            'result', 'results', 'performance', 'accuracy', 'score', 'metric',
            'benchmark', 'evaluation', 'evaluate', 'experiment', 'ablation',
            'comparison', 'analysis', 'discussion', 'finding', 'findings',
            'observation', 'effect', 'impact', 'improvement', 'gain',
            'outperform', 'surpass', 'exceed', 'demonstrate', 'show',
            'bleu', 'rouge', 'f1', 'auc', 'rmse', 'precision', 'recall',
        }

        CONCLUSION_VOCAB = {
            'conclusion', 'conclude', 'concludes', 'summary', 'summarize',
            'future', 'limitation', 'limitations', 'implication', 'recommend',
            'contribution', 'contributions', 'takeaway', 'lesson', 'remark',
            'outlook', 'direction', 'open', 'challenge',
        }

        def _classify_heading_semantically(heading_text: str) -> str:
            """
            Returns a bucket name based on vocabulary overlap, or 'other'
            if the heading text doesn't match any vocabulary set.
            """
            words = set(re.findall(r'[a-z]+', heading_text.lower()))
            method_score   = len(words & METHODOLOGY_VOCAB)
            findings_score = len(words & FINDINGS_VOCAB)
            conclusion_score = len(words & CONCLUSION_VOCAB)
            best = max(method_score, findings_score, conclusion_score)
            if best == 0:
                return "other"
            if conclusion_score == best:
                return "conclusion"
            if findings_score >= method_score:
                return "key_findings"
            return "methodology"

        # ------------------------------------------------------------------
        # CONTENT VALIDATION — PERMISSIVE APPROACH
        #
        # This function validates accumulated section content with a PERMISSIVE
        # approach that prioritizes preservation over rejection.
        #
        # Only rejects if:
        # 1. Text is too short (< min_length chars) — likely a header/junk
        # 2. Text is ENTIRELY metadata patterns — safety fallback
        #
        # Does NOT reject based on keyword absence. Different papers use
        # different terminology, so keyword-based filtering would discard
        # valid research content.
        # ------------------------------------------------------------------
        def _is_valid_section_content(text: str, min_length: int = 50) -> bool:
            """
            Validates if accumulated text is actual research content.
            PERMISSIVE approach — prioritizes preserving content over filtering.
            
            The line-level metadata filtering (during accumulation) should have
            already excluded author names, emails, and obvious metadata patterns.
            
            This function only rejects if:
            1. Text is too short (< min_length chars) — likely just a header
            2. Text is ENTIRELY metadata patterns — safety fallback
            
            Otherwise: ACCEPT. Don't reject valid methodology/findings that
            happen to lack specific keywords.
            
            Args:
                text: The accumulated text for the section
                min_length: Minimum character length (default 50)
                
            Returns:
                bool: True if text should be kept, False only if clearly invalid
            """
            if not text:
                return False
            
            stripped = text.strip()
            
            # Reject only if too short (likely a header, not a section)
            if len(stripped) < min_length:
                return False
            
            # Safety fallback: if text is ENTIRELY metadata, reject
            # (shouldn't happen due to line-level filtering, but catches edge cases)
            lines = stripped.split('\n')
            non_metadata_lines = 0
            for line in lines:
                if line.strip() and not _METADATA_DETECTOR.match(line.strip()):
                    non_metadata_lines += 1
            
            # If no non-metadata lines found, entire section is metadata
            if non_metadata_lines == 0:
                return False
            
            # Otherwise: ACCEPT the content
            return True

        # ------------------------------------------------------------------
        # Main line-scanning loop
        # ------------------------------------------------------------------
        current_section = "title"

        for idx, line in enumerate(lines):
            # Skip author block lines identified in pre-processing
            if idx in skip_line_indices:
                continue
            
            stripped = line.strip()
            if not stripped:
                continue

            # Try Layer 1 — explicit heading map
            matched_bucket = None
            for pattern, bucket in HEADING_MAP:
                if pattern.match(stripped):
                    matched_bucket = bucket
                    break

            if matched_bucket is not None:
                current_section = matched_bucket
                # Do not add the heading line itself to the section body
                continue

            # Try Layer 2 — semantic heading classification
            # Only attempt if the line looks like a heading (short, starts with
            # a capital, no sentence-ending punctuation mid-line)
            if _HEADING_DETECTOR.match(stripped) and len(stripped.split()) <= 10:
                semantic_bucket = _classify_heading_semantically(stripped)
                if semantic_bucket != "other":
                    current_section = semantic_bucket
                    continue
                # If semantics say "other" we leave current_section unchanged
                # (we don't want an unrecognised heading to reset useful state)

            # ------------------------------------------------------------------
            # METADATA FILTERING — Skip metadata lines during accumulation
            # ------------------------------------------------------------------
            if _METADATA_DETECTOR.match(stripped):
                continue
            
            # Skip lines that are too short when in title section
            # (likely headers/footers, not the actual title)
            if len(stripped) < 15 and current_section == "title":
                continue

            # Accumulate content into the current active section
            sections_text[current_section].append(line)

        # ------------------------------------------------------------------
        # Assemble result from heading-based accumulation
        # ------------------------------------------------------------------

        # Title: first non-empty, non-metadata line captured before any heading was seen
        title_lines = [ln.strip() for ln in sections_text["title"] 
                      if ln.strip() and not _METADATA_DETECTOR.match(ln.strip())]
        title = title_lines[0] if title_lines else "Not Found"

        # Validate and assemble result using PERMISSIVE validation
        # Only reject if content is clearly invalid (too short or entirely metadata)
        methodology_text = "\n".join(sections_text["methodology"]).strip()
        if methodology_text and not _is_valid_section_content(methodology_text):
            methodology_text = "Not Found"
        
        key_findings_text = "\n".join(sections_text["key_findings"]).strip()
        if key_findings_text and not _is_valid_section_content(key_findings_text):
            key_findings_text = "Not Found"
        
        conclusion_text = "\n".join(sections_text["conclusion"]).strip()
        if conclusion_text and not _is_valid_section_content(conclusion_text):
            conclusion_text = "Not Found"

        result = {
            "title": title,
            "abstract":     "\n".join(sections_text["abstract"]).strip()     or "Not Found",
            "methodology":  methodology_text or "Not Found",
            "key_findings": key_findings_text or "Not Found",
            "conclusion":   conclusion_text or "Not Found",
        }

        # ------------------------------------------------------------------
        # LAYER 3 — Content-signal sentence harvesting
        #
        # For any field still "Not Found" after the heading scan, do a second
        # pass over the full text and harvest sentences that contain strong
        # domain signals for that field.  This recovers content from papers
        # with no standard headings (e.g. arXiv preprints with continuous prose,
        # or PDFs where heading lines were lost during extraction).
        # ------------------------------------------------------------------

        # Sentence splitter: split on period/question/exclamation followed by
        # whitespace and an uppercase letter (avoids splitting on abbreviations).
        all_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

        METHOD_SIGNALS = re.compile(
            r'\b(we\s+(use[sd]?|train(?:ed)?|implement(?:ed)?|adopt(?:ed)?|'
            r'propose[sd]?|develop(?:ed)?|build|built|design(?:ed)?|employ(?:ed)?|'
            r'introduce[sd]?|extend(?:ed)?|apply|applied|finetune[sd]?|'
            r'pre.?train(?:ed)?)|'
            r'our\s+(model|approach|method|framework|system|architecture|pipeline)|'
            r'the\s+(model|network|architecture|system|framework|pipeline)\s+(is|was|consists|uses)|'
            r'trained\s+on|fine.?tuned\s+on|'
            r'hyper.?param|learning\s+rate|batch\s+size|'
            r'layer[s]?\s+of|attention\s+head|'
            r'implemented\s+(in|using|with))\b',
            re.IGNORECASE,
        )

        FINDINGS_SIGNALS = re.compile(
            r'\b(we\s+(show|find|found|observe[sd]?|report(?:ed)?|demonstrate[sd]?|'
            r'achiev(?:ed|e[sd]?)|obtain(?:ed)?|measure[sd]?|evaluat(?:ed|e[sd]?))|'
            r'our\s+(result|results|model|approach|method)\s+(show|achieve|outperform|'
            r'demonstrate|obtain|yield|perform)|'
            r'outperform(?:s|ed)?|surpass(?:es|ed)?|'
            r'accuracy\s+of|f1\s+score|bleu\s+score|'
            r'state.of.the.art|sota|'
            r'significant(?:ly)?\s+(better|improve|outperform|higher|lower)|'
            r'result(?:s)?\s+(show|indicate|suggest|demonstrate))\b',
            re.IGNORECASE,
        )

        CONCLUSION_SIGNALS = re.compile(
            r'\b(we\s+(conclude|summarize|present|propose\s+future)|'
            r'in\s+(conclusion|summary)|'
            r'this\s+(paper|work|study)\s+(present|show|demonstrate|propose|introduce|contribute)|'
            r'future\s+(work|research|direction)|'
            r'limitation[s]?\s+(of|include|are)\b|'
            r'one\s+limitation|'
            r'in\s+this\s+(paper|work|study)\s+we)\b',
            re.IGNORECASE,
        )

        SIGNAL_MAP = [
            ("methodology",  METHOD_SIGNALS),
            ("key_findings", FINDINGS_SIGNALS),
            ("conclusion",   CONCLUSION_SIGNALS),
        ]

        for field, signal_re in SIGNAL_MAP:
            if result[field] == "Not Found":
                harvested = [
                    s.strip()
                    for s in all_sentences
                    if signal_re.search(s) and len(s.strip()) > 40
                ]
                if harvested:
                    # Cap at 15 sentences to avoid bloating the field with
                    # every sentence in the paper
                    result[field] = "\n".join(harvested[:15])

        # Standardise any remaining empty strings
        for key in result:
            if not result[key]:
                result[key] = "Not Found"

        return result

