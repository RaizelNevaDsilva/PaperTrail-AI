"""
Shared Gemini configuration, client initialization, and rate-limit backoff utilities.

Supports both GEMINI_API_KEY and GOOGLE_API_KEY for Google AI Studio free-tier
compatibility, and enforces exponential backoff on HTTP 429 rate-limit responses
before callers fall back to deterministic heuristics.
"""

import os
import random
import time
from typing import Any, Callable, Optional, Tuple

from dotenv import load_dotenv
from google import genai

try:
    from google.antigravity import Agent as _AntigravityAgent
    HAS_ANTIGRAVITY = True
except ImportError:
    class _AntigravityAgent:
        def __init__(self, *args, **kwargs):
            pass
    HAS_ANTIGRAVITY = False


class BaseAgent(_AntigravityAgent):
    """
    Compatibility base class for PaperTrail agents.

    Forwards `config` to `google.antigravity.Agent` when supplied, and allows
    zero-argument standalone instantiation when running without an Antigravity
    AgentConfig runtime.
    """

    def __init__(self, *args, **kwargs):
        if not HAS_ANTIGRAVITY or args or "config" in kwargs:
            super().__init__(*args, **kwargs)

# Strict free-tier model assignments
MODEL_EXTRACTION = "gemini-3.5-flash-lite"
MODEL_QA = "gemini-3.5-flash-lite"
MODEL_SYNTHESIS = "gemini-3.8-flash"


def get_gemini_api_key() -> Tuple[Optional[str], Optional[str]]:
    """
    Loads environment variables from .env and resolves the API key.

    Checks GEMINI_API_KEY first, then falls back to GOOGLE_API_KEY.

    Returns:
        Tuple of (api_key, env_var_name) or (None, None) if neither is set.
    """
    load_dotenv()
    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var_name)
        if val and val.strip():
            return val.strip(), var_name
    return None, None


def create_genai_client() -> Tuple[Optional[genai.Client], Optional[str], Optional[str]]:
    """
    Initializes a Google GenAI client using GEMINI_API_KEY or GOOGLE_API_KEY.

    Returns:
        Tuple of (client, key_source, error_message).
    """
    api_key, key_source = get_gemini_api_key()
    if not api_key:
        return None, None, "Neither GEMINI_API_KEY nor GOOGLE_API_KEY is configured."

    try:
        client = genai.Client(api_key=api_key)
        return client, key_source, None
    except Exception as exc:
        return None, key_source, f"Failed to initialize Google GenAI Client: {exc}"


def is_rate_limit_error(exc: Exception) -> bool:
    """
    Returns True if an exception represents an HTTP 429 / quota rate-limit error.
    """
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if val == 429 or str(val) == "429":
            return True

    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "rate limit" in msg
        or "too many requests" in msg
    )


def generate_with_backoff(
    client: genai.Client,
    *,
    model: str,
    contents: Any,
    config: Any = None,
    max_retries: int = 4,
    base_delay: float = 1.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """
    Calls `client.models.generate_content` with exponential backoff on HTTP 429 errors.

    Non-rate-limit errors are raised immediately so callers can trigger their
    deterministic fallback without unnecessary delay.
    """
    last_exc: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            kwargs = {"model": model, "contents": contents}
            if config is not None:
                kwargs["config"] = config
            return client.models.generate_content(**kwargs)
        except Exception as exc:
            last_exc = exc
            if not is_rate_limit_error(exc) or attempt >= max_retries:
                raise
            delay = base_delay * (2 ** attempt) * (1.0 + random.uniform(0.0, 0.25))
            sleep_fn(delay)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("generate_with_backoff exited unexpectedly")
