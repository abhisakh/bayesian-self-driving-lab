"""
Know WHY an LLM call failed before deciding whether to retry.

Every failure is classified into one category with a fixed policy:

  category          retry?  meaning / what the user should do
  rate_limit        once    too many requests per minute: wait, then retry
  quota_exhausted   no      daily free-tier quota used up: resets at midnight Pacific time
  auth              no      API key missing/invalid or no permission: fix GOOGLE_API_KEY
  bad_request       no      wrong model name or invalid request: fix GEMINI_MODEL / prompt
  network           once    no connection / DNS / proxy problem: check internet
  timeout           once    the request took too long
  server            once    provider-side error (500/503): try again later
  blocked           no      the provider's safety filter blocked the answer
  unknown           no      anything else: full message is shown

Classification does not depend on one provider's exception classes. It looks
at HTTP status codes and status names (attributes of the error and of the
errors it wraps), the exception type, and the message text.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass

RETRYABLE = {"rate_limit", "network", "timeout", "server"}
DEFAULT_WAIT = {"rate_limit": 20.0, "network": 3.0, "timeout": 2.0, "server": 5.0}
MAX_WAIT_S = 60.0

ADVICE = {
    "rate_limit": "Too many requests per minute; waited and retried once.",
    "quota_exhausted": "Daily quota used up (free tier resets at midnight Pacific time). Not retried.",
    "auth": "API key missing, invalid or without permission: check GOOGLE_API_KEY in .env. Not retried.",
    "bad_request": "Request rejected, often a wrong model name: check GEMINI_MODEL. Not retried.",
    "network": "No connection to the provider: check your internet connection or proxy.",
    "timeout": "The request timed out.",
    "server": "The provider had an internal error; try again later.",
    "blocked": "The provider's safety filter blocked the answer. Not retried.",
    "unknown": "Unrecognised error; see the message. Not retried.",
}


@dataclass(frozen=True)
class LLMError:
    kind: str
    retry: bool
    wait_s: float | None
    advice: str
    detail: str


def _chain(err: BaseException):
    """The error and every error it wraps (__cause__ / __context__)."""
    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        yield err
        err = err.__cause__ or err.__context__


def _status_code(err: BaseException) -> int | None:
    for e in _chain(err):
        for attr in ("code", "status_code", "http_status"):
            v = getattr(e, attr, None)
            if isinstance(v, int) and 100 <= v < 600:
                return v
        resp = getattr(e, "response", None)
        v = getattr(resp, "status_code", None)
        if isinstance(v, int):
            return v
    return None


def _suggested_wait(text: str) -> float | None:
    """Parse a server-suggested delay like 'retry in 12.5s' or "retryDelay': '12s'"."""
    for pat in (r"retry in\s*([\d.]+)\s*s", r"retry[_ ]?delay\W+([\d.]+)\s*s", r"retry-after\W+([\d.]+)"):
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def classify_llm_error(err: BaseException) -> LLMError:
    text = " | ".join(f"{type(e).__name__}: {e}" for e in _chain(err))
    low = text.lower()
    code = _status_code(err)
    names = " ".join(type(e).__name__.lower() for e in _chain(err))

    if code == 429 or "resource_exhausted" in low or "rate limit" in low or "too many requests" in low:
        daily = any(s in low for s in ("perday", "per day", "per_day", "daily", "requests per day"))
        kind = "quota_exhausted" if daily else "rate_limit"
    elif code in (401, 403) or any(s in low for s in ("api key not valid", "api_key_invalid",
                                                       "permission_denied", "unauthenticated",
                                                       "invalid api key")):
        kind = "auth"
    elif "timeout" in names or "timed out" in low or "deadline_exceeded" in low or code == 504:
        kind = "timeout"
    elif code in (400, 404) or any(s in low for s in ("invalid_argument", "not_found", "is not found",
                                                       "not supported for generatecontent")):
        kind = "bad_request"
    elif code in (500, 502, 503) or "unavailable" in low or "internal error" in low:
        kind = "server"
    elif any(s in low for s in ("safety", "blocked", "prohibited_content")):
        kind = "blocked"
    elif any(s in names for s in ("connect", "network", "socket", "gaierror", "proxy")) or any(
        s in low for s in ("connection refused", "connection reset", "name or service not known",
                           "nodename nor servname", "temporary failure in name resolution",
                           "network is unreachable", "failed to establish")
    ):
        kind = "network"
    else:
        kind = "unknown"

    retry = kind in RETRYABLE
    wait = None
    if retry:
        wait = min(_suggested_wait(text) or DEFAULT_WAIT[kind], MAX_WAIT_S)
    return LLMError(kind, retry, wait, ADVICE[kind], text[:300])


def invoke_with_policy(
    llm,
    messages,
    max_retries: int = 1,
    sleep: Callable[[float], None] = time.sleep,
):
    """
    Call llm.invoke(messages). On failure, classify the error; retry only if
    the category is retryable, at most `max_retries` times, after the suggested
    wait. Returns (reply, errors): reply is None if every attempt failed;
    errors lists the classified failures in order.
    """
    errors: list[LLMError] = []
    for attempt in range(max_retries + 1):
        try:
            return llm.invoke(messages), errors
        except Exception as err:  # noqa: BLE001 - classified below
            info = classify_llm_error(err)
            errors.append(info)
            if not info.retry or attempt == max_retries:
                return None, errors
            sleep(info.wait_s or 0.0)
    return None, errors
