"""The agent must know WHY an LLM call failed, and retry only when it makes sense."""

import pytest

from bsdl.agent.llm_errors import classify_llm_error, invoke_with_policy


class APIError(Exception):
    """Shaped like provider SDK errors: an HTTP code, a status name and a message."""

    def __init__(self, code, status, message):
        super().__init__(f"{code} {status}. {message}")
        self.code, self.status = code, status


class WrapperError(Exception):
    """Like LangChain wrapping the provider's error."""


class ConnectError(Exception):
    """Named like httpx.ConnectError."""


PER_MINUTE = APIError(429, "RESOURCE_EXHAUSTED",
                      "You exceeded your current quota. quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier. "
                      "Please retry in 21.5s.")
PER_DAY = APIError(429, "RESOURCE_EXHAUSTED",
                   "You exceeded your current quota. quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier.")


@pytest.mark.parametrize(
    "err, kind, retry",
    [
        (PER_MINUTE, "rate_limit", True),
        (PER_DAY, "quota_exhausted", False),
        (APIError(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."), "auth", False),
        (APIError(403, "PERMISSION_DENIED", "Permission denied."), "auth", False),
        (APIError(404, "NOT_FOUND", "models/gemini-x is not found for API version v1beta"), "bad_request", False),
        (APIError(503, "UNAVAILABLE", "The model is overloaded."), "server", True),
        (ConnectError("[Errno 8] nodename nor servname provided, or not known"), "network", True),
        (ConnectionRefusedError("Connection refused"), "network", True),
        (TimeoutError("timed out"), "timeout", True),
        (ValueError("Response was blocked due to SAFETY"), "blocked", False),
        (RuntimeError("something odd"), "unknown", False),
    ],
)
def test_classification(err, kind, retry):
    info = classify_llm_error(err)
    assert (info.kind, info.retry) == (kind, retry)
    assert info.advice


def test_wrapped_errors_are_classified_by_their_cause():
    try:
        try:
            raise PER_DAY
        except APIError as inner:
            raise WrapperError("Error calling model") from inner
    except WrapperError as outer:
        assert classify_llm_error(outer).kind == "quota_exhausted"


def test_server_suggested_wait_is_used():
    assert classify_llm_error(PER_MINUTE).wait_s == pytest.approx(21.5)


def test_wait_is_capped():
    err = APIError(429, "RESOURCE_EXHAUSTED", "per minute. Please retry in 3600s.")
    assert classify_llm_error(err).wait_s == 60.0


class ScriptedLLM:
    """Raises the given errors in turn, then answers."""

    def __init__(self, *errors):
        self.errors, self.calls = list(errors), 0

    def invoke(self, messages):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def test_rate_limit_is_retried_once_after_waiting():
    waits, llm = [], ScriptedLLM(PER_MINUTE)
    reply, errors = invoke_with_policy(llm, [], sleep=waits.append)
    assert reply == "ok" and llm.calls == 2
    assert waits == [pytest.approx(21.5)]
    assert [e.kind for e in errors] == ["rate_limit"]


@pytest.mark.parametrize("err", [PER_DAY, APIError(401, "UNAUTHENTICATED", "bad key")])
def test_quota_and_auth_errors_are_not_retried(err):
    waits, llm = [], ScriptedLLM(err)
    reply, errors = invoke_with_policy(llm, [], sleep=waits.append)
    assert reply is None and llm.calls == 1 and waits == []


def test_gives_up_after_one_retry():
    llm = ScriptedLLM(TimeoutError("t"), TimeoutError("t"), TimeoutError("t"))
    reply, errors = invoke_with_policy(llm, [], sleep=lambda s: None)
    assert reply is None and llm.calls == 2
