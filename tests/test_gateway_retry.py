"""Retry behaviour of the gateway in real mode, with a fake litellm.completion.
No network: litellm.completion and completion_cost are replaced."""

import json
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest

from forge import agent, gateway
from forge.catalogue import load_agent
from forge.gateway import BudgetExceeded, Gateway

MESSAGES = [{"role": "user", "content": "Patient: [PATIENT_NAME_1]\nDenied, CARC 16."}]


def fake_response(text="done"):
    """Just enough of a LiteLLM response for the gateway to read."""
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                           usage=SimpleNamespace(prompt_tokens=50, completion_tokens=5))


def rate_limit():
    return litellm.RateLimitError(message="slow down", llm_provider="gemini", model="gemini/x")


def unavailable():
    return litellm.ServiceUnavailableError(message="503", llm_provider="gemini", model="gemini/x")


def bad_request():
    return litellm.BadRequestError(message="bad", model="gemini/x", llm_provider="gemini")


@pytest.fixture
def fake_llm(monkeypatch):
    """Real mode with a scripted litellm.completion. Returns (script, calls, waits)."""
    monkeypatch.setenv("LLM_MODE", "real")
    monkeypatch.setenv("LLM_MODEL", "gemini/x")
    script, calls, waits = [], [], []

    def completion(**request):
        calls.append(request)
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "completion_cost", lambda completion_response: 0.001)
    monkeypatch.setattr(gateway, "_sleep", waits.append)  # record instead of waiting
    return script, calls, waits


def test_rate_limit_then_success(fake_llm, audit_log):
    script, calls, waits = fake_llm
    script += [rate_limit(), fake_response("ok")]

    response = Gateway(load_agent("denial_triage"), "c-retry").call(MESSAGES, [])

    assert response.content == "ok"
    assert len(calls) == 2
    assert waits == [2]
    assert calls[0]["timeout"] == 60
    retries = [e["details"] for e in audit_log() if e["step"] == "model_retry"]
    assert retries == [{"error": "RateLimitError", "retry": 1, "wait_seconds": 2}]
    assert "Patient" not in json.dumps(audit_log())  # no message text in the log


def test_gives_up_after_four_retries(fake_llm):
    script, calls, waits = fake_llm
    script += [unavailable() for _ in range(5)]

    with pytest.raises(litellm.ServiceUnavailableError):
        Gateway(load_agent("denial_triage"), "c-exhaust").call(MESSAGES, [])

    assert waits == [2, 4, 8, 16]
    assert len(calls) == 5  # first try + 4 retries


def test_non_transient_error_is_not_retried(fake_llm, audit_log):
    script, calls, waits = fake_llm
    script += [bad_request()]

    with pytest.raises(litellm.BadRequestError):
        Gateway(load_agent("denial_triage"), "c-bad").call(MESSAGES, [])

    assert len(calls) == 1 and waits == []
    assert not [e for e in audit_log() if e["step"] == "model_retry"]


def test_budget_is_checked_again_before_a_retry(fake_llm, monkeypatch):
    script, calls, waits = fake_llm
    script += [rate_limit(), fake_response()]
    gw = Gateway(load_agent("denial_triage"), "c-budget")

    def spend_budget_while_waiting(seconds):
        waits.append(seconds)
        gw.tokens_used = gw.agent.max_tokens_per_run  # budget runs out during the wait

    monkeypatch.setattr(gateway, "_sleep", spend_budget_while_waiting)
    with pytest.raises(BudgetExceeded):
        gw.call(MESSAGES, [])
    assert len(calls) == 1  # the retry was never sent


def test_exhausted_retries_flag_the_letter(fake_llm, results_path):
    script, calls, waits = fake_llm
    script += [unavailable() for _ in range(5)]

    result = agent.run_document(Path(__file__).resolve().parent.parent / "documents" / "DOC-001.txt")

    assert result["error"] == "ServiceUnavailableError"
    assert result["human_review"] is True
    assert result["tools_called"] == ["flag_for_human_review"]
