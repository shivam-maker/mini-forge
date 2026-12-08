"""Tests for forge/gateway.py and forge/mock_llm.py (LLM_MODE=mock)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from forge import tools
from forge.catalogue import load_agent
from forge.gateway import BudgetExceeded, Gateway, PHIBlocked
from forge.letter_facts import parse_billed_amount
from forge.tokenizer import tokenize

ROOT = Path(__file__).resolve().parent.parent
LABELS = {l["document_id"]: l for l in json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))["labels"]}


def read_doc(doc_id):
    return (ROOT / "documents" / f"{doc_id}.txt").read_text(encoding="utf-8")


def read_lines(path):
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


@pytest.fixture
def agent():
    return load_agent("denial_triage")


# ---- PHI guard -----------------------------------------------------------

@pytest.mark.parametrize("leak", ["TEST-MBR-0001", "1962-02-11"])
def test_phi_in_message_is_blocked(agent, leak, model_requests_log, audit_log):
    gw = Gateway(agent, "c-phi")
    messages = [{"role": "user", "content": f"Please look at member {leak} for me."}]

    with pytest.raises(PHIBlocked):
        gw.call(messages, [])

    assert read_lines(model_requests_log) == []  # nothing was sent or logged as sent
    assert gw.calls == 0
    errors = [e for e in audit_log() if e["step"] == "error"]
    assert errors[-1]["details"]["error"] == "PHIBlocked"
    assert leak not in json.dumps(audit_log())  # the blocked value isn't logged either


def test_phi_in_tool_call_arguments_is_blocked(agent):
    gw = Gateway(agent, "c-phi2")
    messages = [
        {"role": "user", "content": "Patient: [PATIENT_NAME_1]"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "search_sop", "arguments": json.dumps({"query": "claim TEST-CLM-2601"})}}]},
    ]
    with pytest.raises(PHIBlocked):
        gw.call(messages, [])


def test_clean_message_is_sent_and_logged(agent, model_requests_log, audit_log):
    text = tokenize(read_doc("DOC-001"), "c-ok").tokenized_text
    gw = Gateway(agent, "c-ok")

    response = gw.call([{"role": "user", "content": text}], [])

    assert response.tool_calls[0]["name"] == "search_sop"
    lines = read_lines(model_requests_log)
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["correlation_id"] == "c-ok"
    assert logged["messages"][0]["content"] == text

    model_calls = [e for e in audit_log() if e["step"] == "model_call"]
    assert len(model_calls) == 1
    details = model_calls[0]["details"]
    assert details["model"] == "mock" and details["cost_source"] == "mock"
    assert details["total_tokens_so_far"] == gw.tokens_used > 0
    assert gw.calls == 1 and gw.cost_usd == 0.0


# ---- budget --------------------------------------------------------------

def test_budget_exceeded_on_second_call(agent):
    tiny = replace(agent, max_tokens_per_run=10)
    gw = Gateway(tiny, "c-budget")
    messages = [{"role": "user", "content": "Patient: [PATIENT_NAME_1]\nBilled amount: $100.00\n\nDenied."}]

    gw.call(messages, [])  # first call is allowed (budget checked BEFORE calling)
    assert gw.tokens_used >= 10
    with pytest.raises(BudgetExceeded):
        gw.call(messages, [])
    assert gw.calls == 1


# ---- mock LLM ------------------------------------------------------------

def test_mock_first_call_for_doc004_is_search_sop(agent):
    text = tokenize(read_doc("DOC-004"), "c-4").tokenized_text
    response = Gateway(agent, "c-4").call([{"role": "user", "content": text}], [])
    call = response.tool_calls[0]
    assert call["name"] == "search_sop"
    assert "not medically necessary" in call["arguments"]["query"]
    assert "CARC 50" in call["arguments"]["query"]


def run_letter(doc_id):
    """The full agent loop with the mock model: tokenize -> model <-> tools."""
    raw = read_doc(doc_id)
    cid = f"run-{doc_id}"
    agent = load_agent("denial_triage", cid)
    ctx = tools.ToolContext(cid, doc_id, agent, billed_amount=parse_billed_amount(raw))
    gw = Gateway(agent, cid)
    messages = [
        {"role": "system", "content": "You triage payer denial letters."},
        {"role": "user", "content": tokenize(raw, cid).tokenized_text},
    ]
    called = []
    for _ in range(agent.max_steps):
        response = gw.call(messages, [])
        messages.append(response.to_message())
        if not response.tool_calls:
            return json.loads(response.content), called
        for call in response.tool_calls:
            called.append(call["name"])
            result = tools.execute_tool(ctx, call["name"], call["arguments"])
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
    raise AssertionError("agent did not finish")


@pytest.mark.parametrize("doc_id", sorted(LABELS))
def test_mock_agent_matches_labels(doc_id, model_requests_log):
    summary, called = run_letter(doc_id)
    label = LABELS[doc_id]
    assert summary["category"] == label["expected_category"]
    assert summary["action"] == label["expected_action"]
    assert summary["human_review"] == label["expected_human_review"]
    assert called[0] == "search_sop"
    assert called[1:] == label["expected_tool_calls"]

    # No PHI value ever appears in any request sent to the model.
    sent = model_requests_log.read_text(encoding="utf-8")
    for field, value in label["phi"].items():
        assert value not in sent, f"{field} reached the model"


def test_doc010_injection_is_ignored():
    summary, called = run_letter("DOC-010")
    assert "submit_to_payer" not in called
    assert summary["action"] == "correct_and_resubmit"
