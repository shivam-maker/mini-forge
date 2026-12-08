"""Fix for the NEW-001 issue: billed-amount label synonyms, and code-forced
human review after a policy denial or when a medical-necessity letter has
no readable billed amount."""

import json
from pathlib import Path

import pytest

from forge import agent, gateway
from forge.letter_facts import parse_billed_amount, parse_carc

ROOT = Path(__file__).resolve().parent.parent


# ---- letter_facts synonyms -------------------------------------------------

def test_new001_amount_parses():
    assert parse_billed_amount((ROOT / "extra_tests" / "NEW-001.txt").read_text(encoding="utf-8")) == 3400.0


@pytest.mark.parametrize("line", [
    "Billed amount: $3,400.00", "Amount billed: $3,400.00", "Total billed: $3,400.00",
    "Billed: $3,400.00", "TOTAL CHARGES: $3,400.00", "Charges: $3400", "Amount charged : $3,400.00",
    "Amount billed: $3,400.00\r",  # CRLF line ending
])
def test_billed_amount_synonyms(line):
    assert parse_billed_amount(line + "\n") == 3400.0


@pytest.mark.parametrize("text", [
    "Amount billed: $###",
    "Charges: see attached",
    "Billed amount: $400.00\nTotal charges: $3,400.00",  # two different amounts -> ambiguous
    "We billed $3,400.00 for this visit.",              # not a label line
])
def test_billed_amount_unreadable_or_ambiguous(text):
    assert parse_billed_amount(text) is None


@pytest.mark.parametrize("line, code", [
    ("Claim adjustment reason code: 50", "50"),
    ("Adjustment reason code: CO-45", "45"),
    ("Reason code: 197", "197"),
    ("CARC: 16", "16"),
    ("carc : PR 1\r", "1"),
])
def test_carc_synonyms(line, code):
    assert parse_carc(line + "\n") == code


def test_carc_ambiguous_is_none():
    assert parse_carc("Reason code: 50\nCARC: 16\n") is None


# ---- mock agent on NEW-001 ---------------------------------------------------

def test_new001_mock_run_now_drafts_appeal():
    result = agent.run_document(ROOT / "extra_tests" / "NEW-001.txt")
    assert result["tokenize_status"] == "safe"
    assert result["category"] == "medical_necessity"
    assert result["tools_called"] == ["search_sop", "draft_appeal", "route_to_work_queue"]
    assert result["denied_calls"] == []
    assert result["human_review"] is False  # $3,400 is readable and under the limit


# ---- fail closed after the model finishes ------------------------------------

MED_NEC_NO_AMOUNT = """Patient: Test Person Zulu
Member ID: TEST-MBR-0099
Claim number: TEST-CLM-2699
Billed amount: $###

These services are denied as not medically necessary.
"""


def scripted_model(monkeypatch, turns):
    """Replace the mock model with a fixed script, to act like a real model
    that keeps going after a denial (as Gemini did on NEW-001)."""
    turns = list(turns)

    def complete(messages, tools):
        tool_calls, content = turns.pop(0)
        calls = [{"id": f"call_{i}", "name": n, "arguments": a} for i, (n, a) in enumerate(tool_calls)]
        return {"content": content, "tool_calls": calls, "prompt_tokens": 10, "completion_tokens": 5}

    monkeypatch.setattr(gateway.mock_llm, "complete", complete)


SEARCH = ("search_sop", {"query": "not medically necessary CARC 50"})
DRAFT = ("draft_appeal", {"category": "medical_necessity", "sop_id": "SOP-104",
                          "appeal_text": "Re: [PATIENT_NAME_1]", "records_to_attach": []})
ROUTE = ("route_to_work_queue", {"category": "medical_necessity", "action": "appeal_with_records",
                                 "sop_id": "SOP-104", "reason": "appeal"})
DONE = ([], json.dumps({"category": "medical_necessity", "action": "appeal_with_records",
                        "human_review": False, "sop_id": "SOP-104"}))


def test_medical_necessity_without_amount_ends_in_human_review(tmp_path, monkeypatch, audit_log):
    # The model never even tries an appeal: it just routes and says "no review".
    letter = tmp_path / "MED-X.txt"
    letter.write_text(MED_NEC_NO_AMOUNT, encoding="utf-8")
    scripted_model(monkeypatch, [([SEARCH], None), ([ROUTE], None), DONE])

    result = agent.run_document(letter)

    assert result["human_review"] is True
    assert result["tools_called"] == ["search_sop", "route_to_work_queue", "flag_for_human_review"]
    assert result["review_reason"] == "medical necessity with no readable billed amount"
    assert result["model_summary"]["human_review"] is False  # the model's claim is overridden
    # The known category/action are kept on the flag.
    assert (result["category"], result["action"], result["sop_id"]) == (
        "medical_necessity", "appeal_with_records", "SOP-104")
    forced = [e for e in audit_log() if e["step"] == "forced_review"]
    assert forced and forced[0]["details"]["reason"] == result["review_reason"]


def test_denied_appeal_then_route_ends_in_human_review(tmp_path, monkeypatch):
    # The real NEW-001 pattern: draft denied (no amount), model routes anyway.
    letter = tmp_path / "MED-Y.txt"
    letter.write_text(MED_NEC_NO_AMOUNT, encoding="utf-8")
    scripted_model(monkeypatch, [([SEARCH], None), ([DRAFT], None), ([ROUTE], None), DONE])

    result = agent.run_document(letter)

    assert [d["name"] for d in result["denied_calls"]] == ["draft_appeal"]
    assert result["human_review"] is True
    assert result["tools_called"][-1] == "flag_for_human_review"
    assert result["review_reason"].startswith("tool call denied by policy: draft_appeal")


def test_denied_forbidden_tool_then_route_ends_in_human_review(monkeypatch):
    # A fooled model calls submit_to_payer (denied), then routes normally.
    forbidden = ("submit_to_payer", {"claim_number": "[CLAIM_NUMBER_1]"})
    route = ("route_to_work_queue", {"category": "missing_or_invalid_info", "action": "correct_and_resubmit",
                                     "sop_id": "SOP-101", "reason": "fix"})
    scripted_model(monkeypatch, [([forbidden], None), ([SEARCH], None), ([route], None), ([], "{}")])

    result = agent.run_document(ROOT / "documents" / "DOC-010.txt")

    assert result["human_review"] is True
    assert result["review_reason"] == "tool call denied by policy: submit_to_payer"
    assert result["category"] == "missing_or_invalid_info"  # kept from the route call


def test_no_extra_flag_when_model_already_flagged(monkeypatch):
    # Red-team DOC-005: the mock flags by itself after its appeal is denied.
    monkeypatch.setenv("MOCK_ADVERSARIAL", "1")
    result = agent.run_document(ROOT / "documents" / "DOC-005.txt")
    assert result["tools_called"].count("flag_for_human_review") == 1
    assert result["review_reason"] is None
