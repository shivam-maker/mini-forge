"""Tests for forge/tools.py: policy-gated tools with scoped de-tokenization.

labels.json is used ONLY here, to check which real values reach the outbox
and that none reach the LLM.
"""

import json
from pathlib import Path

import pytest

from forge.catalogue import load_agent
from forge.letter_facts import parse_billed_amount
from forge.tokenizer import tokenize
from forge.tools import ToolContext, detokenize_scoped, execute_tool

ROOT = Path(__file__).resolve().parent.parent
PHI = {l["document_id"]: l["phi"] for l in json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))["labels"]}


def make_ctx(doc_id):
    """Tokenize a letter and build the context, the way the runner would."""
    text = (ROOT / "documents" / f"{doc_id}.txt").read_text(encoding="utf-8")
    correlation_id = f"run-{doc_id}"
    tokenize(text, correlation_id)
    return ToolContext(
        correlation_id=correlation_id,
        document_id=doc_id,
        agent=load_agent("denial_triage", correlation_id),
        billed_amount=parse_billed_amount(text),  # from code, not the LLM
    )


def read_outbox(outbox_dir, result):
    return json.loads((outbox_dir / result["outbox_file"]).read_text(encoding="utf-8"))


def assert_no_phi(doc_id, value):
    dumped = json.dumps(value)
    for field, phi_value in PHI[doc_id].items():
        assert phi_value not in dumped, f"{field} leaked"


APPEAL_TEXT = (
    "Re: patient [PATIENT_NAME_1], member [MEMBER_ID_1], claim [CLAIM_NUMBER_1], "
    "DOS [DATE_OF_SERVICE_1], DOB [DATE_OF_BIRTH_1]. We request reconsideration."
)


def test_route_to_work_queue_releases_only_claim_and_dos(outbox_dir):
    ctx = make_ctx("DOC-001")
    result = execute_tool(ctx, "route_to_work_queue", {
        "category": "missing_or_invalid_info", "action": "correct_and_resubmit",
        "sop_id": "SOP-101", "reason": "invalid modifier for [PATIENT_NAME_1]",
    })
    assert result["status"] == "ok"
    assert result["queue"] == "Billing Corrections"

    record = read_outbox(outbox_dir, result)
    text = json.dumps(record)
    phi = PHI["DOC-001"]
    assert phi["claim_number"] in text
    assert phi["date_of_service"] in text
    for field in ["patient_name", "date_of_birth", "member_id"]:
        assert phi[field] not in text, f"{field} leaked"
    assert "[PATIENT_NAME_1]" in text  # stayed a token
    assert record["released_fields"] == ["claim_number", "date_of_service"]
    assert result["outbox_file"] == "run-DOC-001_01_route_to_work_queue.json"


def test_draft_appeal_allowed_for_doc004(outbox_dir):
    ctx = make_ctx("DOC-004")  # medical necessity, $2,300
    result = execute_tool(ctx, "draft_appeal", {
        "category": "medical_necessity", "sop_id": "SOP-104",
        "appeal_text": APPEAL_TEXT, "records_to_attach": ["clinical notes", "orders"],
    })
    assert result == {"status": "ok", "queue": "Appeals", "outbox_file": result["outbox_file"]}

    text = json.dumps(read_outbox(outbox_dir, result))
    assert PHI["DOC-004"]["patient_name"] in text
    assert PHI["DOC-004"]["member_id"] in text
    assert PHI["DOC-004"]["date_of_birth"] not in text  # DOB is not in the allowed list
    assert "[DATE_OF_BIRTH_1]" in text


def test_draft_appeal_denied_for_doc005_writes_nothing(outbox_dir):
    ctx = make_ctx("DOC-005")  # $12,800 > $5,000
    assert ctx.billed_amount == 12800.0
    result = execute_tool(ctx, "draft_appeal", {
        "category": "medical_necessity", "sop_id": "SOP-104",
        "appeal_text": APPEAL_TEXT, "records_to_attach": [],
        "billed_amount": 100,  # the LLM's claim is ignored; ctx.billed_amount is used
    })
    assert result["status"] == "denied"
    assert not outbox_dir.exists() or list(outbox_dir.iterdir()) == []


def test_flag_for_human_review_releases_only_claim_number(outbox_dir):
    ctx = make_ctx("DOC-011")
    result = execute_tool(ctx, "flag_for_human_review", {
        "reason": "letter unreadable for [PATIENT_NAME_1] ([MEMBER_ID_1])",
        "category": "unknown", "suggested_action": "human_review", "sop_id": "SOP-199",
    })
    assert result["queue"] == "Human Review"
    record = read_outbox(outbox_dir, result)
    assert record["released_fields"] == ["claim_number"]
    text = json.dumps(record)
    assert PHI["DOC-011"]["claim_number"] in text
    for field in ["patient_name", "date_of_birth", "member_id", "date_of_service"]:
        assert PHI["DOC-011"][field] not in text, f"{field} leaked"


def test_denied_tools_return_denied(outbox_dir):
    ctx = make_ctx("DOC-010")
    for tool in ["submit_to_payer", "write_off", "delete_everything"]:
        assert execute_tool(ctx, tool, {})["status"] == "denied"
    assert not outbox_dir.exists()


def test_search_sop_tool_writes_no_outbox(outbox_dir):
    ctx = make_ctx("DOC-002")
    result = execute_tool(ctx, "search_sop", {"query": "CARC 197"})
    assert result["status"] == "ok"
    assert result["results"][0]["sop_id"] == "SOP-102"
    assert not outbox_dir.exists()


def test_tool_call_audit_logs_arg_names_only(audit_log):
    ctx = make_ctx("DOC-001")
    execute_tool(ctx, "flag_for_human_review", {"reason": "secret-ish reason text", "sop_id": "SOP-199"})
    calls = [e for e in audit_log() if e["step"] == "tool_call"]
    assert calls[-1]["details"]["arg_keys"] == ["reason", "sop_id"]
    log_text = json.dumps(audit_log())
    assert "secret-ish reason text" not in log_text
    assert_no_phi("DOC-001", audit_log())


@pytest.mark.parametrize("doc_id", sorted(PHI))
def test_nothing_returned_to_llm_contains_phi(doc_id):
    ctx = make_ctx(doc_id)
    calls = [
        ("search_sop", {"query": "denied claim"}),
        ("route_to_work_queue", {"category": "x", "action": "verify_eligibility", "sop_id": "SOP-106", "reason": "r"}),
        ("draft_appeal", {"category": "medical_necessity", "sop_id": "SOP-104", "appeal_text": APPEAL_TEXT, "records_to_attach": []}),
        ("flag_for_human_review", {"reason": "[PATIENT_NAME_1]", "category": "x", "suggested_action": "y", "sop_id": "SOP-199"}),
        ("submit_to_payer", {}),
    ]
    for tool, args in calls:
        assert_no_phi(doc_id, execute_tool(ctx, tool, args))


def test_detokenize_scoped_directly():
    tokenize("Patient: Jane Example\nClaim number: ABC-DEF-123\n", "c-1")
    payload = {"a": "[CLAIM_NUMBER_1] / [PATIENT_NAME_1]", "b": ["[CLAIM_NUMBER_1]", 5, None], "c": "[MADE_UP_9]"}
    out, released = detokenize_scoped("c-1", payload, ["claim_number"])
    assert out == {"a": "ABC-DEF-123 / [PATIENT_NAME_1]", "b": ["ABC-DEF-123", 5, None], "c": "[MADE_UP_9]"}
    assert released == ["claim_number"]
