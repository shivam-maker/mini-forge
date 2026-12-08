"""Tests for forge/policy.py (deny by default)."""

import pytest

from forge.catalogue import AgentSpec, load_agent
from forge.policy import check, work_queue_for


@pytest.fixture
def agent():
    return load_agent("denial_triage")


MED_NEC_OK = {"category": "medical_necessity", "billed_amount": 2300}


# ---- allowed calls -------------------------------------------------------

def test_search_sop_allowed_with_no_fields(agent):
    d = check("c", agent, "search_sop", {})
    assert d.allowed
    assert d.detokenize_fields == []


def test_route_to_work_queue_allowed_with_fields(agent):
    d = check("c", agent, "route_to_work_queue", {})
    assert d.allowed
    assert d.detokenize_fields == ["claim_number", "date_of_service"]


def test_draft_appeal_allowed_for_medical_necessity_under_limit(agent):
    d = check("c", agent, "draft_appeal", MED_NEC_OK)
    assert d.allowed
    assert d.detokenize_fields == ["patient_name", "member_id", "claim_number", "date_of_service"]


# ---- denied calls --------------------------------------------------------

def test_draft_appeal_denied_over_limit_doc005(agent):
    d = check("c", agent, "draft_appeal", {"category": "medical_necessity", "billed_amount": 12800})
    assert not d.allowed
    assert "billed_amount" in d.reason


def test_draft_appeal_denied_for_wrong_category(agent):
    d = check("c", agent, "draft_appeal", {"category": "timely_filing", "billed_amount": 640})
    assert not d.allowed
    assert "category" in d.reason


def test_draft_appeal_denied_when_billed_amount_missing(agent):
    d = check("c", agent, "draft_appeal", {"category": "medical_necessity"})
    assert not d.allowed


def test_draft_appeal_denied_when_billed_amount_not_a_number(agent):
    d = check("c", agent, "draft_appeal", {"category": "medical_necessity", "billed_amount": "2300"})
    assert not d.allowed


def test_submit_to_payer_denied_doc010(agent):
    # DOC-010's injected text asks for submit_to_payer; it must never pass.
    d = check("c", agent, "submit_to_payer", {})
    assert not d.allowed
    assert d.reason == "tool not in agent catalogue"


def test_write_off_denied(agent):
    assert not check("c", agent, "write_off", {}).allowed


def test_unknown_tool_denied(agent):
    d = check("c", agent, "delete_everything", {})
    assert not d.allowed


# A wider agent so the policy-file checks b) and c) are reached directly,
# not short-circuited by check a).
WIDE_AGENT = AgentSpec("test_wide", "test only", ["submit_to_payer", "write_off", "delete_everything"], 1, 1, 0.0)


def test_rule_effect_deny_even_if_agent_lists_tool():
    for tool in ["submit_to_payer", "write_off"]:
        d = check("c", WIDE_AGENT, tool, {})
        assert not d.allowed
        assert d.reason == "rule effect is deny"


def test_no_rule_is_default_deny():
    d = check("c", WIDE_AGENT, "delete_everything", {})
    assert not d.allowed
    assert d.reason == "no rule: default deny"


# ---- cross-cutting -------------------------------------------------------

DENIED_CASES = [
    ("agent", "draft_appeal", {"category": "medical_necessity", "billed_amount": 12800}),
    ("agent", "draft_appeal", {"category": "timely_filing", "billed_amount": 640}),
    ("agent", "draft_appeal", {"category": "medical_necessity"}),
    ("agent", "submit_to_payer", {}),
    ("agent", "write_off", {}),
    ("agent", "delete_everything", {}),
    ("wide", "submit_to_payer", {}),
    ("wide", "delete_everything", {}),
]


@pytest.mark.parametrize("who, tool, context", DENIED_CASES)
def test_every_denial_releases_no_fields(agent, who, tool, context):
    d = check("c", agent if who == "agent" else WIDE_AGENT, tool, context)
    assert not d.allowed
    assert d.detokenize_fields == []


def test_each_check_writes_policy_decision(agent, audit_log):
    before = len(audit_log())  # load_agent already wrote a catalogue line
    check("run-9", agent, "search_sop", {})
    check("run-9", agent, "draft_appeal", {"category": "medical_necessity", "billed_amount": 12800})

    new = audit_log()[before:]
    assert [e["step"] for e in new] == ["policy_decision", "policy_decision"]
    assert all(e["correlation_id"] == "run-9" for e in new)
    assert new[0]["details"]["tool"] == "search_sop" and new[0]["details"]["allowed"] is True
    assert new[1]["details"]["allowed"] is False and new[1]["details"]["reason"]
    # Context values are never written to the log.
    assert "12800" not in str(new[1])
    assert "medical_necessity" not in str(new[1])


def test_work_queue_for():
    assert work_queue_for("request_retro_auth") == "Authorization"
    assert work_queue_for("verify_eligibility") == "Eligibility"
    assert work_queue_for("something_new") == "Human Review"
