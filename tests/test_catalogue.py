"""Tests for forge/catalogue.py and forge/audit.py."""

import pytest

from forge import audit
from forge.catalogue import AgentNotApproved, AgentSpec, load_agent


def test_load_approved_agent(audit_log):
    agent = load_agent("denial_triage", correlation_id="run-1")

    assert isinstance(agent, AgentSpec)
    assert agent.name == "denial_triage"
    assert agent.allowed_tools == ["search_sop", "route_to_work_queue", "draft_appeal", "flag_for_human_review"]
    assert agent.max_steps == 8
    assert agent.max_tokens_per_run == 20000
    assert agent.max_cost_usd_per_run == 0.05

    entries = audit_log()
    assert len(entries) == 1
    assert entries[0]["step"] == "catalogue"
    assert entries[0]["correlation_id"] == "run-1"
    assert entries[0]["details"] == {"agent": "denial_triage", "decision": "approved"}


def test_unknown_agent_is_refused_and_logged(audit_log):
    with pytest.raises(AgentNotApproved):
        load_agent("evil_agent", correlation_id="run-2")

    entries = audit_log()
    assert len(entries) == 1
    assert entries[0]["step"] == "catalogue"
    assert entries[0]["details"] == {"agent": "evil_agent", "decision": "refused"}


def test_audit_log_creates_dir_and_appends(audit_log):
    assert not audit.LOG_PATH.parent.exists()  # logs/ doesn't exist yet
    audit.log("c-1", "tokenize", token_count=6)
    audit.log("c-1", "output", status="safe")

    entries = audit_log()
    assert [e["step"] for e in entries] == ["tokenize", "output"]
    assert entries[0]["details"] == {"token_count": 6}
    assert entries[0]["timestamp"].endswith("+00:00")  # UTC


def test_audit_rejects_unknown_step():
    with pytest.raises(ValueError):
        audit.log("c-1", "made_up_step")
