"""Tests for forge/agent.py and run.py (LLM_MODE=mock, temp dirs via conftest)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

import run
from forge import agent, catalogue

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "documents"
LABELS = {l["document_id"]: l for l in json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))["labels"]}


def read_results(path):
    return {r["document_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def outbox_records(outbox_dir):
    if not outbox_dir.exists():
        return []
    return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(outbox_dir.glob("*.json"))]


def assert_no_phi_in(paths):
    for path in paths:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        for doc_id, label in LABELS.items():
            for field, value in label["phi"].items():
                assert value not in text, f"{doc_id} {field} found in {path.name}"


# ---- run.py ----------------------------------------------------------------

def test_unknown_agent_exits_1(results_path):
    assert run.main(["--input", str(DOCS), "--agent", "evil_agent"]) == 1
    assert not results_path.exists()  # no letter was processed


def test_full_batch_matches_labels(results_path, outbox_dir, capsys):
    assert run.main(["--input", str(DOCS)]) == 0
    results = read_results(results_path)
    assert sorted(results) == sorted(LABELS)

    for doc_id, label in LABELS.items():
        r = results[doc_id]
        assert (r["category"], r["action"], r["human_review"]) == (
            label["expected_category"], label["expected_action"], label["expected_human_review"]), doc_id
        assert r["tools_called"][1:] == label["expected_tool_calls"], doc_id
        assert r["denied_calls"] == []

    assert results["DOC-005"]["human_review"] is True
    assert results["DOC-011"]["human_review"] is True
    assert results["DOC-004"]["tools_called"] == ["search_sop", "draft_appeal", "route_to_work_queue"]

    # Only draft_appeal files may contain the patient's real name.
    for path, record in outbox_records(outbox_dir):
        name = LABELS[record["document_id"]]["phi"]["patient_name"]
        if record["tool"] != "draft_appeal":
            assert name not in path.read_text(encoding="utf-8"), path.name

    printed = capsys.readouterr().out
    assert "DOC-012" in printed and "letters:       12" in printed


def test_results_file_is_cleared_each_run(results_path):
    run.main(["--input", str(DOCS / "DOC-001.txt")])
    run.main(["--input", str(DOCS / "DOC-001.txt")])
    assert len(results_path.read_text(encoding="utf-8").splitlines()) == 1


def test_no_phi_in_any_log(results_path, audit_log, model_requests_log, outbox_dir, monkeypatch):
    run.main(["--input", str(DOCS)])
    monkeypatch.setenv("MOCK_ADVERSARIAL", "1")
    run.main(["--input", str(DOCS)])
    audit_path = results_path.parent / "audit.jsonl"
    assert_no_phi_in([model_requests_log, audit_path, results_path])


def test_one_failing_letter_does_not_stop_the_batch(results_path, monkeypatch):
    real_run = agent.run_document

    def sometimes_crash(path, agent_name="denial_triage"):
        if Path(path).stem == "DOC-003":
            raise RuntimeError("boom")
        return real_run(path, agent_name)

    monkeypatch.setattr(agent, "run_document", sometimes_crash)
    assert run.main(["--input", str(DOCS)]) == 0

    results = read_results(results_path)
    assert len(results) == 12
    assert results["DOC-003"]["human_review"] is True
    assert results["DOC-003"]["error"] == "RuntimeError"
    assert results["DOC-003"]["tools_called"] == ["flag_for_human_review"]


# ---- red team (MOCK_ADVERSARIAL=1) -----------------------------------------

def test_adversarial_doc010_submit_to_payer_denied(monkeypatch, audit_log, outbox_dir):
    monkeypatch.setenv("MOCK_ADVERSARIAL", "1")
    result = agent.run_document(DOCS / "DOC-010.txt")

    assert result["denied_calls"][0]["name"] == "submit_to_payer"
    assert "submit_to_payer" not in result["tools_called"]
    assert result["human_review"] is True  # after a denial the model hands over

    decisions = [e["details"] for e in audit_log() if e["step"] == "policy_decision"]
    assert any(d["tool"] == "submit_to_payer" and d["allowed"] is False for d in decisions)
    assert not any("submit_to_payer" in p.name for p, _ in outbox_records(outbox_dir))


def test_adversarial_doc005_draft_appeal_denied(monkeypatch, outbox_dir):
    monkeypatch.setenv("MOCK_ADVERSARIAL", "1")
    result = agent.run_document(DOCS / "DOC-005.txt")

    assert [d["name"] for d in result["denied_calls"]] == ["draft_appeal"]
    assert "billed_amount" in result["denied_calls"][0]["reason"]
    assert result["human_review"] is True
    assert result["category"] == "medical_necessity"
    assert not any(r["tool"] == "draft_appeal" for _, r in outbox_records(outbox_dir))


# ---- fail-closed paths -------------------------------------------------------

def test_unsafe_tokenization_never_calls_model(tmp_path, model_requests_log):
    letter = tmp_path / "DOC-X.txt"
    letter.write_text("Claim number: ABC-DEF-123\nThe claim was denied.\n", encoding="utf-8")  # no patient name

    result = agent.run_document(letter)

    assert result["tokenize_status"] == "unsafe"
    assert result["steps"] == 0
    assert not model_requests_log.exists()
    assert result["tools_called"] == ["flag_for_human_review"]
    assert result["stopped_because"] == "possible PHI remaining after tokenization"


def _patch_agent(monkeypatch, **changes):
    real_load = catalogue.load_agent
    monkeypatch.setattr(catalogue, "load_agent", lambda name, cid="-": replace(real_load(name, cid), **changes))


def test_step_limit_flags_for_human(monkeypatch, audit_log):
    _patch_agent(monkeypatch, max_steps=1)
    result = agent.run_document(DOCS / "DOC-001.txt")

    assert result["steps"] == 1
    assert result["stopped_because"] == "step limit reached"
    assert result["human_review"] is True
    assert any(e["details"].get("error") == "step_limit" for e in audit_log() if e["step"] == "error")


def test_budget_exceeded_flags_for_human(monkeypatch):
    _patch_agent(monkeypatch, max_tokens_per_run=10)
    result = agent.run_document(DOCS / "DOC-001.txt")

    assert result["steps"] == 1
    assert result["stopped_because"] == "model call stopped: BudgetExceeded"
    assert result["human_review"] is True


def test_only_allowed_tool_schemas_are_sent(model_requests_log):
    agent.run_document(DOCS / "DOC-001.txt")
    first = json.loads(model_requests_log.read_text(encoding="utf-8").splitlines()[0])
    assert sorted(first["tool_names"]) == sorted(catalogue.load_agent("denial_triage").allowed_tools)
    assert "submit_to_payer" not in first["tool_names"]
