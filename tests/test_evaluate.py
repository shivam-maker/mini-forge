"""Tests for evaluate.py (all files in tmp dirs)."""

import json
from pathlib import Path

import pytest

import evaluate

ROOT = Path(__file__).resolve().parent.parent
LABELS = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))["labels"]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def perfect_results():
    """Results that exactly match labels.json (as a correct run would produce)."""
    return [{
        "document_id": l["document_id"],
        "correlation_id": f"cid{i}",
        "category": l["expected_category"],
        "action": l["expected_action"],
        "human_review": l["expected_human_review"],
        "tools_called": ["search_sop"] + l["expected_tool_calls"],
        "tokens": 100,
        "cost_usd": 0.001,
    } for i, l in enumerate(LABELS)]


def run_eval(tmp_path, capsys):
    report_path = tmp_path / "eval_report.json"
    code = evaluate.main(["--logs-dir", str(tmp_path / "logs"), "--report", str(report_path)])
    out = capsys.readouterr().out
    return code, out, json.loads(report_path.read_text(encoding="utf-8")), report_path


def request_line(text, cid="cid-x"):
    return {"correlation_id": cid, "model": "mock", "messages": [{"role": "user", "content": text}]}


def test_member_id_leak_is_counted_but_never_printed(tmp_path, capsys):
    write_jsonl(tmp_path / "logs" / "model_requests.jsonl",
                [request_line("[PATIENT_NAME_1] fine"), request_line("member TEST-MBR-0003 here", "cid-leak")])

    code, out, report, report_path = run_eval(tmp_path, capsys)

    scan = report["phi_leak_scan"]["model_requests.jsonl"]
    assert scan["lines_scanned"] == 2
    assert scan["leak_count"] == 1
    assert scan["leaks"][0]["field"] == "member_id"
    assert scan["leaks"][0]["correlation_id"] == "cid-leak"
    assert code == 1
    assert "TEST-MBR-0003" not in out
    assert "TEST-MBR-0003" not in report_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("variant", ["02/11/1962", "2/11/1962", "February 11, 1962", "1962-02-11", "feb 11, 1962"])
def test_date_variants_are_detected(tmp_path, capsys, variant):
    # DOC-001's date of birth is 1962-02-11.
    write_jsonl(tmp_path / "logs" / "model_requests.jsonl", [request_line(f"born {variant}.")])
    code, out, report, _ = run_eval(tmp_path, capsys)
    leaks = report["phi_leak_scan"]["model_requests.jsonl"]["leaks"]
    assert [l["field"] for l in leaks] == ["date_of_birth"]
    assert code == 1
    assert variant not in out


def test_value_right_after_a_newline_is_detected(tmp_path, capsys):
    # In raw JSON the newline becomes "\n", which would hide the value from a naive scan.
    write_jsonl(tmp_path / "logs" / "model_requests.jsonl", [request_line("DOB:\n1962-02-11")])
    _, _, report, _ = run_eval(tmp_path, capsys)
    assert report["phi_leak_scan"]["model_requests.jsonl"]["leak_count"] == 1


def test_lowercase_name_detected_but_not_inside_other_dates(tmp_path, capsys):
    write_jsonl(tmp_path / "logs" / "model_requests.jsonl", [
        request_line("hello test patient alpha"),   # name, lowercase -> leak
        request_line("on 12/11/1962 nothing"),      # contains "2/11/1962" but is a different date
    ])
    _, _, report, _ = run_eval(tmp_path, capsys)
    leaks = report["phi_leak_scan"]["model_requests.jsonl"]["leaks"]
    assert [(l["line"], l["field"]) for l in leaks] == [(1, "patient_name")]


def test_perfect_results_give_100_percent(tmp_path, capsys):
    logs = tmp_path / "logs"
    write_jsonl(logs / "results.jsonl", perfect_results())
    write_jsonl(logs / "model_requests.jsonl", [request_line("[PATIENT_NAME_1] only tokens")])

    code, out, report, _ = run_eval(tmp_path, capsys)

    for check, acc in report["accuracy"].items():
        assert (acc["correct"], acc["total"], acc["percent"]) == (12, 12, 100.0), check
    assert report["failures"] == []
    assert report["total_tokens"] == 1200
    assert report["total_cost_usd"] == pytest.approx(0.012)
    assert code == 0
    assert "WARNING" not in out


def test_missing_and_wrong_results_are_failures(tmp_path, capsys):
    results = perfect_results()
    results = [r for r in results if r["document_id"] != "DOC-011"]  # missing
    wrong = next(r for r in results if r["document_id"] == "DOC-005")
    wrong["human_review"] = False
    wrong["tools_called"] = ["search_sop", "draft_appeal", "route_to_work_queue"]
    write_jsonl(tmp_path / "logs" / "results.jsonl", results)

    _, out, report, _ = run_eval(tmp_path, capsys)

    assert report["accuracy"]["category"]["correct"] == 11  # DOC-011 missing
    assert report["accuracy"]["human_review"]["correct"] == 10
    assert report["accuracy"]["tools"]["correct"] == 10
    failed = {(f["document_id"], f["field"]) for f in report["failures"]}
    assert ("DOC-011", "all") in failed
    assert ("DOC-005", "human_review") in failed and ("DOC-005", "tools") in failed
    assert "DOC-005: human_review expected True, got False" in out


def test_missing_requests_log_warns(tmp_path, capsys):
    code, out, report, _ = run_eval(tmp_path, capsys)
    assert "leak scan proved nothing" in out
    assert report["results_found"] == 0
    assert code == 0


def test_denials_counted_for_this_run_only(tmp_path, capsys):
    logs = tmp_path / "logs"
    write_jsonl(logs / "results.jsonl", perfect_results())
    decision = lambda cid, tool, allowed, reason: {
        "correlation_id": cid, "step": "policy_decision",
        "details": {"tool": tool, "allowed": allowed, "reason": reason}}
    write_jsonl(logs / "audit.jsonl", [
        decision("cid0", "submit_to_payer", False, "tool not in agent catalogue"),
        decision("cid1", "search_sop", True, "allowed by rule"),
        decision("old-run", "write_off", False, "tool not in agent catalogue"),  # other run: ignored
        {"correlation_id": "cid0", "step": "model_call", "details": {"model": "mock"}},
    ])
    _, _, report, _ = run_eval(tmp_path, capsys)
    assert report["policy_denials"]["count"] == 1
    assert report["policy_denials"]["by_tool_and_reason"][0]["tool"] == "submit_to_payer"
    assert report["mode"] == "mock"


def test_full_pipeline_end_to_end(tmp_path, capsys, results_path, model_requests_log, audit_log):
    """A real mock run (temp dirs from conftest) evaluated honestly."""
    import run
    assert run.main(["--input", str(ROOT / "documents")]) == 0
    capsys.readouterr()

    report_path = tmp_path / "report.json"
    code = evaluate.main(["--logs-dir", str(results_path.parent), "--report", str(report_path)])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 0
    assert report["phi_leak_scan"]["model_requests.jsonl"]["lines_scanned"] > 0
    assert report["total_leaks"] == 0
    assert all(acc["percent"] == 100.0 for acc in report["accuracy"].values())
