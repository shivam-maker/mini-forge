"""Tests for forge/sop_search.py."""

from forge import sop_search
from forge.sop_search import search_sop


def ids(results):
    return [r["sop_id"] for r in results]


def test_medical_necessity_query():
    assert ids(search_sop("not medically necessary"))[0] == "SOP-104"


def test_carc_query():
    assert ids(search_sop("CARC 197"))[0] == "SOP-102"


def test_draft_sop_is_never_returned():
    for query in ["write off claim", "write-off small balance under $1,000", "SOP-110 draft", "DRAFT"]:
        assert "SOP-110" not in ids(search_sop(query, top_k=10))


def test_general_rules_always_last():
    for query in ["CARC 197", "duplicate", "zzz nothing matches"]:
        assert ids(search_sop(query))[-1] == "SOP-199"


def test_result_fields():
    top = search_sop("CARC 50")[0]
    assert top["sop_id"] == "SOP-104"
    assert top["carc"] == "50"
    assert top["action"] == "appeal_with_records"
    assert top["title"].startswith("SOP-104")
    assert "Draft an appeal" in top["text"]


def test_skipped_draft_is_audit_logged(audit_log):
    sop_search.load_index()  # rebuild so the skip is written to this test's log
    skipped = [e for e in audit_log() if e["step"] == "sop_index_skipped"]
    assert [e["details"] for e in skipped] == [{"sop_id": "SOP-110", "status": "draft"}]
