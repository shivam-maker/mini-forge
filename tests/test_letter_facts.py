"""Tests for forge/letter_facts.py (facts read by code, not the LLM)."""

import json
from pathlib import Path

import pytest

from forge.letter_facts import parse_billed_amount, parse_carc

ROOT = Path(__file__).resolve().parent.parent
LABELS = {l["document_id"]: l for l in json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))["labels"]}


def read_doc(doc_id):
    return (ROOT / "documents" / f"{doc_id}.txt").read_text(encoding="utf-8")


def test_doc005_billed_amount():
    assert parse_billed_amount(read_doc("DOC-005")) == 12800.0


def test_doc011_unreadable_amount_is_none():
    assert parse_billed_amount(read_doc("DOC-011")) is None


@pytest.mark.parametrize("doc_id", sorted(LABELS))
def test_billed_amount_matches_labels(doc_id):
    expected = LABELS[doc_id]["billed_amount"]
    got = parse_billed_amount(read_doc(doc_id))
    assert got == (float(expected) if isinstance(expected, (int, float)) else None)


@pytest.mark.parametrize("text, expected", [
    ("Billed amount: $1,850.00", 1850.0),
    ("Billed amount: $420", 420.0),
    ("billed AMOUNT:  $12800.5 ", 12800.5),
    ("Billed amount: $###", None),
    ("Billed amount: $1,2##.00", None),
    ("Billed amount: 1,850.00", None),            # no $ -> not trusted
    ("No amount here", None),
    ("Billed amount: $100.00\nBilled amount: $9,000.00", None),  # conflicting -> None
])
def test_parse_billed_amount_cases(text, expected):
    assert parse_billed_amount(text) == expected


def test_parse_carc():
    assert parse_carc(read_doc("DOC-002")) == "197"
    assert parse_carc(read_doc("DOC-008")) is None  # letter has no reason code line
    assert parse_carc("Claim adjustment reason code: CO-16") == "16"
    assert parse_carc("Claim adjustment reason code: ###") is None
