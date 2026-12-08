"""Tokenizer tests for new letter formats (extra_tests/).

Every case must end either fully tokenized or marked unsafe - never
"safe" with PHI still in the text.
"""

from pathlib import Path

import pytest

from forge.tokenizer import strict_residual_scan, tokenize

EXTRA = Path(__file__).resolve().parent.parent / "extra_tests"


def read(name):
    return (EXTRA / name).read_text(encoding="utf-8")


def assert_tokenized_or_unsafe(result, values):
    leaked = [v for v in values if v.lower() in result.tokenized_text.lower()]
    assert not leaked or result.status == "unsafe", f"{len(leaked)} value(s) left in a 'safe' result"


# ---- NEW-001: different labels, CRLF line endings --------------------------

NEW_001_PHI = ["TST-998877", "Jordan", "Testperson", "CLM-55501", "07/19/1990", "09/30/2026"]


def test_new001_fully_tokenized():
    result = tokenize(read("NEW-001.txt"), "new-001")
    for value in NEW_001_PHI:
        assert value not in result.tokenized_text
    assert "Member #: [MEMBER_ID_1]" in result.tokenized_text
    assert "Service date: [DATE_OF_SERVICE_1]" in result.tokenized_text
    assert "the claim for [PATIENT_NAME_1] and" in result.tokenized_text  # name inside the sentence
    assert "$3,400.00" in result.tokenized_text and "Reason code 50" in result.tokenized_text
    assert result.status == "safe", result.reasons


def test_crlf_line_endings_work():
    text = "Patient: Ann Example\r\nMember ID: ZX-1234567\r\nWe saw Ann Example today.\r\n"
    result = tokenize(text, "crlf")
    assert "Ann" not in result.tokenized_text
    assert "\r\n" in result.tokenized_text  # line endings are kept
    assert result.status == "safe", result.reasons


def test_member_hash_line_alone_is_tokenized_or_unsafe():
    result = tokenize("Member #: TST-998877\n", "member-hash")
    assert_tokenized_or_unsafe(result, ["TST-998877"])
    assert "TST-998877" not in result.tokenized_text  # it is in fact tokenized
    assert result.status == "unsafe"  # ...and unsafe, because no patient name was found


@pytest.mark.parametrize("line, field", [
    ("Member No.: 4471920", "MEMBER_ID"),
    ("Member Number: 4471920", "MEMBER_ID"),
    ("Subscriber ID: 4471920", "MEMBER_ID"),
    ("ID #: 4471920", "MEMBER_ID"),
    ("Policy #: GOLD-4471920", "MEMBER_ID"),
    ("Policy number: 4471920", "MEMBER_ID"),
    ("Claim No: 4471920", "CLAIM_NUMBER"),
    ("Claim ID: 4471920", "CLAIM_NUMBER"),
    ("Claim reference: 4471920", "CLAIM_NUMBER"),
    ("Claim ref: 4471920", "CLAIM_NUMBER"),
    ("Date(s) of service: 2026-09-30", "DATE_OF_SERVICE"),
    ("Dates of service: 2026-09-30", "DATE_OF_SERVICE"),
    ("MRN: 4471920", "MRN"),
    ("Account #: 4471920", "ACCOUNT_NUMBER"),
    ("Patient account: 4471920", "ACCOUNT_NUMBER"),
    ("Insured: Ann Example", "PATIENT_NAME"),
    ("Subscriber: Ann Example", "PATIENT_NAME"),
    ("Member: Ann Example", "PATIENT_NAME"),
])
def test_label_synonyms(line, field):
    result = tokenize(f"Patient: Ann Example\n{line}\n", "synonyms")
    assert f": [{field}_1]" in result.tokenized_text, result.tokenized_text
    assert result.status == "safe", result.reasons


# ---- NEW-002: prose only, no labels ----------------------------------------

NEW_002_PHI = ["CLM-77120", "Riley", "Sample", "HB-4471920", "March 3, 1985",
               "10/02/2026", "555-201-7788", "88123045"]


def test_new002_prose_only_is_tokenized_or_unsafe():
    result = tokenize(read("NEW-002.txt"), "new-002")
    assert_tokenized_or_unsafe(result, NEW_002_PHI)
    # Without a labeled name line we can't find the name -> must be unsafe.
    assert result.status == "unsafe"
    assert any("patient name" in r for r in result.reasons)
    # Everything pattern-shaped was still replaced; amounts and reason codes kept.
    for value in ["CLM-77120", "HB-4471920", "March 3, 1985", "10/02/2026", "555-201-7788", "88123045"]:
        assert value not in result.tokenized_text
    assert "$1,250.00" in result.tokenized_text and "Reason code 197" in result.tokenized_text


# ---- the broad second pass catches what detection doesn't ------------------

@pytest.mark.parametrize("text", [
    "Ref TST-998 on file",               # letters + dash + 3 digits (detection needs 4)
    "Ticket #4521 attached",             # '#' + digits
    "Medical record no: AB12",           # unknown label with an identifier word
    "Provider account: Example Clinic",  # same, even when the value looks harmless
    "Case 30.09.2026 pending",           # an unusual date format: 8 digits
])
def test_broad_scan_flags(text):
    assert strict_residual_scan(text), text


@pytest.mark.parametrize("text", [
    "outside the 90-day filing limit",
    "Billed amount: $12,800.00",
    "Claim adjustment reason code: 16",
    "Reason codes CO-45 and PR-1 apply.",
    "Notice date: [DATE_1]",
    "Patient: [PATIENT_NAME_1]",
    "Th# cl@im w%s d3n... r3as0n c0d3 ###",   # DOC-011's garbled scan
])
def test_broad_scan_allows(text):
    assert strict_residual_scan(text) == [], text


def test_unknown_label_with_raw_value_makes_letter_unsafe():
    text = "Patient: Ann Example\nHealth plan ID number: Q7\nDenied.\n"
    result = tokenize(text, "unknown-label")
    assert result.status == "unsafe"
    assert any("identifier-like label" in r for r in result.reasons)
