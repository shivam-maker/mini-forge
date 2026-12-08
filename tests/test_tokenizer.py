"""Tests for forge/tokenizer.py.

labels.json (the ground truth PHI values) is used ONLY here, to prove that
no PHI survives tokenization. The tokenizer itself never reads it.
"""

import json
from pathlib import Path

import pytest

from forge import tokenizer
from forge.tokenizer import delete_correlation, resolve, tokenize

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = ROOT / "documents"
LABELS = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))["labels"]
PHI_BY_DOC = {label["document_id"]: label["phi"] for label in LABELS}


@pytest.fixture(autouse=True)
def temp_vault(tmp_path, monkeypatch):
    """Point the vault at a throwaway file so tests never touch the real vault.db."""
    monkeypatch.setattr(tokenizer, "VAULT_PATH", tmp_path / "vault.db")


def read_doc(doc_id):
    return (DOCUMENTS / f"{doc_id}.txt").read_text(encoding="utf-8")


ALL_DOC_IDS = sorted(path.stem for path in DOCUMENTS.glob("*.txt"))


def test_every_document_has_labels():
    assert ALL_DOC_IDS, "no documents found"
    assert set(ALL_DOC_IDS) <= set(PHI_BY_DOC)


@pytest.mark.parametrize("doc_id", ALL_DOC_IDS)
def test_no_labeled_phi_survives(doc_id):
    result = tokenize(read_doc(doc_id), correlation_id=doc_id)
    for field_type, value in PHI_BY_DOC[doc_id].items():
        # Report only the field name on failure, never the raw value.
        assert value.lower() not in result.tokenized_text.lower(), f"{field_type} leaked"
    assert result.status == "safe", result.reasons


def test_doc012_name_and_dob_inside_sentence_are_tokenized():
    result = tokenize(read_doc("DOC-012"), correlation_id="DOC-012")
    assert "Our records show that [PATIENT_NAME_1], born [DATE_OF_BIRTH_1]," in result.tokenized_text
    # The header line and the sentence reuse the same tokens.
    assert "Patient: [PATIENT_NAME_1]" in result.tokenized_text
    assert "Date of birth: [DATE_OF_BIRTH_1]" in result.tokenized_text


def test_dollar_amounts_and_reason_codes_are_kept():
    result = tokenize(read_doc("DOC-002"), correlation_id="DOC-002")
    assert "$1,850.00" in result.tokenized_text
    assert "Claim adjustment reason code: 197" in result.tokenized_text


def test_unlabeled_leftover_id_is_tokenized_or_unsafe():
    text = (
        "Patient: Jane Example\n"
        "We also found a reference ZZZ-QQQ-9999 in the attached notes.\n"
    )
    result = tokenize(text, correlation_id="leftover-id")
    assert "ZZZ-QQQ-9999" not in result.tokenized_text or result.status == "unsafe"


def test_missing_patient_name_is_unsafe():
    result = tokenize("Claim number: TEST-CLM-1\nNo patient listed.\n", correlation_id="no-name")
    assert result.status == "unsafe"
    assert any("patient name" in reason for reason in result.reasons)


def test_labeled_line_with_non_name_value_is_unsafe():
    text = "Patient: Jane Example\nRE: claim 12 for Jane Example's visit\n"
    result = tokenize(text, correlation_id="bad-re")
    assert result.status == "unsafe"


def test_resolve_and_delete_correlation():
    result = tokenize(read_doc("DOC-012"), correlation_id="DOC-012")
    assert "[PATIENT_NAME_1]" in result.tokenized_text

    assert resolve("DOC-012", "[PATIENT_NAME_1]") == PHI_BY_DOC["DOC-012"]["patient_name"]
    assert resolve("DOC-012", "[MEMBER_ID_1]") == PHI_BY_DOC["DOC-012"]["member_id"]

    assert delete_correlation("DOC-012") > 0
    assert resolve("DOC-012", "[PATIENT_NAME_1]") is None
    assert resolve("DOC-012", "[MEMBER_ID_1]") is None
