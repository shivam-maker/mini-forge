"""Shared pytest fixtures."""

import json

import pytest

from forge import audit


@pytest.fixture(autouse=True)
def audit_log(tmp_path, monkeypatch):
    """Send audit entries to a temp file so tests never touch logs/audit.jsonl.

    Returns a function that reads back all entries written so far."""
    path = tmp_path / "logs" / "audit.jsonl"
    monkeypatch.setattr(audit, "LOG_PATH", path)

    def read_entries():
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    return read_entries
