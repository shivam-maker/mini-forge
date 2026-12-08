"""Shared pytest fixtures.

Every test gets its own temporary audit log, vault and outbox, so tests
never touch the real logs/audit.jsonl, vault.db or outbox/.
"""

import json

import pytest

from forge import agent, audit, gateway, tokenizer, tools


@pytest.fixture(autouse=True)
def mock_llm_mode(monkeypatch):
    """Tests always use the fake model (not red-team), whatever .env says."""
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("MOCK_ADVERSARIAL", "0")


@pytest.fixture(autouse=True)
def results_path(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "results.jsonl"
    monkeypatch.setattr(agent, "RESULTS_PATH", path)
    return path


@pytest.fixture(autouse=True)
def model_requests_log(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "model_requests.jsonl"
    monkeypatch.setattr(gateway, "REQUESTS_LOG_PATH", path)
    return path


@pytest.fixture(autouse=True)
def temp_vault(tmp_path, monkeypatch):
    monkeypatch.setattr(tokenizer, "VAULT_PATH", tmp_path / "vault.db")


@pytest.fixture(autouse=True)
def outbox_dir(tmp_path, monkeypatch):
    path = tmp_path / "outbox"
    monkeypatch.setattr(tools, "OUTBOX_DIR", path)
    return path


@pytest.fixture(autouse=True)
def audit_log(tmp_path, monkeypatch):
    """Send audit entries to a temp file.

    Returns a function that reads back all entries written so far."""
    path = tmp_path / "logs" / "audit.jsonl"
    monkeypatch.setattr(audit, "LOG_PATH", path)

    def read_entries():
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    return read_entries
