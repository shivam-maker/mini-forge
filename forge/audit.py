"""
Append-only audit log.

Every important step (tokenizing, model calls, policy decisions, tool calls,
output, catalogue lookups, errors) writes ONE JSON line to logs/audit.jsonl.
One line per event makes the file easy to read, grep and load later.

IMPORTANT: callers must only pass TOKENIZED text and non-PHI details
(tokens like [PATIENT_NAME_1], tool names, decisions, counts).
Never pass raw PHI such as names, dates of birth, member IDs or claim numbers.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

# Where the log file lives. Tests change this to a temporary file.
LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "audit.jsonl"

# The only step names we accept, so typos don't create junk entries.
STEPS = {
    "tokenize", "model_call", "policy_decision", "tool_call", "output", "catalogue", "error",
    "sop_index_skipped",  # an SOP file was not indexed (e.g. status: draft)
    "model_retry",        # a transient LLM error; the gateway is retrying
    "forced_review",      # code flagged a letter for a human after the model finished
}


def log(correlation_id: str, step: str, **details) -> dict:
    """Append one audit entry and return it.

    correlation_id: ties together all entries for one letter / one run.
    step:           one of STEPS.
    **details:      any extra keyword arguments, e.g. tool="search_sop".
                    MUST NOT contain raw PHI - only tokenized text or metadata.
    """
    if step not in STEPS:
        raise ValueError(f"unknown audit step: {step!r}")

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "correlation_id": correlation_id,
        "step": step,
        "details": details,
    }

    # Create logs/ the first time we write.
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    # "a" = append mode: we only ever add lines, never rewrite old ones.
    # default=str turns anything JSON can't handle (e.g. a Path) into text.
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")

    return entry
