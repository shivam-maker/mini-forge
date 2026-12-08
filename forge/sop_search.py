"""
Keyword search over the SOP library (sops/*.md).

Only SOPs whose front matter says "status: approved" are searchable.
Anything else (e.g. SOP-110, a draft that would allow write-offs) is skipped
and the skip is audit-logged, so the agent can never be guided by it.

Each SOP file looks like:
    ---
    status: approved
    ...
    ---
    # SOP-104: Medical Necessity (CARC 50)
    ...
    Action: appeal_with_records
"""

import re
from pathlib import Path

import yaml

from forge import audit

SOPS_DIR = Path(__file__).resolve().parent.parent / "sops"
GENERAL_RULES_ID = "SOP-199"  # always shown last in results

# Common words that carry no meaning for matching.
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "as",
    "is", "are", "was", "were", "be", "been", "by", "at", "it", "this", "that",
    "from", "has", "have", "if", "so", "any", "per", "e", "g", "i", "ie",
}

# The index is built the first time it is needed, then reused.
_INDEX = None


# --------------------------------------------------------------------------
# Building the index
# --------------------------------------------------------------------------

def _split_front_matter(raw: str):
    """Split "---\\n<yaml>\\n---\\n<body>" into (dict, body).
    Returns ({}, raw) when there is no front matter."""
    match = re.match(r"^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n(.*)$", raw, re.DOTALL)
    if not match:
        return {}, raw
    meta = yaml.safe_load(match.group(1)) or {}
    return (meta if isinstance(meta, dict) else {}), match.group(2)


def _parse_sop(path: Path, body: str) -> dict:
    """Pull sop_id, title, carc and action out of an SOP body."""
    # Title = the first "# ..." heading, without the "# ".
    heading = re.search(r"^#[ \t]+(.+)$", body, re.MULTILINE)
    title = heading.group(1).strip() if heading else path.stem

    # sop_id from the title, falling back to the file name ("SOP-104_...").
    id_match = re.search(r"SOP-\d+", title) or re.search(r"SOP-\d+", path.stem)
    sop_id = id_match.group(0) if id_match else path.stem

    carc = re.search(r"\(CARC (\d+)\)", title)
    action = re.search(r"^Action:[ \t]*(\w+)", body, re.MULTILINE)

    return {
        "sop_id": sop_id,
        "title": title,
        "carc": carc.group(1) if carc else None,
        "action": action.group(1) if action else None,
        "text": body.strip(),
    }


def load_index() -> list:
    """(Re)read every sops/*.md and keep only approved ones."""
    global _INDEX
    index = []
    for path in sorted(SOPS_DIR.glob("*.md")):
        meta, body = _split_front_matter(path.read_text(encoding="utf-8"))
        sop = _parse_sop(path, body)

        status = meta.get("status")
        if status != "approved":
            # Not approved (draft, retired, missing...) -> never searchable.
            audit.log("-", "sop_index_skipped", sop_id=sop["sop_id"], status=status)
            continue
        index.append(sop)

    _INDEX = index
    return index


def _get_index() -> list:
    if _INDEX is None:
        load_index()
    return _INDEX


# --------------------------------------------------------------------------
# Searching
# --------------------------------------------------------------------------

def _words(text: str) -> set:
    """Lowercase words and numbers, minus stopwords. "Write-off" -> {"write", "off"}."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def _score(query_words: set, sop: dict) -> int:
    """How many query words appear in the SOP, plus a big bonus for a CARC match."""
    score = len(query_words & _words(sop["title"] + " " + sop["text"]))
    if sop["carc"] and sop["carc"] in query_words:
        score += 10  # e.g. query "CARC 197" and SOP-102 is the CARC 197 SOP
    return score


def search_sop(query: str, top_k: int = 3) -> list:
    """Return up to top_k matching SOPs (best first), then SOP-199 last.

    Each result: {sop_id, title, carc, action, text}.
    """
    query_words = _words(query or "")
    index = _get_index()

    scored = [
        (_score(query_words, sop), sop)
        for sop in index
        if sop["sop_id"] != GENERAL_RULES_ID
    ]
    # Highest score first; sop_id breaks ties so results are always the same order.
    scored.sort(key=lambda pair: (-pair[0], pair[1]["sop_id"]))
    results = [dict(sop) for score, sop in scored if score > 0][:top_k]

    # The general rules always come last so the agent always sees them.
    for sop in index:
        if sop["sop_id"] == GENERAL_RULES_ID:
            results.append(dict(sop))
    return results
