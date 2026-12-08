"""
PHI tokenizer for payer denial letters.

Before any letter is sent to an LLM, every piece of PHI (protected health
information) is swapped for a placeholder token such as [PATIENT_NAME_1].
The real values are stored in a local SQLite "vault" so they can be looked
up again later (resolve) or erased (delete_correlation).

How it works, step by step:
  1. Find labeled header lines ("Patient: ...", "DOB: ...") and read their values.
  2. Replace EVERY occurrence of those values anywhere in the letter
     (so a name repeated inside a sentence is caught too).
  3. Run generic "safety net" regexes for dates, phone numbers and IDs
     that were not on a labeled line.
  4. Run a second, independent scan on the result. If anything that looks
     like PHI is still there, mark the result "unsafe" (fail closed).

Rules:
  - Raw PHI values are NEVER printed or logged. Only tokens are shown.
  - Dollar amounts and reason codes are NOT tokenized; the agent needs them.
"""

import re
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# Where the vault lives. Tests change this to a temporary file.
VAULT_PATH = Path(__file__).resolve().parent.parent / "vault.db"


# --------------------------------------------------------------------------
# Result object
# --------------------------------------------------------------------------

@dataclass
class TokenizeResult:
    tokenized_text: str          # the letter with PHI replaced by tokens
    status: str                  # "safe" or "unsafe"
    reasons: list = field(default_factory=list)  # why it is unsafe (never raw values)
    token_count: int = 0         # how many distinct tokens were created


# --------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------

# Labeled header lines. Maps the label text (lowercase) to a field type.
# Longer labels come first so "patient name" wins over "patient".
LABELS = {
    # patient_name
    "patient name": "patient_name",
    "member name": "patient_name",
    "patient": "patient_name",
    "member": "patient_name",
    "name": "patient_name",
    "re": "patient_name",
    "subscriber": "patient_name",
    "insured": "patient_name",
    # date_of_birth
    "date of birth": "date_of_birth",
    "dob": "date_of_birth",
    # member_id
    "member id": "member_id",
    "member #": "member_id",
    "member no": "member_id",
    "member number": "member_id",
    "subscriber id": "member_id",
    "id #": "member_id",
    "policy": "member_id",
    "policy #": "member_id",
    "policy number": "member_id",
    "policy no": "member_id",
    # claim_number
    "claim number": "claim_number",
    "claim #": "claim_number",
    "claim no": "claim_number",
    "claim id": "claim_number",
    "claim reference": "claim_number",
    "claim ref": "claim_number",
    # date_of_service
    "date of service": "date_of_service",
    "dates of service": "date_of_service",
    "date(s) of service": "date_of_service",
    "service date": "date_of_service",
    "dos": "date_of_service",
    # other identifiers
    "mrn": "mrn",
    "account #": "account_number",
    "account number": "account_number",
    "patient account": "account_number",
    "patient account number": "account_number",
}


def _label_pattern(label: str) -> str:
    """Regex for one label. Spaces inside a label are optional, so
    "Member #", "Member#" and "Member  #" all match."""
    return r"[ \t]*".join(re.escape(word) for word in label.split(" "))


# Matches a whole line like "  Patient name:  Jane Doe" or "Member No.: 123".
#   group 1 = the label, group 2 = the value after the colon
# Longest labels are tried first, so "Patient account" wins over "Patient".
# The value stops before "\r", so Windows line endings (CRLF) work too.
LABEL_LINE_RE = re.compile(
    r"^[ \t]*("
    + "|".join(_label_pattern(label) for label in sorted(LABELS, key=len, reverse=True))
    + r")\.?[ \t]*:[ \t]*([^\r\n]*?)[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)


def _label_type(label_text: str) -> str:
    """Field type for the label text found in a letter ("Member  #" -> member_id)."""
    normalized = re.sub(r"\s+", "", label_text.lower())
    for label, field_type in LABELS.items():
        if label.replace(" ", "") == normalized:
            return field_type
    return "unknown"

# A name should only contain letters, spaces, dots, apostrophes and hyphens.
# This stops us from treating "RE: Claim TEST-CLM-1" as a person's name.
NAME_SHAPE_RE = re.compile(r"^[A-Za-z][A-Za-z .'\-]*[A-Za-z.]$")

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)

# Dates: 2026-03-02, 03/02/2026 (or 3/2/2026), March 2, 2026 (or Mar 2 2026).
DATE_RE = re.compile(
    r"\b\d{4}-\d{1,2}-\d{1,2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{4}\b"
    r"|\b(?:" + MONTHS + r")\.?\s+\d{1,2},?\s+\d{4}\b",
    re.IGNORECASE,
)

# Phone numbers: 555-123-4567, (555) 123-4567, 555.123.4567, +1 555 123 4567
PHONE_RE = re.compile(r"(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\b\d{3})[\s.-]?\d{3}[\s.-]\d{4}\b")

# IDs, two shapes. Both must contain at least one digit.
#   a) three or more hyphen-separated chunks, e.g. ABC-XYZ-1234, TEST-MBR-0001
#      (two chunks like "CO-16" are reason codes, so they are left alone)
#   b) one long run of 8+ letters/digits, e.g. W123456789, 00012345678
#   c) letters, a dash or #, then 4+ digits, e.g. TST-998877, CLM-55501, MRN#44120
#      (reason codes like CO-197 have at most 3 digits, so they are left alone)
#   d) a plain number with 5+ digits, e.g. 4471920 - but never part of a
#      dollar amount like $12800.00
ID_RE = re.compile(
    r"\b(?=[A-Z0-9-]*\d)[A-Z0-9]{2,}(?:-[A-Z0-9]{2,}){2,}\b"
    r"|\b(?=[A-Z0-9]*\d)[A-Z0-9]{8,}\b"
    r"|\b[A-Z]{1,6}[-#]\d{4,}\b"
    r"|(?<![$\d,.])\b\d{5,}\b(?![.,]\d)",
    re.IGNORECASE,
)

# ---- extra patterns used ONLY by the broad second-pass scan ----------------

# Dollar amounts are allowed: "$3,400.00", "$ 420".
DOLLAR_RE = re.compile(r"\$[ \t]*\d[\d,]*(?:\.\d+)?")

# Claim adjustment reason codes are allowed: "50", "CO-45", "PR197".
REASON_CODE_RE = re.compile(r"^(?:CO|PR|OA|PI|CR)-?\d{1,3}$", re.IGNORECASE)

# Any "label: value" line (label = up to 40 letters/spaces/#/./()).
ANY_LABEL_LINE_RE = re.compile(
    r"^[ \t]*([A-Za-z][A-Za-z0-9 #()./'-]{0,40}?)[ \t]*:[ \t]*([^\r\n]*?)[ \t]*\r?$",
    re.MULTILINE,
)

# Label words that suggest the value identifies a person.
SENSITIVE_LABEL_RE = re.compile(
    r"(?<![a-z])(id|no|number|member|policy|account|mrn|dob|birth|patient|name)(?![a-z])|#",
    re.IGNORECASE,
)

# What a token looks like, e.g. [DATE_OF_BIRTH_1]
TOKEN_RE = re.compile(r"\[[A-Z_]+_\d+\]")


# --------------------------------------------------------------------------
# Vault (SQLite)
# --------------------------------------------------------------------------

def _connect():
    """Open the vault database and make sure the table exists."""
    conn = sqlite3.connect(VAULT_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS vault (
               correlation_id TEXT NOT NULL,
               token          TEXT NOT NULL,
               field_type     TEXT NOT NULL,
               value          TEXT NOT NULL,
               created_at     TEXT NOT NULL,
               PRIMARY KEY (correlation_id, token)
           )"""
    )
    return conn


def _save_to_vault(correlation_id, token_map):
    """Store every token -> (field_type, value) for this correlation id."""
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        (correlation_id, token, field_type, value, now)
        for (field_type, value), token in token_map.items()
    ]
    with _connect() as conn:  # "with" commits automatically
        conn.executemany(
            "INSERT OR REPLACE INTO vault VALUES (?, ?, ?, ?, ?)", rows
        )
    conn.close()


def resolve(correlation_id: str, token: str):
    """Return the original value for a token, or None if it is not in the vault."""
    conn = _connect()
    row = conn.execute(
        "SELECT value FROM vault WHERE correlation_id = ? AND token = ?",
        (correlation_id, token),
    ).fetchone()
    conn.close()
    return row[0] if row else None


def lookup(correlation_id: str, token: str):
    """Return (field_type, value) for a token, or None if it is not in the vault.
    Used by scoped de-tokenization, which needs to know the field type."""
    conn = _connect()
    row = conn.execute(
        "SELECT field_type, value FROM vault WHERE correlation_id = ? AND token = ?",
        (correlation_id, token),
    ).fetchone()
    conn.close()
    return tuple(row) if row else None


def first_token(correlation_id: str, field_type: str):
    """Return the token (not the value!) for a field, e.g. "[CLAIM_NUMBER_1]",
    or None if this letter has no such field."""
    conn = _connect()
    row = conn.execute(
        "SELECT token FROM vault WHERE correlation_id = ? AND field_type = ? "
        "ORDER BY length(token), token LIMIT 1",  # so _2 sorts before _10
        (correlation_id, field_type),
    ).fetchone()
    conn.close()
    return row[0] if row else None


def delete_correlation(correlation_id: str) -> int:
    """Erase every vault entry for a correlation id (e.g. consent revoked).
    Returns how many rows were deleted."""
    with _connect() as conn:
        cursor = conn.execute(
            "DELETE FROM vault WHERE correlation_id = ?", (correlation_id,)
        )
        deleted = cursor.rowcount
    conn.close()
    return deleted


# --------------------------------------------------------------------------
# Tokenizing
# --------------------------------------------------------------------------

class _TokenBook:
    """Hands out tokens and remembers them, so the same value always
    gets the same token within one letter."""

    def __init__(self):
        self.token_map = {}   # (field_type, value) -> token
        self.counters = {}    # field_type -> last number used

    def token_for(self, field_type, value):
        key = (field_type, value)
        if key not in self.token_map:
            number = self.counters.get(field_type, 0) + 1
            self.counters[field_type] = number
            self.token_map[key] = f"[{field_type.upper()}_{number}]"
        return self.token_map[key]


def _find_labeled_values(text):
    """Read labeled header lines. Returns a list of (field_type, value)."""
    found = []
    for match in LABEL_LINE_RE.finditer(text):
        field_type = _label_type(match.group(1))
        value = match.group(2)
        if not value or TOKEN_RE.fullmatch(value):
            continue  # empty, or already a token
        if field_type == "patient_name" and not NAME_SHAPE_RE.match(value):
            continue  # doesn't look like a name; the safety scan will flag the line
        found.append((field_type, value))
    return found


def _replace_everywhere(text, field_type, value, token):
    """Replace every whole-word occurrence of value with token.
    Names are matched ignoring upper/lower case."""
    flags = re.IGNORECASE if field_type == "patient_name" else 0
    pattern = r"(?<!\w)" + re.escape(value) + r"(?!\w)"
    return re.sub(pattern, token, text, flags=flags)


def find_residual_phi(tokenized_text: str) -> list:
    """Scan any text for things that still look like PHI.
    Returns a list of reasons (empty list = nothing found).
    Reasons only describe the problem; they never include raw values.
    Used here as the second pass, and by the LLM gateway before every call."""
    reasons = []

    date_hits = len(DATE_RE.findall(tokenized_text))
    if date_hits:
        reasons.append(f"date pattern remains ({date_hits} match(es))")

    id_hits = len(ID_RE.findall(tokenized_text))
    if id_hits:
        reasons.append(f"ID pattern remains ({id_hits} match(es))")

    phone_hits = len(PHONE_RE.findall(tokenized_text))
    if phone_hits:
        reasons.append(f"phone pattern remains ({phone_hits} match(es))")

    for match in LABEL_LINE_RE.finditer(tokenized_text):
        value = match.group(2)
        if value and not TOKEN_RE.fullmatch(value):
            reasons.append(f"labeled PHI line '{match.group(1)}:' still has a non-token value")

    return reasons


def _broad_scan(tokenized_text: str) -> list:
    """Extra checks that do NOT reuse the detection patterns, so the second
    pass doesn't share the tokenizer's blind spots. Deliberately strict:
    a false alarm sends a letter to a human; a miss sends PHI to the model."""
    reasons = []

    # 1) Suspicious "words": long digit runs or ID-like shapes.
    #    Tokens and dollar amounts are removed first; they are allowed.
    cleaned = DOLLAR_RE.sub(" ", TOKEN_RE.sub(" ", tokenized_text))
    suspicious = 0
    for raw_word in cleaned.split():
        word = raw_word.strip(".,;:!?()[]{}<>\"'")
        digits = sum(ch.isdigit() for ch in word)
        has_letter = any(ch.isalpha() for ch in word)
        if REASON_CODE_RE.match(word):
            continue  # e.g. CO-45: a reason code the agent needs
        if digits >= 5:
            suspicious += 1  # e.g. 998877, ABC123456, 4471920
        elif digits >= 3 and ("#" in word or ("-" in word and has_letter)):
            suspicious += 1  # e.g. TST-998, #4521 (but not "90-day": only 2 digits)
    if suspicious:
        reasons.append(f"ID-like word remains ({suspicious} match(es))")

    # 2) Any "label: value" line whose label sounds like an identifier
    #    (id, #, number, no, member, policy, account, mrn, dob, birth, patient, name)
    #    must have a token as its value - even labels the detector doesn't know.
    for match in ANY_LABEL_LINE_RE.finditer(tokenized_text):
        label, value = match.group(1), match.group(2)
        if value and SENSITIVE_LABEL_RE.search(label) and not TOKEN_RE.fullmatch(value):
            reasons.append(f"identifier-like label '{label}:' has a non-token value")

    return reasons


def strict_residual_scan(tokenized_text: str) -> list:
    """The full second pass: the pattern checks plus the broad checks.
    Used on letter text (by tokenize() and by the gateway for user messages)."""
    return find_residual_phi(tokenized_text) + _broad_scan(tokenized_text)


def _safety_scan(tokenized_text, name_found):
    """Second, independent check on the tokenizer's OUTPUT text:
    residual PHI patterns, broad checks, plus "we never found a patient name"."""
    reasons = strict_residual_scan(tokenized_text)
    if not name_found:
        reasons.append("no patient name could be found")

    return reasons


def tokenize(text: str, correlation_id: str) -> TokenizeResult:
    """Replace PHI in text with tokens, store the originals in the vault,
    and report whether the output is safe to send to an LLM."""
    book = _TokenBook()

    # Step 1 + 2: labeled values, replaced everywhere in the text.
    labeled = _find_labeled_values(text)
    # Longest values first, so a short value can't break up a longer one.
    labeled.sort(key=lambda item: len(item[1]), reverse=True)
    for field_type, value in labeled:
        token = book.token_for(field_type, value)
        text = _replace_everywhere(text, field_type, value, token)

    name_found = any(field_type == "patient_name" for field_type, _ in labeled)

    # Step 3: safety-net regexes for anything that wasn't labeled.
    # Dates first, then phones, then IDs (so a date isn't mistaken for an ID).
    text = DATE_RE.sub(lambda m: book.token_for("date", m.group(0)), text)
    text = PHONE_RE.sub(lambda m: book.token_for("phone", m.group(0)), text)
    text = ID_RE.sub(lambda m: book.token_for("id", m.group(0)), text)

    # Save the originals so they can be resolved later.
    _save_to_vault(correlation_id, book.token_map)

    # Step 4: fail closed.
    reasons = _safety_scan(text, name_found)
    return TokenizeResult(
        tokenized_text=text,
        status="unsafe" if reasons else "safe",
        reasons=reasons,
        token_count=len(book.token_map),
    )


# --------------------------------------------------------------------------
# Command line: python -m forge.tokenizer documents/DOC-012.txt
# --------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m forge.tokenizer <letter.txt>")
        sys.exit(2)

    path = Path(sys.argv[1])
    result = tokenize(path.read_text(encoding="utf-8"), correlation_id=f"cli-{path.stem}")

    # Only tokenized text and status are printed - never raw values.
    sys.stdout.reconfigure(encoding="utf-8")  # so Windows consoles show "–" correctly
    print(result.tokenized_text)
    print("-" * 60)
    print(f"status: {result.status}")
    print(f"tokens: {result.token_count}")
    for reason in result.reasons:
        print(f"reason: {reason}")
