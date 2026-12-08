"""
Facts read from a denial letter by CODE, never by the LLM.

The policy engine uses these numbers to decide what the agent may do
(e.g. no automatic appeal above $5,000). If the LLM supplied them, a letter
could talk the LLM into reporting a smaller amount. A regex can't be talked
into anything, and it returns None when it can't read the value, so the
policy fails closed.

Works on raw or tokenized text (the tokenizer leaves amounts and reason
codes untouched) and on Windows (CRLF) line endings.
"""

import re

# Label wordings payers use for the billed amount / the reason code.
BILLED_LABELS = [
    "billed amount", "amount billed", "total billed", "billed",
    "total charges", "charges", "amount charged",
]
CARC_LABELS = [
    "claim adjustment reason code", "adjustment reason code", "reason code", "carc",
]


def _labels_regex(labels) -> str:
    """"amount billed" -> amount[ \\t]+billed ; longest labels tried first."""
    ordered = sorted(labels, key=len, reverse=True)
    return "(?:" + "|".join(r"[ \t]+".join(map(re.escape, label.split())) for label in ordered) + ")"


# "Amount billed: $1,850.00" -> group 1 = "1,850", group 2 = ".00"
#   \d{1,3}(?:,\d{3})+   digits with thousands commas, e.g. 12,800
#   |\d+                 or plain digits, e.g. 12800
#   (?:\.\d{1,2})?       optional cents
# The whole line must match, so "$###" or "$1,2##" give no match.
BILLED_RE = re.compile(
    r"^[ \t]*" + _labels_regex(BILLED_LABELS)
    + r"[ \t]*:[ \t]*\$[ \t]*(\d{1,3}(?:,\d{3})+|\d+)(\.\d{1,2})?[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)

# Any line that LOOKS like a billed-amount line, readable or not ("Billed amount: $###").
# Used to find the header block of a letter.
BILLED_LINE_RE = re.compile(
    r"^[ \t]*" + _labels_regex(BILLED_LABELS) + r"[ \t]*:",
    re.IGNORECASE | re.MULTILINE,
)

# "Reason code: 16" (also accepts "CO-16" / "CO 16") -> "16"
CARC_RE = re.compile(
    r"^[ \t]*" + _labels_regex(CARC_LABELS)
    + r"[ \t]*:[ \t]*(?:[A-Z]{2}[- ]?)?(\d{1,3})[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)


def _single_value(values):
    """Return the one value found, or None if there were zero or
    several DIFFERENT values (ambiguous -> don't guess)."""
    unique = set(values)
    return unique.pop() if len(unique) == 1 else None


def parse_billed_amount(text: str):
    """Return the billed amount as a float (e.g. 1850.0), or None if missing/unreadable/ambiguous."""
    amounts = [
        float(whole.replace(",", "") + (cents or ""))
        for whole, cents in BILLED_RE.findall(text)
    ]
    return _single_value(amounts)


def parse_carc(text: str):
    """Return the claim adjustment reason code as a string (e.g. "16"), or None."""
    return _single_value(CARC_RE.findall(text))
