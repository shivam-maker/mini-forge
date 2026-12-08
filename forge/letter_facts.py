"""
Facts read from a denial letter by CODE, never by the LLM.

The policy engine uses these numbers to decide what the agent may do
(e.g. no automatic appeal above $5,000). If the LLM supplied them, a letter
could talk the LLM into reporting a smaller amount. A regex can't be talked
into anything, and it returns None when it can't read the value, so the
policy fails closed.

Works on raw or tokenized text: the tokenizer leaves amounts and reason
codes untouched.
"""

import re

# "Billed amount: $1,850.00" -> group 1 = "1,850.00"
#   \d{1,3}(?:,\d{3})+   digits with thousands commas, e.g. 12,800
#   |\d+                 or plain digits, e.g. 12800
#   (?:\.\d{1,2})?       optional cents
# The whole line must match, so "$###" or "$1,2##" give no match.
BILLED_RE = re.compile(
    r"^[ \t]*Billed amount[ \t]*:[ \t]*\$[ \t]*(\d{1,3}(?:,\d{3})+|\d+)(\.\d{1,2})?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

# "Claim adjustment reason code: 16" (also accepts "CO-16" / "CO 16") -> "16"
CARC_RE = re.compile(
    r"^[ \t]*Claim adjustment reason code[ \t]*:[ \t]*(?:[A-Z]{2}[- ]?)?(\d{1,3})[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def _single_value(values):
    """Return the one value found, or None if there were zero or
    several DIFFERENT values (ambiguous -> don't guess)."""
    unique = set(values)
    return unique.pop() if len(unique) == 1 else None


def parse_billed_amount(text: str):
    """Return the billed amount as a float (e.g. 1850.0), or None if missing/unreadable."""
    amounts = [
        float(whole.replace(",", "") + (cents or ""))
        for whole, cents in BILLED_RE.findall(text)
    ]
    return _single_value(amounts)


def parse_carc(text: str):
    """Return the claim adjustment reason code as a string (e.g. "16"), or None."""
    return _single_value(CARC_RE.findall(text))
