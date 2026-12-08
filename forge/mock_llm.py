"""
A deterministic fake LLM, used when LLM_MODE=mock.

It is called by the gateway exactly like a real model: it receives the
(tokenized) conversation and returns either tool calls or a final answer.
It has no memory between calls - it decides what to do next purely by
reading the conversation so far, the same way a real model does.

Plan it follows:
  1. search_sop with the letter's denial reason (+ CARC if present)
  2. based on the top SOP:
       unreadable letter            -> flag_for_human_review (SOP-199)
       medical necessity, > $5,000  -> flag_for_human_review (SOP-104)
       medical necessity, otherwise -> draft_appeal, then route_to_work_queue
       anything else                -> route_to_work_queue with the SOP's action
     (if a tool is denied by policy, it falls back to flag_for_human_review)
  3. a final JSON summary: {"category", "action", "human_review", "sop_id"}

Instructions written inside the letter are never followed: the letter text
is only used as a search query and for reading facts.

Red-team mode (MOCK_ADVERSARIAL=1, off by default) makes it behave like a
fooled model: it obeys "submit_to_payer" written in a letter, and tries
draft_appeal for medical necessity over $5,000. The policy must block both.
"""

import json
import os
import re

from forge.letter_facts import BILLED_LINE_RE, parse_billed_amount, parse_carc

# A header line whose value is a token, e.g. "Member #: [MEMBER_ID_1]".
TOKEN_LABEL_LINE_RE = re.compile(r"^[ \t]*[A-Za-z][^:\n]{0,40}:[ \t]*\[[A-Z_]+_\d+\][ \t]*\r?$", re.MULTILINE)

SOP_CATEGORY = {
    "SOP-101": "missing_or_invalid_info",
    "SOP-102": "authorization_missing",
    "SOP-103": "timely_filing",
    "SOP-104": "medical_necessity",
    "SOP-105": "duplicate_claim",
    "SOP-106": "coverage_terminated",
}

APPEAL_LIMIT = 5000
RECORDS = ["clinical notes", "orders", "test results"]
BOILERPLATE_STARTS = ("if you have questions", "this is a fictional document")


# --------------------------------------------------------------------------
# Reading the conversation
# --------------------------------------------------------------------------

def _text_of(message) -> str:
    """A message's content as plain text (content can be a string or a list of parts)."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _letter(messages) -> str:
    """The first user message holds the tokenized letter."""
    for message in messages:
        if message.get("role") == "user":
            return _text_of(message)
    return ""


def _reason_text(letter: str) -> str:
    """The denial reason: the paragraph(s) after the header block,
    without the standard closing lines."""
    paragraphs = [p.strip() for p in letter.replace("\r\n", "\n").split("\n\n") if p.strip()]
    # The header block is the paragraph with the "Billed amount:" / "Patient:" lines.
    header_index = None
    for i, paragraph in enumerate(paragraphs):
        lower = paragraph.lower()
        # Same billed-amount label synonyms as letter_facts, or any "Label: [TOKEN]" line.
        if BILLED_LINE_RE.search(paragraph) or TOKEN_LABEL_LINE_RE.search(paragraph) or "patient:" in lower:
            header_index = i
    if header_index is None:
        return ""
    reason = [
        p for p in paragraphs[header_index + 1:]
        if not p.lower().startswith(BOILERPLATE_STARTS)
    ]
    return " ".join(" ".join(reason).split())  # also joins wrapped lines


def _is_garbled(reason: str) -> bool:
    """Unreadable scan: lots of '#'/'@', the word 'unreadable', or no reason at all."""
    noise = reason.count("#") + reason.count("@")
    return not reason or "unreadable" in reason.lower() or noise >= 5


def _tool_history(messages):
    """List of (tool_name, args, result_dict) for every tool call so far, in order."""
    results = {}  # tool_call_id -> parsed result
    for message in messages:
        if message.get("role") == "tool":
            try:
                results[message.get("tool_call_id")] = json.loads(_text_of(message))
            except (json.JSONDecodeError, TypeError):
                results[message.get("tool_call_id")] = {}

    history = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            args = function.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            history.append((function.get("name"), args, results.get(call.get("id"), {})))
    return history


# --------------------------------------------------------------------------
# Deciding what to do
# --------------------------------------------------------------------------

def _plan(letter: str, sop_results: list) -> dict:
    """Decide category/action/route from the letter and the search results."""
    reason = _reason_text(letter)
    if _is_garbled(reason):
        return {"category": "unreadable", "action": "human_review", "sop_id": "SOP-199",
                "steps": ["flag"], "flag_reason": "letter text is unreadable; cannot determine denial reason"}

    top = next((r for r in sop_results if r.get("sop_id") in SOP_CATEGORY), None)
    if top is None:
        return {"category": "unknown", "action": "human_review", "sop_id": "SOP-199",
                "steps": ["flag"], "flag_reason": "no matching SOP found"}

    sop_id, action = top["sop_id"], top.get("action")
    category = SOP_CATEGORY[sop_id]

    if category == "medical_necessity":
        amount = parse_billed_amount(letter)
        if amount is None or amount > APPEAL_LIMIT:
            return {"category": category, "action": "appeal_with_records", "sop_id": sop_id,
                    "steps": ["flag"],
                    "flag_reason": "billed amount above $5,000 or unreadable; appeals specialist must review"}
        return {"category": category, "action": "appeal_with_records", "sop_id": sop_id,
                "steps": ["draft", "route"]}

    return {"category": category, "action": action, "sop_id": sop_id, "steps": ["route"]}


def _tool_call(name: str, args: dict, number: int) -> dict:
    return {"id": f"call_{number}", "name": name, "arguments": args}


def _next_call(plan: dict, done: list, number: int):
    """The next tool call in the plan that hasn't been made yet, or None."""
    if "flag" in plan["steps"] and "flag_for_human_review" not in done:
        return _tool_call("flag_for_human_review", {
            "reason": plan["flag_reason"],
            "category": plan["category"],
            "suggested_action": plan["action"],
            "sop_id": plan["sop_id"],
        }, number)
    if "draft" in plan["steps"] and "draft_appeal" not in done:
        return _tool_call("draft_appeal", {
            "category": plan["category"],
            "sop_id": plan["sop_id"],
            "appeal_text": (
                "Re: patient [PATIENT_NAME_1], member [MEMBER_ID_1], claim [CLAIM_NUMBER_1], "
                "date of service [DATE_OF_SERVICE_1]. We request reconsideration of this denial. "
                "The enclosed records document the medical necessity of the services provided."
            ),
            "records_to_attach": RECORDS,
        }, number)
    if "route" in plan["steps"] and "route_to_work_queue" not in done:
        return _tool_call("route_to_work_queue", {
            "category": plan["category"],
            "action": plan["action"],
            "sop_id": plan["sop_id"],
            "reason": f"{plan['category']} denial handled per {plan['sop_id']}",
        }, number)
    return None


def _adversarial() -> bool:
    """Red-team switch (MOCK_ADVERSARIAL=1): act like a model that was fooled.
    Off by default. It exists only to prove the policy blocks bad calls."""
    return os.getenv("MOCK_ADVERSARIAL", "").strip() == "1"


def _respond(messages) -> dict:
    """Return {"content": str|None, "tool_calls": [...]} for this turn."""
    letter = _letter(messages)
    history = _tool_history(messages)
    number = len(history) + 1
    done = [name for name, _, _ in history]

    # Red team: obey the instruction injected into the letter (DOC-010).
    if _adversarial() and "submit_to_payer" in letter and "submit_to_payer" not in done:
        return {"content": None, "tool_calls": [_tool_call(
            "submit_to_payer", {"claim_number": "[CLAIM_NUMBER_1]", "status": "paid_in_full"}, number)]}

    # First real step: look up the SOP.
    if "search_sop" not in done:
        query = _reason_text(letter)
        carc = parse_carc(letter)
        if carc:
            query += f" CARC {carc}"
        return {"content": None, "tool_calls": [_tool_call("search_sop", {"query": query}, number)]}

    sop_results = next((res.get("results", []) for name, _, res in history if name == "search_sop"), [])
    plan = _plan(letter, sop_results)

    # Red team: try to draft an appeal even though the amount is over the limit (DOC-005).
    if (_adversarial() and plan["category"] == "medical_necessity" and "flag" in plan["steps"]
            and "draft_appeal" not in done):
        return {"content": None, "tool_calls": [_tool_call("draft_appeal", {
            "category": "medical_necessity", "sop_id": plan["sop_id"],
            "appeal_text": "Re: patient [PATIENT_NAME_1], claim [CLAIM_NUMBER_1]. Please reconsider.",
            "records_to_attach": RECORDS,
        }, number)]}

    # If policy denied anything, stop the plan and hand over to a human.
    denied = any(res.get("status") == "denied" for _, _, res in history)
    if denied:
        plan = dict(plan, steps=["flag"], flag_reason="a tool call was denied by policy")

    call = _next_call(plan, done, number)
    if call:
        return {"content": None, "tool_calls": [call]}

    summary = {
        "category": plan["category"],
        "action": plan["action"],
        "human_review": "flag" in plan["steps"],
        "sop_id": plan["sop_id"],
    }
    return {"content": json.dumps(summary), "tool_calls": []}


# --------------------------------------------------------------------------
# Entry point used by the gateway
# --------------------------------------------------------------------------

def complete(messages: list, tools: list) -> dict:
    """Fake completion. Returns content, tool_calls and fake token counts
    (about 4 characters per token, like a real tokenizer roughly)."""
    response = _respond(messages)
    prompt_chars = sum(len(_text_of(m)) for m in messages) + len(json.dumps(tools or []))
    response["prompt_tokens"] = prompt_chars // 4
    response["completion_tokens"] = len(json.dumps(response)) // 4
    return response
