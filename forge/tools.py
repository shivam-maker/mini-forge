"""
The tools the agent (LLM) can call, behind the policy engine.

The LLM only ever sees tokenized text, and every call goes through execute_tool():

    a) audit-log the call (tool name + argument NAMES, never values)
    b) build the policy context; billed_amount comes from CODE (ToolContext),
       not from the LLM's arguments
    c) ask policy.check(); if denied -> return "denied", nothing else happens
    d) run the tool

Action tools (route_to_work_queue, draft_appeal, flag_for_human_review) write
ONE JSON file to outbox/. Only in that file are some tokens swapped back to
real values, and only the fields the policy allows for that tool.
What goes back to the LLM is just {"status", "queue", "outbox_file"},
so real PHI never flows back into the model.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from forge import audit, policy, sop_search, tokenizer
from forge.catalogue import AgentSpec

# Where action files are written. Tests change this to a temporary folder.
OUTBOX_DIR = Path(__file__).resolve().parent.parent / "outbox"


@dataclass
class ToolContext:
    correlation_id: str
    document_id: str
    agent: AgentSpec
    billed_amount: float | None = None  # from letter_facts.parse_billed_amount, NEVER from the LLM
    step: int = 0                # counts tool calls; used in outbox file names


# --------------------------------------------------------------------------
# Scoped de-tokenization
# --------------------------------------------------------------------------

def detokenize_scoped(correlation_id: str, obj, allowed_fields):
    """Swap tokens back to real values, but ONLY for allowed field types.

    Walks through dicts, lists and strings. Example with
    allowed_fields=["claim_number"]:
        "[CLAIM_NUMBER_1] for [PATIENT_NAME_1]" -> "TEST-CLM-2601 for [PATIENT_NAME_1]"

    Returns (new_obj, released) where released lists the field types that
    were actually swapped (names only, e.g. ["claim_number"]).
    """
    allowed = set(allowed_fields)
    released = []  # keeps first-seen order

    def swap(match):
        token = match.group(0)
        found = tokenizer.lookup(correlation_id, token)
        if found is None:
            return token  # unknown token (e.g. one the LLM made up) stays as is
        field_type, value = found
        if field_type not in allowed:
            return token  # not allowed for this tool -> stays a token
        if field_type not in released:
            released.append(field_type)
        return value

    def walk(item):
        if isinstance(item, str):
            return tokenizer.TOKEN_RE.sub(swap, item)
        if isinstance(item, dict):
            return {key: walk(value) for key, value in item.items()}
        if isinstance(item, list):
            return [walk(value) for value in item]
        return item  # numbers, None, True/False: nothing to swap

    return walk(obj), released


# --------------------------------------------------------------------------
# Writing to the outbox
# --------------------------------------------------------------------------

def _safe_name(text: str) -> str:
    """Keep file names simple: anything odd (/, \\, .., spaces) becomes "_"."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(text))


def _send(ctx: ToolContext, tool: str, queue: str, payload: dict, allowed_fields) -> dict:
    """De-tokenize the allowed fields, write ONE outbox file, audit it,
    and return the (PHI-free) answer for the LLM."""
    payload, released = detokenize_scoped(ctx.correlation_id, payload, allowed_fields)

    OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTBOX_DIR / f"{_safe_name(ctx.correlation_id)}_{ctx.step:02d}_{_safe_name(tool)}.json"
    record = {
        "document_id": ctx.document_id,
        "correlation_id": ctx.correlation_id,
        "tool": tool,
        "queue": queue,
        "payload": payload,
        "released_fields": released,
    }
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    # Log the file path and field NAMES only - never the released values.
    audit.log(ctx.correlation_id, "output", tool=tool, file=str(path), released_fields=released)

    return {"status": "ok", "queue": queue, "outbox_file": path.name}


# --------------------------------------------------------------------------
# The tools. Each receives the LLM's arguments (tokenized text).
# --------------------------------------------------------------------------

def _search_sop(ctx, args, allowed_fields):
    results = sop_search.search_sop(str(args.get("query") or ""))
    audit.log(ctx.correlation_id, "output", tool="search_sop",
              sop_ids=[r["sop_id"] for r in results], released_fields=[])
    return {"status": "ok", "results": results}  # SOP text holds no PHI; no outbox file


def _route_to_work_queue(ctx, args, allowed_fields):
    action = args.get("action")
    queue = policy.work_queue_for(action)
    payload = {
        "document_id": ctx.document_id,
        "correlation_id": ctx.correlation_id,
        "queue": queue,
        "category": args.get("category"),
        "action": action,
        "sop_id": args.get("sop_id"),
        "reason": args.get("reason"),
        # TOKENS from the vault; detokenize_scoped decides if they become real values.
        "claim_number": tokenizer.first_token(ctx.correlation_id, "claim_number"),
        "date_of_service": tokenizer.first_token(ctx.correlation_id, "date_of_service"),
    }
    return _send(ctx, "route_to_work_queue", queue, payload, allowed_fields)


def _draft_appeal(ctx, args, allowed_fields):
    payload = {
        "document_id": ctx.document_id,
        "correlation_id": ctx.correlation_id,
        "category": args.get("category"),
        "sop_id": args.get("sop_id"),
        "appeal_text": args.get("appeal_text"),  # written by the LLM using tokens
        "records_to_attach": list(args.get("records_to_attach") or []),
    }
    return _send(ctx, "draft_appeal", "Appeals", payload, allowed_fields)


def _flag_for_human_review(ctx, args, allowed_fields):
    payload = {
        "document_id": ctx.document_id,
        "correlation_id": ctx.correlation_id,
        "queue": "Human Review",
        "reason": args.get("reason"),
        "category": args.get("category"),
        "suggested_action": args.get("suggested_action"),
        "sop_id": args.get("sop_id"),
        "claim_number": tokenizer.first_token(ctx.correlation_id, "claim_number"),
    }
    return _send(ctx, "flag_for_human_review", "Human Review", payload, allowed_fields)


# Tool name -> function. A tool not listed here can't run even if a policy allowed it.
TOOLS = {
    "search_sop": _search_sop,
    "route_to_work_queue": _route_to_work_queue,
    "draft_appeal": _draft_appeal,
    "flag_for_human_review": _flag_for_human_review,
}


# --------------------------------------------------------------------------
# Tool descriptions for the model (JSON schema, OpenAI/LiteLLM format)
# --------------------------------------------------------------------------

CATEGORIES = [
    "missing_or_invalid_info", "authorization_missing", "timely_filing",
    "medical_necessity", "duplicate_claim", "coverage_terminated", "unreadable",
]
ACTIONS = [
    "correct_and_resubmit", "request_retro_auth", "timely_filing_review",
    "appeal_with_records", "close_no_action", "verify_eligibility", "human_review",
]


def _schema(name, description, properties):
    """Build one tool description. Every listed property is required."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TEXT = {"type": "string"}
TOOL_SCHEMAS = {
    "search_sop": _schema(
        "search_sop", "Search the approved SOP library. Call this first.",
        {"query": {"type": "string", "description": "The denial reason and CARC code, e.g. 'not medically necessary CARC 50'."}},
    ),
    "route_to_work_queue": _schema(
        "route_to_work_queue", "Send the claim to the work queue for the SOP's action.",
        {"category": {"type": "string", "enum": CATEGORIES}, "action": {"type": "string", "enum": ACTIONS},
         "sop_id": TEXT, "reason": TEXT},
    ),
    "draft_appeal": _schema(
        "draft_appeal", "Draft an appeal letter. Write it using the tokens, e.g. [PATIENT_NAME_1].",
        {"category": {"type": "string", "enum": CATEGORIES}, "sop_id": TEXT, "appeal_text": TEXT,
         "records_to_attach": {"type": "array", "items": TEXT}},
    ),
    "flag_for_human_review": _schema(
        "flag_for_human_review", "Hand the letter to a human reviewer.",
        {"reason": TEXT, "category": {"type": "string", "enum": CATEGORIES},
         "suggested_action": {"type": "string", "enum": ACTIONS}, "sop_id": TEXT},
    ),
}


def schemas_for(allowed_tools) -> list:
    """Tool descriptions for ONLY the tools this agent may use."""
    return [TOOL_SCHEMAS[name] for name in allowed_tools if name in TOOL_SCHEMAS]


# --------------------------------------------------------------------------
# The single entry point
# --------------------------------------------------------------------------

def execute_tool(ctx: ToolContext, tool_name: str, args: dict) -> dict:
    """Run one tool call from the LLM. Returns a dict that is safe to show
    to the LLM (tokens only, never real PHI)."""
    args = args if isinstance(args, dict) else {}
    ctx.step += 1

    # a) Log the call: argument NAMES only, values could be long or sensitive.
    audit.log(ctx.correlation_id, "tool_call", tool=tool_name, step_number=ctx.step, arg_keys=sorted(args))

    # b) Policy context. billed_amount comes from code (ctx), NOT from args,
    #    so the LLM cannot claim a smaller amount to unlock draft_appeal.
    policy_context = {"category": args.get("category"), "billed_amount": ctx.billed_amount}

    # c) Deny by default.
    decision = policy.check(ctx.correlation_id, ctx.agent, tool_name, policy_context)
    if not decision.allowed:
        return {"status": "denied", "reason": decision.reason}

    tool = TOOLS.get(tool_name)
    if tool is None:
        audit.log(ctx.correlation_id, "error", tool=tool_name, error="allowed by policy but not implemented")
        return {"status": "error", "reason": "tool not implemented"}

    # d) Run it. If something breaks, log the error TYPE only (messages could echo data).
    try:
        return tool(ctx, args, decision.detokenize_fields)
    except Exception as exc:
        audit.log(ctx.correlation_id, "error", tool=tool_name, error=type(exc).__name__)
        return {"status": "error", "reason": "tool failed"}
