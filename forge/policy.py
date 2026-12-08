"""
Tool-call policy: DENY BY DEFAULT.

Before the agent calls a tool, check() decides whether the call is allowed
and which tokenized fields (if any) may be turned back into real values for
that tool. The rules come from config/policies.yaml.

Checks run in this order; the first one that fails denies the call:
  a) the tool must be in the agent's allowed_tools
  b) policies.yaml must have a rule for the tool
  c) the rule's effect must be "allow"
  d) every "when" condition on the rule must pass
  e) otherwise: allow, releasing only the rule's "detokenize" fields
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from forge import audit
from forge.catalogue import AgentSpec

POLICIES_PATH = Path(__file__).resolve().parent.parent / "config" / "policies.yaml"


@dataclass
class Decision:
    allowed: bool
    reason: str
    detokenize_fields: list = field(default_factory=list)  # always [] when denied


def _load_policies() -> dict:
    """Read policies.yaml. safe_load never runs code from the file."""
    with open(POLICIES_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _find_rule(policies: dict, tool: str):
    """Return the first rule for this tool, or None if there isn't one."""
    for rule in policies.get("rules") or []:
        if rule.get("tool") == tool:
            return rule
    return None


def _check_conditions(when: dict, context: dict):
    """Check every 'when' condition. Returns None if all pass,
    otherwise a short reason. Reasons name the condition, never the
    context value, so nothing sensitive ends up in the log."""
    for condition, expected in when.items():
        if condition == "category":
            if context.get("category") != expected:
                return "condition failed: category"

        elif condition == "billed_amount_max":
            amount = context.get("billed_amount")
            # Missing or non-numeric amount -> deny (fail closed).
            # bool is excluded because Python treats True as the number 1.
            if isinstance(amount, bool) or not isinstance(amount, (int, float)):
                return "condition failed: billed_amount missing or not a number"
            if amount > expected:
                return "condition failed: billed_amount exceeds billed_amount_max"

        else:
            # A condition we don't understand could be a typo in the YAML.
            # Ignoring it would silently allow too much, so deny instead.
            return f"condition failed: unknown condition '{condition}'"

    return None


def _decide(agent: AgentSpec, tool: str, context: dict) -> Decision:
    """Apply checks a) to e) and return the decision (no logging here)."""
    # a) The agent itself must be allowed to use this tool.
    if tool not in agent.allowed_tools:
        return Decision(False, "tool not in agent catalogue")

    # b) No rule at all -> default deny.
    rule = _find_rule(_load_policies(), tool)
    if rule is None:
        return Decision(False, "no rule: default deny")

    # c) Only an explicit "allow" allows. "deny", a typo, or nothing all deny.
    if rule.get("effect") != "allow":
        return Decision(False, "rule effect is deny")

    # d) Every "when" condition must pass.
    failure = _check_conditions(rule.get("when") or {}, context)
    if failure:
        return Decision(False, failure)

    # e) Allowed. Copy the list so callers can't change the loaded rule.
    return Decision(True, "allowed by rule", list(rule.get("detokenize") or []))


def check(correlation_id: str, agent: AgentSpec, tool: str, context: dict) -> Decision:
    """Decide whether `agent` may call `tool`, and audit-log the decision.

    context holds facts about the letter, e.g.
    {"category": "medical_necessity", "billed_amount": 2300}.
    Context values are NOT logged.
    """
    decision = _decide(agent, tool, context or {})

    # Safety net: a denied decision never releases any fields.
    if not decision.allowed:
        decision.detokenize_fields = []

    audit.log(
        correlation_id,
        "policy_decision",
        agent=agent.name,
        tool=tool,
        allowed=decision.allowed,
        reason=decision.reason,
        detokenize_fields=decision.detokenize_fields,
    )
    return decision


def work_queue_for(action: str) -> str:
    """Map an action (e.g. 'request_retro_auth') to its work queue name.
    Unknown actions go to a human."""
    queues = _load_policies().get("work_queues") or {}
    return queues.get(action, "Human Review")
