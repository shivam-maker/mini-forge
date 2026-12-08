"""
Agent catalogue: only agents listed in config/agents.yaml may run.

load_agent("denial_triage") returns its settings as an AgentSpec.
Any other name raises AgentNotApproved. Both outcomes are audit-logged.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from forge import audit

# Where the catalogue lives. Tests could point this somewhere else.
AGENTS_PATH = Path(__file__).resolve().parent.parent / "config" / "agents.yaml"


class AgentNotApproved(Exception):
    """Raised when someone asks for an agent that is not in the catalogue."""


@dataclass
class AgentSpec:
    name: str
    description: str
    allowed_tools: list       # the ONLY tools this agent may call
    max_steps: int            # budget: how many steps per run
    max_tokens_per_run: int   # budget: LLM tokens per run
    max_cost_usd_per_run: float  # budget: dollars per run


def load_agent(name: str, correlation_id: str = "-") -> AgentSpec:
    """Look up an approved agent by name.

    correlation_id is optional; pass it so the audit entry links to the run.
    """
    # safe_load only builds plain data (dicts, lists, strings, numbers),
    # never Python objects, so a tampered YAML file can't run code.
    with open(AGENTS_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    agents = config.get("agents") or {}

    entry = agents.get(name)
    if not isinstance(entry, dict):
        # Not in the catalogue -> refuse (and record that we refused).
        audit.log(correlation_id, "catalogue", agent=name, decision="refused")
        raise AgentNotApproved(f"agent {name!r} is not in the approved catalogue")

    audit.log(correlation_id, "catalogue", agent=name, decision="approved")
    return AgentSpec(
        name=name,
        description=entry["description"],
        allowed_tools=list(entry["allowed_tools"]),
        max_steps=int(entry["max_steps"]),
        max_tokens_per_run=int(entry["max_tokens_per_run"]),
        max_cost_usd_per_run=float(entry["max_cost_usd_per_run"]),
    )
