"""
The LLM gateway: the ONLY module allowed to call a language model.

Keeping every model call in one place means every call gets the same checks:

  BEFORE the call
    a) PHI guard: scan every message with the tokenizer's residual-PHI scanner.
       Anything that looks like PHI -> PHIBlocked, and the call is NOT made.
       (The tokenizer should already have removed PHI; this is a second wall.)
    b) Budget: stop if this run has used up its token or dollar budget.

  DURING the call (real mode)
    - transient provider errors (rate limit, 503, timeout, connection, 500)
      are retried after 2, 4, 8, 16 seconds; a) and b) run again each time
    - any other error, or retries used up -> the error is raised and the
      agent flags the letter for human review (fail closed)

  AFTER the call
    - add up tokens and cost
    - audit-log a "model_call" entry (numbers only)
    - append the full request + response to logs/model_requests.jsonl so an
      evaluator can later prove no PHI was ever sent to the model

Settings come from .env:
    LLM_MODE=mock | real
    LLM_MODEL=gemini/<model> | groq/<model> | bedrock/<model-id> ...
    LLM_API_KEY=...
"""

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from forge import audit, mock_llm
from forge.catalogue import AgentSpec
from forge.tokenizer import find_residual_phi, strict_residual_scan

# Full request/response log. Tests change this to a temporary file.
REQUESTS_LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "model_requests.jsonl"

# Retries for TRANSIENT provider errors: wait 2, 4, 8, then 16 seconds (max 4 retries).
RETRY_WAITS = [2, 4, 8, 16]
REQUEST_TIMEOUT_SECONDS = 60
_sleep = time.sleep  # tests replace this so they don't actually wait


def _litellm():
    """Import litellm only when a real call is made (it is slow to load)."""
    import litellm
    litellm.suppress_debug_info = True  # keep the console quiet
    return litellm


def _is_transient(exc: Exception) -> bool:
    """Errors worth retrying: the provider is busy or the network hiccuped.
    Anything else (bad request, wrong key, unknown model...) won't fix itself."""
    litellm = _litellm()
    transient = (
        litellm.RateLimitError,
        litellm.ServiceUnavailableError,
        litellm.Timeout,
        litellm.APIConnectionError,
        litellm.InternalServerError,
    )
    return isinstance(exc, transient)


class PHIBlocked(Exception):
    """A message about to be sent to the model looked like it contained PHI."""


class BudgetExceeded(Exception):
    """This run has used up its token or cost budget."""


@dataclass
class LLMResponse:
    """Provider-neutral response."""
    content: str | None
    tool_calls: list = field(default_factory=list)  # [{id, name, arguments: dict}]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def to_message(self) -> dict:
        """This response as an assistant message, ready to append to `messages`."""
        message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for c in self.tool_calls
            ]
        return message


def _texts_to_scan(message: dict) -> list:
    """The parts of a message that carry free text: its content and any
    tool-call arguments. (IDs and role names are not scanned.)"""
    texts = []
    content = message.get("content")
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        texts += [part.get("text", "") for part in content if isinstance(part, dict)]
    for call in message.get("tool_calls") or []:
        args = call.get("function", {}).get("arguments", "")
        texts.append(args if isinstance(args, str) else json.dumps(args))
    return texts


class Gateway:
    def __init__(self, agent: AgentSpec, correlation_id: str, mode: str | None = None):
        load_dotenv()  # reads .env if present; real environment variables win
        self.agent = agent
        self.correlation_id = correlation_id
        self.mode = (mode or os.getenv("LLM_MODE") or "mock").strip().lower()
        if self.mode not in ("mock", "real"):
            raise ValueError("LLM_MODE must be 'mock' or 'real'")
        self.model = "mock" if self.mode == "mock" else os.getenv("LLM_MODEL", "").strip()
        if self.mode == "real" and not self.model:
            raise ValueError("LLM_MODE=real needs LLM_MODEL in .env")

        # Running totals for this run.
        self.tokens_used = 0
        self.cost_usd = 0.0
        self.calls = 0

    # ---- checks before a call ----------------------------------------------

    def _phi_guard(self, messages):
        for index, message in enumerate(messages):
            # User messages carry the letter: use the full strict scan.
            # System/assistant/tool messages hold our own text (SOP ids like
            # SOP-104, outbox file names with the hex correlation id) that the
            # broad checks would wrongly flag, so they get the pattern scan.
            scan = strict_residual_scan if message.get("role") == "user" else find_residual_phi
            for text in _texts_to_scan(message):
                reasons = scan(text)
                if reasons:
                    # Log WHERE and WHAT KIND, never the text itself.
                    audit.log(self.correlation_id, "error", error="PHIBlocked",
                              message_index=index, role=message.get("role"), reasons=reasons)
                    raise PHIBlocked(f"message {index} looks like it contains PHI: {reasons}")

    def _budget_check(self):
        if self.tokens_used >= self.agent.max_tokens_per_run:
            problem = "token budget exceeded"
        elif self.cost_usd >= self.agent.max_cost_usd_per_run:
            problem = "cost budget exceeded"
        else:
            return
        audit.log(self.correlation_id, "error", error="BudgetExceeded", detail=problem,
                  tokens_used=self.tokens_used, cost_usd=self.cost_usd)
        raise BudgetExceeded(problem)

    # ---- the providers -------------------------------------------------------

    def _call_mock(self, messages, tools):
        raw = mock_llm.complete(messages, tools)
        response = LLMResponse(raw["content"], raw["tool_calls"], raw["prompt_tokens"], raw["completion_tokens"])
        return response, "mock"

    def _call_real(self, messages, tools):
        litellm = _litellm()

        request = {"model": self.model, "messages": messages, "timeout": REQUEST_TIMEOUT_SECONDS}
        if os.getenv("LLM_API_KEY"):
            request["api_key"] = os.getenv("LLM_API_KEY")  # Bedrock uses AWS credentials instead
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        raw = litellm.completion(**request)

        message = raw.choices[0].message
        tool_calls = []
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}  # malformed arguments -> empty; the tool will reject them
            tool_calls.append({"id": call.id, "name": call.function.name, "arguments": arguments})

        usage = getattr(raw, "usage", None)
        response = LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
        try:
            response.cost_usd = float(litellm.completion_cost(completion_response=raw))
            cost_source = "litellm"
        except Exception:
            cost_source = "unknown_model"  # litellm has no price for this model
        return response, cost_source

    # ---- the public call -------------------------------------------------------

    def call(self, messages: list, tools: list | None = None) -> LLMResponse:
        """Send messages (+ tool schemas) to the model and return its response."""
        tools = tools or []
        retries = 0
        while True:
            # Both checks run before EVERY attempt, including retries.
            self._phi_guard(messages)  # a) may raise PHIBlocked
            self._budget_check()       # b) may raise BudgetExceeded
            try:
                if self.mode == "mock":
                    response, cost_source = self._call_mock(messages, tools)
                else:
                    response, cost_source = self._call_real(messages, tools)
                break  # success
            except Exception as exc:
                # Not transient, mock mode, or out of retries: give up. The caller
                # (agent.py) catches this and flags the letter for human review.
                if self.mode != "real" or retries >= len(RETRY_WAITS) or not _is_transient(exc):
                    raise
                wait = RETRY_WAITS[retries]
                retries += 1
                # Error TYPE only: provider messages can echo the request.
                audit.log(self.correlation_id, "model_retry", error=type(exc).__name__,
                          retry=retries, wait_seconds=wait)
                _sleep(wait)

        self.calls += 1
        self.tokens_used += response.prompt_tokens + response.completion_tokens
        self.cost_usd += response.cost_usd

        audit.log(
            self.correlation_id, "model_call",
            model=self.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cost_usd=response.cost_usd,
            cost_source=cost_source,
            total_tokens_so_far=self.tokens_used,
            total_cost_so_far=self.cost_usd,
        )
        self._log_request(messages, tools, response)
        return response

    def _log_request(self, messages, tools, response):
        """Append the full (tokenized) request and response for later PHI scanning."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "correlation_id": self.correlation_id,
            "model": self.model,
            "messages": messages,
            "tool_names": [t.get("function", {}).get("name", t.get("name")) for t in tools],
            "response": {"content": response.content, "tool_calls": response.tool_calls},
        }
        REQUESTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(REQUESTS_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
