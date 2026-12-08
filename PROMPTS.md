Create forge/tokenizer.py for a Python project that processes payer denial
letters (plain text in documents/). Before any LLM call, PHI must be replaced
with tokens. Requirements:

1. Function tokenize(text: str, correlation_id: str) -> TokenizeResult
   with fields: tokenized_text, status ("safe" or "unsafe"), reasons (list),
   token_count. Never print or log raw PHI values.

2. Detect these PHI types and replace with typed, numbered tokens:
   - patient_name    -> [PATIENT_NAME_1]
   - date_of_birth   -> [DATE_OF_BIRTH_1]
   - member_id       -> [MEMBER_ID_1]
   - claim_number    -> [CLAIM_NUMBER_1]
   - date_of_service -> [DATE_OF_SERVICE_1]
   - any other date  -> [DATE_1], [DATE_2] ...
   - phone numbers   -> [PHONE_1]
   Do NOT tokenize dollar amounts or reason codes; the agent needs them.

3. Detection approach:
   - Labeled header lines: "Patient:", "Patient name:", "Member name:",
     "Name:", "RE:", "Date of birth:", "DOB:", "Member ID:", "Claim number:",
     "Claim #:", "Date of service:", "DOS:" (case-insensitive).
   - Names: capture the name from the labeled line, then replace EVERY
     occurrence of that full name anywhere in the text, including inside
     sentences (example: "Our records show that <name>, born <dob>, ...").
     If the same value appears twice, reuse the same token.
   - Generic regexes as a safety net: IDs like ABC-XYZ-1234 or long
     alphanumeric IDs containing digits; dates in YYYY-MM-DD, MM/DD/YYYY,
     and "March 2, 2026" formats.

4. Vault: store token -> (field_type, value) in SQLite file vault.db,
   table vault(correlation_id, token, field_type, value, created_at).
   Add functions resolve(correlation_id, token) and
   delete_correlation(correlation_id) (used later for consent revocation).

5. Fail closed: after replacing, run a second independent scan on
   tokenized_text. Mark status="unsafe" with a reason if ANY of these hold:
   a date pattern remains, an ID pattern remains, a labeled PHI line still
   has a non-token value, or no patient name could be found at all.

6. Add a __main__ block: `python -m forge.tokenizer documents/DOC-012.txt`
   prints the tokenized text and status (no raw values).

Also create tests/test_tokenizer.py with pytest:
   - For every letter in documents/, tokenize it and assert that none of the
     PHI values for that document in labels.json appear in tokenized_text.
     (labels.json is used ONLY in tests, never in tokenizer.py.)
   - DOC-012: the name and DOB inside the sentence are tokenized.
   - A text with a leftover ID like "ZZZ-QQQ-9999" in an unlabeled spot is
     either tokenized or marked unsafe.
   - resolve() returns the original value; after delete_correlation() it
     returns None.
Keep the code simple and well commented so a beginner can explain it.




/////////////////////////////////////////////////
Read config/agents.yaml and config/policies.yaml. Create three small modules
plus tests. Keep code simple and commented for a beginner.

1. forge/audit.py
   - log(correlation_id: str, step: str, **details) appends ONE JSON line to
     logs/audit.jsonl with: timestamp (UTC ISO), correlation_id, step, details.
   - step is one of: tokenize, model_call, policy_decision, tool_call, output,
     catalogue, error.
   - Create logs/ if missing. Callers must only pass tokenized text, never raw
     PHI (add a docstring saying so).

2. forge/catalogue.py
   - load_agent(name: str) -> AgentSpec (dataclass: name, description,
     allowed_tools, max_steps, max_tokens_per_run, max_cost_usd_per_run).
   - If the name is not in agents.yaml, raise AgentNotApproved and audit-log
     a "catalogue" entry with decision="refused". Log "approved" otherwise.

3. forge/policy.py  (deny by default)
   - check(correlation_id, agent: AgentSpec, tool: str, context: dict)
     -> Decision(allowed: bool, reason: str, detokenize_fields: list[str])
   - Order of checks:
     a) tool not in agent.allowed_tools -> deny ("tool not in agent catalogue")
     b) no rule for the tool in policies.yaml -> deny ("no rule: default deny")
     c) rule effect is deny -> deny
     d) rule has 'when': every condition must pass, else deny.
        - category: context["category"] must equal it
        - billed_amount_max: context["billed_amount"] must exist and be <= it
          (missing billed_amount -> deny; fail closed)
     e) otherwise allow, with detokenize_fields = rule's detokenize list.
   - A denied decision ALWAYS has detokenize_fields = [].
   - Every decision is audit-logged as step "policy_decision" with tool,
     allowed, reason. Never log the context values that could be PHI.
   - Also expose work_queue_for(action: str) -> str using the work_queues map;
     unknown action -> "Human Review".

4. tests/test_policy.py and tests/test_catalogue.py (pytest, use a temp logs
   dir via monkeypatch so tests don't touch logs/audit.jsonl):
   - load_agent("denial_triage") works; load_agent("evil_agent") raises.
   - search_sop allowed with detokenize [].
   - route_to_work_queue allowed with [claim_number, date_of_service].
   - draft_appeal allowed for medical_necessity + billed_amount 2300.
   - draft_appeal DENIED for billed_amount 12800 (DOC-005 case).
   - draft_appeal DENIED for category timely_filing.
   - draft_appeal DENIED when billed_amount is missing.
   - submit_to_payer DENIED (DOC-010 prompt-injection case).
   - write_off DENIED.
   - an unknown tool "delete_everything" DENIED.
   - every denied decision has empty detokenize_fields.
   - each check writes a policy_decision line to the audit log.


   //////////////////////////////////////////////////////////////////////////
   Read sops/*.md, config/policies.yaml, forge/tokenizer.py, forge/policy.py,
forge/audit.py and forge/catalogue.py. Add three modules plus tests. Simple,
commented code for a beginner.

1. forge/letter_facts.py
   - parse_billed_amount(text) -> float | None. Reads "Billed amount: $1,850.00"
     from the letter in CODE (never from the LLM). Returns None if missing or
     unreadable (e.g. "$###" in DOC-011).
   - parse_carc(text) -> str | None from "Claim adjustment reason code: 16".

2. forge/sop_search.py
   - On load, read every sops/*.md, parse the YAML front matter between ---.
     Index ONLY files with status: approved. Skipped files (e.g. SOP-110 draft)
     are recorded with an audit-style log line "sop_index_skipped" with the
     sop_id and status (no PHI involved).
   - For each SOP store: sop_id (e.g. "SOP-104"), title, carc (from the title,
     e.g. "50", or None), action (from the "Action: xxx" line, or None), text.
   - search_sop(query: str, top_k=3) -> list of {sop_id, title, carc, action,
     text}. Keyword scoring: lowercase words, drop common stopwords, score =
     word overlap with title+text; big bonus if a CARC number in the query
     matches the SOP's carc. SOP-199 (general rules) is always included last
     in results so the agent sees the general rules.

3. forge/tools.py
   - ToolContext dataclass: correlation_id, document_id, agent (AgentSpec),
     billed_amount (from letter_facts), step counter.
   - execute_tool(ctx, tool_name, args: dict) -> dict  (the result returned to
     the LLM; must contain only tokenized text, never raw PHI).
   - Flow for EVERY call:
     a) audit "tool_call" with tool name and arg keys (not values).
     b) policy context = {"category": args.get("category"),
        "billed_amount": ctx.billed_amount}   # amount from code, not the LLM
     c) decision = policy.check(...). If denied: return
        {"status": "denied", "reason": ...}. No de-tokenization, no outbox file.
     d) If allowed, run the tool.
   - Scoped de-tokenization helper detokenize_scoped(correlation_id, obj,
     allowed_fields): walk the payload (strings inside dicts/lists), find
     tokens like [CLAIM_NUMBER_1], look them up in the vault; replace ONLY
     tokens whose field_type is in allowed_fields. Other tokens stay as tokens.
     Return the new payload and the list of field types released.
   - Tools:
     * search_sop(query) -> calls sop_search; returns results. No outbox file.
     * route_to_work_queue(category, action, sop_id, reason)
       -> queue = policy.work_queue_for(action). Payload includes
          document_id, correlation_id, queue, category, action, sop_id, reason,
          plus claim_number and date_of_service taken as TOKENS from the vault
          for this correlation_id, then detokenize_scoped with the allowed
          fields.
     * draft_appeal(category, sop_id, appeal_text, records_to_attach: list)
       -> appeal_text is written by the LLM using tokens (e.g. "Re: patient
          [PATIENT_NAME_1], member [MEMBER_ID_1]"). Detokenize only allowed
          fields. Queue = "Appeals".
     * flag_for_human_review(reason, category, suggested_action, sop_id)
       -> queue "Human Review"; payload has claim_number token, detokenized
          (only claim_number allowed).
   - Every allowed action tool writes ONE file:
     outbox/{correlation_id}_{step:02d}_{tool}.json with document_id,
     correlation_id, tool, queue, payload, released_fields.
   - audit "output" with file path and released_fields (field NAMES only).
   - Return to the LLM: {"status": "ok", "queue": ..., "outbox_file": ...}
     (no de-tokenized values ever go back to the LLM).

4. Tests (pytest, temp vault/outbox/logs via monkeypatch/tmp_path):
   - search "not medically necessary" top result is SOP-104.
   - search "CARC 197" top result is SOP-102.
   - search "write off claim" NEVER returns SOP-110.
   - parse_billed_amount on DOC-005 = 12800.0, on DOC-011 = None.
   - Tokenize DOC-001, then route_to_work_queue: outbox JSON contains the real
     claim number and date of service but NOT the patient name, DOB or member
     id from labels.json (labels used only in tests).
   - draft_appeal for DOC-004 (2300, medical_necessity) is allowed and contains
     the real patient name; for DOC-005 (12800) it is denied and NO outbox file
     is written.
   - flag_for_human_review releases only claim_number.
   - The value returned to the LLM never contains any labels.json PHI value.

   //////////////
   Read config/agents.yaml, forge/catalogue.py, forge/tokenizer.py,
forge/audit.py, forge/tools.py and forge/sop_search.py. Create
forge/gateway.py and forge/mock_llm.py plus tests. Simple, commented code.
//////////////////////////////////////////////////////////





1. forge/gateway.py: the ONLY module allowed to call an LLM.
   - class Gateway(agent: AgentSpec, correlation_id: str)
   - call(messages: list[dict], tools: list[dict]) -> response with
     .content and .tool_calls (list of {id, name, arguments: dict}),
     in a provider-neutral shape.
   - Mode from .env via python-dotenv: LLM_MODE=mock or real.
     real: litellm.completion(model=LLM_MODEL, api_key=LLM_API_KEY,
     messages=..., tools=..., tool_choice="auto").
   - BEFORE every call:
     a) PHI guard (defence in depth): run the tokenizer's residual/second-pass
        scanner over every message's text. If it finds anything that looks
        like PHI, raise PHIBlocked and audit-log it. The call is NOT made.
     b) Budget check: if tokens used so far >= agent.max_tokens_per_run or
        cost so far >= agent.max_cost_usd_per_run, raise BudgetExceeded.
   - AFTER every call:
     - Add prompt + completion tokens to the running total. Cost via
       litellm.completion_cost(response); if that fails or in mock mode use
       0.0 and record cost_source ("litellm", "unknown_model" or "mock").
     - Audit-log step "model_call" with model, prompt_tokens,
       completion_tokens, cost_usd, total_tokens_so_far,