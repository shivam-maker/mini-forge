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