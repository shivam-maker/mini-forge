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