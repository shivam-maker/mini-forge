"""
Batch runner: triage every denial letter in a folder, unattended.

    python run.py --input documents/ [--agent denial_triage]

Prints one line per letter and totals at the end. Results go to
logs/results.jsonl (cleared at the start of each run); the audit log
logs/audit.jsonl keeps growing across runs.
"""

import argparse
import sys
from pathlib import Path

from forge import agent, audit
from forge.catalogue import AgentNotApproved, load_agent
from forge.gateway import Gateway


def _letters(input_path: Path) -> list:
    """All *.txt letters in a folder (sorted), or the single file given."""
    if input_path.is_file():
        return [input_path]
    return sorted(input_path.glob("*.txt"))


def _line(result: dict) -> str:
    denials = ", ".join(f"{d['name']} ({d['reason']})" for d in result["denied_calls"]) or "-"
    line = (
        f"{result['document_id']:<8} {str(result['category']):<24} {str(result['action']):<22} "
        f"review={str(result['human_review']):<5} tools={','.join(result['tools_called'])} "
        f"denied={denials} cost=${result['cost_usd']:.4f}"
    )
    if result.get("error"):
        line += f" ERROR={result['error']}"  # error type only, e.g. ServiceUnavailableError
    return line


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Triage payer denial letters.")
    parser.add_argument("--input", required=True, help="folder of .txt letters (or one .txt file)")
    parser.add_argument("--agent", default="denial_triage", help="agent name from config/agents.yaml")
    args = parser.parse_args(argv)

    # Refuse unknown agents before touching any letter.
    try:
        spec = load_agent(args.agent, correlation_id="run")
    except AgentNotApproved:
        print(f"Refused: agent '{args.agent}' is not in the approved catalogue.")
        return 1

    # Check the LLM settings once, so a bad .env doesn't fail every letter.
    try:
        Gateway(spec, "config-check")
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 1

    letters = _letters(Path(args.input))
    if not letters:
        print(f"No .txt letters found in {args.input}")
        return 1

    # Fresh results file for this run (the audit log is kept).
    agent.RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    agent.RESULTS_PATH.write_text("", encoding="utf-8")

    results = []
    for path in letters:
        try:
            result = agent.run_document(path, args.agent)
        except Exception as exc:
            # One bad letter must not stop the batch.
            audit.log("run", "error", error=type(exc).__name__, document_id=path.stem)
            result = agent.flag_unprocessed(path, spec, type(exc).__name__)
        results.append(result)
        print(_line(result))

    print("-" * 80)
    print(f"letters:       {len(results)}")
    print(f"human review:  {sum(r['human_review'] for r in results)}")
    print(f"denied calls:  {sum(len(r['denied_calls']) for r in results)}")
    print(f"errors:        {sum(1 for r in results if r['error'])}")
    print(f"tokens:        {sum(r['tokens'] for r in results)}")
    print(f"cost:          ${sum(r['cost_usd'] for r in results):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
