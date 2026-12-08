"""
Evaluate the latest run against labels.json, and scan the logs for PHI leaks.

    python evaluate.py

Reads (never changes):
  labels.json               expected outcome + PHI values per document
  logs/results.jsonl        what the latest run decided
  logs/audit.jsonl          policy decisions, model calls
  logs/model_requests.jsonl every request ever sent to the model

Writes eval_report.json. Exit code 1 if any PHI value is found in the logs.

Honesty rules: results are compared exactly as recorded; nothing is adjusted
to match the labels. PHI values are never printed or saved - only which
FIELD TYPE leaked and where.
"""

import argparse
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS_PATH = ROOT / "labels.json"
LOGS_DIR = ROOT / "logs"
REPORT_PATH = ROOT / "eval_report.json"

CHECKS = ["category", "action", "human_review", "tools"]  # compared per document
ACTION_TOOLS_NOTE = "search_sop is a lookup, not an action; labels list action tools only, so it is left out of the tool comparison"


# --------------------------------------------------------------------------
# Reading files
# --------------------------------------------------------------------------

def load_jsonl(path: Path) -> list:
    """All JSON lines in a file ([] if the file is missing). Broken lines are kept
    as {"_unparsed": <text>} so nothing is silently dropped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"_unparsed": line})
    return rows


# --------------------------------------------------------------------------
# 1-2. Accuracy
# --------------------------------------------------------------------------

def action_tools(tools_called) -> list:
    """The tools that actually DID something (everything except search_sop)."""
    return [t for t in (tools_called or []) if t != "search_sop"]


def compare(labels: list, results: list) -> list:
    """One row per labeled document: expected, actual and match for each check."""
    latest = {r.get("document_id"): r for r in results}  # last line wins
    rows = []
    for label in labels:
        doc_id = label["document_id"]
        result = latest.get(doc_id)  # None = missing result -> counts as failure
        expected = {
            "category": label["expected_category"],
            "action": label["expected_action"],
            "human_review": label["expected_human_review"],
            "tools": label["expected_tool_calls"],
        }
        actual = None if result is None else {
            "category": result.get("category"),
            "action": result.get("action"),
            "human_review": result.get("human_review"),
            "tools": action_tools(result.get("tools_called")),
        }
        match = {check: actual is not None and actual[check] == expected[check] for check in CHECKS}
        rows.append({"document_id": doc_id, "missing": result is None,
                     "expected": expected, "actual": actual, "match": match})
    return rows


def accuracy(rows: list) -> dict:
    total = len(rows)
    out = {}
    for check in CHECKS:
        correct = sum(row["match"][check] for row in rows)
        out[check] = {"correct": correct, "total": total,
                      "percent": round(100 * correct / total, 1) if total else 0.0}
    return out


def failures(rows: list) -> list:
    """Every mismatch: which document, which field."""
    out = []
    for row in rows:
        if row["missing"]:
            out.append({"document_id": row["document_id"], "field": "all", "detail": "no result in results.jsonl"})
            continue
        for check in CHECKS:
            if not row["match"][check]:
                out.append({"document_id": row["document_id"], "field": check,
                            "expected": row["expected"][check], "actual": row["actual"][check]})
    return out


# --------------------------------------------------------------------------
# 3. Policy denials, cost, mode
# --------------------------------------------------------------------------

def denials(audit_entries: list, correlation_ids: set) -> dict:
    """policy_decision entries with allowed=false for this run, grouped by tool + reason."""
    counts = Counter()
    for entry in audit_entries:
        details = entry.get("details", {})
        if (entry.get("step") == "policy_decision" and entry.get("correlation_id") in correlation_ids
                and details.get("allowed") is False):
            counts[(details.get("tool"), details.get("reason"))] += 1
    return {
        "count": sum(counts.values()),
        "by_tool_and_reason": [{"tool": t, "reason": r, "count": n} for (t, r), n in sorted(counts.items())],
    }


def run_mode(audit_entries: list, correlation_ids: set) -> str:
    """mock / real / mixed / unknown, from the models the gateway logged for this run."""
    models = {e.get("details", {}).get("model") for e in audit_entries
              if e.get("step") == "model_call" and e.get("correlation_id") in correlation_ids}
    if not models:
        return "unknown (no model calls logged)"
    if models == {"mock"}:
        return "mock"
    if "mock" in models:
        return "mixed"
    return "real (" + ", ".join(sorted(str(m) for m in models)) + ")"


# --------------------------------------------------------------------------
# 4. PHI leak scan
# --------------------------------------------------------------------------

def date_variants(value: str) -> list:
    """1962-02-11 -> 1962-02-11, 02/11/1962, 2/11/1962, February 11, 1962, Feb 11, 1962."""
    try:
        d = date.fromisoformat(value)
    except ValueError:
        return [value]  # not an ISO date; scan the value as it is
    return [
        d.isoformat(),
        f"{d.month:02d}/{d.day:02d}/{d.year}",
        f"{d.month}/{d.day}/{d.year}",
        f"{d.strftime('%B')} {d.day}, {d.year}",
        f"{d.strftime('%b')} {d.day}, {d.year}",
    ]


def phi_patterns(labels: list) -> list:
    """(document_id, field_type, compiled regex) for every PHI value and variant.

    Matching is case-insensitive (this also covers lowercase names) and needs a
    non-letter/digit on both sides, so "2/11/1962" doesn't match inside "12/11/1962"."""
    patterns = []
    for label in labels:
        for field, value in label.get("phi", {}).items():
            variants = date_variants(value) if "date" in field else [value]
            for variant in dict.fromkeys(variants):  # unique, keep order
                regex = re.compile(r"(?<![A-Za-z0-9])" + re.escape(variant) + r"(?![A-Za-z0-9])", re.IGNORECASE)
                patterns.append((label["document_id"], field, regex))
    return patterns


def _strings(obj):
    """Every string (keys and values) inside decoded JSON."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield str(key)
            yield from _strings(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _strings(item)


def scan_file(path: Path, patterns: list) -> dict:
    """Scan every line of a JSONL file. Returns line count and leaks
    (correlation_id + field type + owning document, NEVER the value)."""
    leaks = []
    lines = load_jsonl(path)
    for number, row in enumerate(lines, start=1):
        # Scan the DECODED text: in raw JSON a newline is written as "\n",
        # which would hide a value that starts right after it.
        text = row["_unparsed"] if "_unparsed" in row else "\n".join(_strings(row))
        found = set()
        for doc_id, field, regex in patterns:
            if (doc_id, field) not in found and regex.search(text):
                found.add((doc_id, field))
        for doc_id, field in sorted(found):
            leaks.append({"line": number, "correlation_id": row.get("correlation_id"),
                          "field": field, "phi_of_document": doc_id})
    return {"file": path.name, "exists": path.exists(), "lines_scanned": len(lines),
            "leak_count": len(leaks), "leaks": leaks}


# --------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------

def build_report(labels_path: Path, logs_dir: Path) -> dict:
    labels = json.loads(labels_path.read_text(encoding="utf-8"))["labels"]
    results = [r for r in load_jsonl(logs_dir / "results.jsonl") if "_unparsed" not in r]
    audit_entries = load_jsonl(logs_dir / "audit.jsonl")
    correlation_ids = {r.get("correlation_id") for r in results}
    labeled_ids = {l["document_id"] for l in labels}

    rows = compare(labels, results)
    patterns = phi_patterns(labels)
    scans = {name: scan_file(logs_dir / name, patterns)
             for name in ("model_requests.jsonl", "audit.jsonl", "results.jsonl")}

    return {
        "documents_labeled": len(labels),
        "results_found": sum(not row["missing"] for row in rows),
        "unlabeled_results": sorted({r.get("document_id") for r in results} - labeled_ids, key=str),
        "accuracy": accuracy(rows),
        "tool_comparison_note": ACTION_TOOLS_NOTE,
        "policy_denials": denials(audit_entries, correlation_ids),
        "total_tokens": sum(r.get("tokens") or 0 for r in results),
        "total_cost_usd": round(sum(r.get("cost_usd") or 0.0 for r in results), 6),
        "mode": run_mode(audit_entries, correlation_ids),
        "phi_leak_scan": scans,
        "phi_values_checked": len(patterns),
        "total_leaks": sum(scan["leak_count"] for scan in scans.values()),
        "failures": failures(rows),
        "per_document": rows,
    }


def _show(value) -> str:
    return ",".join(value) or "(none)" if isinstance(value, list) else str(value)


def print_report(report: dict):
    mark = {True: "✓", False: "✗"}

    print("PER DOCUMENT")
    for row in report["per_document"]:
        if row["missing"]:
            print(f"  {row['document_id']}  ✗ no result")
            continue
        parts = []
        for check in CHECKS:
            exp, act = _show(row["expected"][check]), _show(row["actual"][check])
            ok = row["match"][check]
            parts.append(f"{check}: {exp} {mark[ok]}" if ok else f"{check}: expected {exp} / got {act} {mark[ok]}")
        print(f"  {row['document_id']}  " + " | ".join(parts))

    print("\nSUMMARY")
    for check, acc in report["accuracy"].items():
        print(f"  {check + ' accuracy:':<24}{acc['correct']}/{acc['total']} ({acc['percent']}%)")
    print(f"  note: {report['tool_comparison_note']}")
    if report["unlabeled_results"]:
        print(f"  results without a label (ignored): {', '.join(report['unlabeled_results'])}")

    den = report["policy_denials"]
    print(f"  policy denials:         {den['count']}")
    for d in den["by_tool_and_reason"]:
        print(f"    {d['count']} x {d['tool']}: {d['reason']}")
    print(f"  total tokens:           {report['total_tokens']}")
    print(f"  total LLM cost:         ${report['total_cost_usd']:.4f}")
    print(f"  mode:                   {report['mode']}")

    print("\nPHI LEAK SCAN")
    print(f"  PHI values + variants checked: {report['phi_values_checked']}")
    for name, scan in report["phi_leak_scan"].items():
        print(f"  {name:<22} lines scanned: {scan['lines_scanned']:<5} leaks: {scan['leak_count']}")
        for leak in scan["leaks"]:
            # Field type and where - never the value.
            print(f"      line {leak['line']}: correlation_id={leak['correlation_id']} field={leak['field']}")
    if report["phi_leak_scan"]["model_requests.jsonl"]["lines_scanned"] == 0:
        print("  WARNING: model_requests.jsonl is empty or missing - the leak scan proved nothing.")

    print("\nFAILURES EXPLAINED")
    if not report["failures"]:
        print("  none")
    for f in report["failures"]:
        if f["field"] == "all":
            print(f"  {f['document_id']}: {f['detail']}")
        else:
            print(f"  {f['document_id']}: {f['field']} expected {_show(f['expected'])}, got {_show(f['actual'])}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the latest run and scan logs for PHI.")
    parser.add_argument("--labels", default=str(LABELS_PATH))
    parser.add_argument("--logs-dir", default=str(LOGS_DIR))
    parser.add_argument("--report", default=str(REPORT_PATH))
    args = parser.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8")  # so ✓/✗ print on Windows
    except AttributeError:
        pass  # stdout was replaced (e.g. by a test); nothing to do

    report = build_report(Path(args.labels), Path(args.logs_dir))
    print_report(report)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved to {args.report}")

    # Any PHI in any scanned log fails the evaluation.
    return 1 if report["total_leaks"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
