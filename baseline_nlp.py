"""
baseline_nlp.py

Uses Regex + light NLP to extract paragraph references from each item's 'text'
field, resolves them to UUIDs via the indexer, then compares the result against
the ground-truth targetIds.

A detailed failure report is written to failed_cases.json and printed to stdout.

Usage:
    python baseline_nlp.py
    python baseline_nlp.py --input evaluation_data.json --output failed_cases.json
"""

import json
import re
from collections import defaultdict
from pathlib import Path

from indexer import build_index  # reuses the same label-extraction logic


# ---------------------------------------------------------------------------
# Reference-extraction patterns
# Each tuple is  (regex, normaliser_function)
# The normaliser converts the raw match string into a canonical label that
# matches what indexer.py stores (e.g. "paragraph 5.2.1" -> "5.2.1").
# ---------------------------------------------------------------------------

def _norm_section(m: re.Match) -> str:
    """Strip a trailing dot if present."""
    return m.group("label").rstrip(".")

def _norm_annex(m: re.Match) -> str:
    raw = m.group("label").strip()
    # normalise spacing: "Annex  3" -> "Annex 3"
    return re.sub(r"\s+", " ", raw)

def _norm_table(m: re.Match) -> str:
    return re.sub(r"\s+", " ", m.group("label").strip())


REFERENCE_PATTERNS: list[tuple[str, callable]] = [
    # --- Numbered sections ---
    # "paragraph 5.2.1", "paragraphs 5.2 and 5.2.3", "sub-paragraph 5.2.1.1"
    (
        r"\b(?:sub-?)?paragraphs?\s+(?P<label>\d+(?:\.\d+){0,4})\.?",
        _norm_section,
    ),
    # "para. 5.2", "paras. 5.2 and 5.3"
    (
        r"\bparas?\.?\s+(?P<label>\d+(?:\.\d+){0,4})\.?",
        _norm_section,
    ),
    # Bare section number when preceded by "section", "clause", "point", "item"
    (
        r"\b(?:sections?|clauses?|points?|items?)\s+(?P<label>\d+(?:\.\d+){0,4})\.?",
        _norm_section,
    ),
    # Standalone dotted number: captures things like "(see 5.2.1)" or "in 5.2.1."
    # Only match when surrounded by non-alphanumeric context to reduce false positives.
    (
        r"(?<![.\d])(?P<label>\d+(?:\.\d+){2,4})\.?(?!\d)",
        _norm_section,
    ),

    # --- Annex / Appendix ---
    # "Annex 3", "Annex III", "Annex B", "Annexure 2", "Appendix A"
    (
        r"\b(?P<label>Annex(?:ure)?\s+(?:\d+|[IVXLCDM]+|[A-Z]))(?=[,.\s;]|$)",
        _norm_annex,
    ),
    (
        r"\b(?P<label>Appendix\s+(?:\d+|[IVXLCDM]+|[A-Z]))(?=[,.\s;]|$)",
        _norm_annex,
    ),

    # --- Table / Figure ---
    (
        r"\b(?P<label>Table\s+\d+(?:\.\d+)?)(?=[,.\s;]|$)",
        _norm_table,
    ),
    (
        r"\b(?P<label>Figure\s+\d+(?:\.\d+)?)(?=[,.\s;]|$)",
        _norm_table,
    ),
]


def extract_references(text: str) -> list[str]:
    """
    Return a deduplicated list of canonical labels found in *text*.
    Order is preserved (first occurrence wins for deduplication).
    """
    found: list[str] = []
    seen: set[str] = set()

    for pattern, normaliser in REFERENCE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            label = normaliser(m)
            if label not in seen:
                seen.add(label)
                found.append(label)

    return found


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def resolve_labels(labels: list[str], index: dict[str, str]) -> tuple[set[str], list[str]]:
    """
    Map canonical labels to UUIDs using *index*.

    Returns:
        resolved_ids  -- set of UUIDs that were found in the index
        unresolved    -- labels that had no match in the index
    """
    resolved: set[str] = set()
    unresolved: list[str] = []
    for label in labels:
        uid = index.get(label)
        if uid:
            resolved.add(uid)
        else:
            unresolved.append(label)
    return resolved, unresolved


def evaluate(
    data: dict,
    index: dict[str, str],
) -> tuple[list[dict], list[dict], dict]:
    """
    Run the baseline over every paragraph and return:
        failed_cases   -- list of dicts describing each mismatch
        success_cases  -- list of dicts for perfect matches
        summary        -- high-level stats
    """
    paragraphs = data.get("paragraphLinks", [])

    total = len(paragraphs)
    perfect = 0
    failed_cases: list[dict] = []
    success_cases: list[dict] = []

    # Aggregate stats for error-type breakdown
    error_counts: dict[str, int] = defaultdict(int)

    for item in paragraphs:
        uid       = item["id"]
        text      = item.get("text", "")
        truth_set = set(item.get("targetIds", []))

        # Run the NLP extractor
        raw_labels     = extract_references(text)
        predicted_ids, unresolved = resolve_labels(raw_labels, index)

        # A paragraph's own label appears at the start of its text, so the
        # extractor will always pick it up and resolve it to the paragraph's
        # own UUID.  That is never a valid cross-reference, so remove it.
        predicted_ids.discard(uid)

        # --- Compare ---
        if predicted_ids == truth_set:
            perfect += 1
            success_cases.append({
                "paragraph_id":    uid,
                "text_snippet":    text[:200].strip() + ("..." if len(text) > 200 else ""),
                "error_type":      "perfect",
                "extracted_labels":  raw_labels,
                "unresolved_labels": unresolved,
                "predicted_ids":   sorted(predicted_ids),
                "ground_truth_ids": sorted(truth_set),
                "false_positives": [],
                "false_negatives": [],
            })
            continue

        # Compute per-case diagnostics
        false_positives = predicted_ids - truth_set   # predicted but not in ground truth
        false_negatives = truth_set - predicted_ids   # in ground truth but not predicted

        # Classify the dominant error type for the summary
        if truth_set and not predicted_ids:
            error_type = "complete_miss"        # nothing was found at all
        elif not truth_set and predicted_ids:
            error_type = "spurious_extraction"  # extracted refs when there are none
        elif false_positives and not false_negatives:
            error_type = "over_extraction"
        elif false_negatives and not false_positives:
            error_type = "under_extraction"
        else:
            error_type = "mixed"

        error_counts[error_type] += 1

        failed_cases.append({
            "paragraph_id":    uid,
            "text_snippet":    text[:200].strip() + ("..." if len(text) > 200 else ""),
            "error_type":      error_type,
            "extracted_labels":  raw_labels,
            "unresolved_labels": unresolved,
            "predicted_ids":   sorted(predicted_ids),
            "ground_truth_ids": sorted(truth_set),
            "false_positives": sorted(false_positives),
            "false_negatives": sorted(false_negatives),
        })

    failed = len(failed_cases)
    summary = {
        "total_paragraphs":   total,
        "perfect_matches":    perfect,
        "failed_paragraphs":  failed,
        "accuracy_pct":       round(100 * perfect / total, 2) if total else 0,
        "error_type_counts":  dict(error_counts),
    }
    return failed_cases, success_cases, summary


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def print_report(failed_cases: list[dict], summary: dict) -> None:
    sep = "-" * 72

    print("\n" + "=" * 72)
    print("  BASELINE NLP EVALUATION REPORT")
    print("=" * 72)
    print(f"  Total paragraphs   : {summary['total_paragraphs']}")
    print(f"  Perfect matches    : {summary['perfect_matches']}")
    print(f"  Failed paragraphs  : {summary['failed_paragraphs']}")
    print(f"  Accuracy           : {summary['accuracy_pct']} %")
    print()
    print("  Error-type breakdown:")
    for etype, count in summary.get("error_type_counts", {}).items():
        print(f"    {etype:<25s}: {count}")
    print("=" * 72)

    if not failed_cases:
        print("  No failures. Perfect score!")
        return

    print(f"\n  Showing all {len(failed_cases)} failed cases:\n")

    for i, case in enumerate(failed_cases, 1):
        print(sep)
        print(f"  [{i}] Paragraph ID : {case['paragraph_id']}")
        print(f"      Error type   : {case['error_type']}")
        print(f"      Snippet      : {case['text_snippet']}")
        print()
        print(f"      Extracted labels    : {case['extracted_labels']}")
        print(f"      Unresolved labels   : {case['unresolved_labels']}")
        print()
        print(f"      Predicted IDs       : {case['predicted_ids']}")
        print(f"      Ground-truth IDs    : {case['ground_truth_ids']}")
        print()
        print(f"      False positives (over-predicted)  : {case['false_positives']}")
        print(f"      False negatives (missed)          : {case['false_negatives']}")

    print(sep)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Baseline NLP reference extractor and evaluator."
    )
    parser.add_argument("--input",  default="data/evaluation_data.json", help="Path to the JSON file.")
    parser.add_argument("--output", default="failed_cases.json",    help="Where to save the failure report.")
    args = parser.parse_args()

    # 1. Build the label->UUID index
    index = build_index(args.input)

    # 2. Load data and run evaluation
    with Path(args.input).open(encoding="utf-8") as fh:
        data = json.load(fh)

    failed_cases, success_cases, summary = evaluate(data, index)

    # 3. Print human-readable report
    print_report(failed_cases, summary)

    # 4. Save machine-readable failure report
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    failed_path = output_dir / "failed_cases.json"
    with failed_path.open("w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "failed_cases": failed_cases}, fh, indent=2, ensure_ascii=False)

    # 5. Save success cases for pattern_analysis.py
    success_path = output_dir / "success_cases.json"
    with success_path.open("w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "success_cases": success_cases}, fh, indent=2, ensure_ascii=False)

    print(f"\n[baseline_nlp] Failure report saved to '{failed_path}'.")
    print(f"[baseline_nlp] Success cases saved  to '{success_path}'.")