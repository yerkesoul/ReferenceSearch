"""
pattern_analysis.py

Loads success_cases.json and failed_cases.json produced by baseline_nlp.py,
runs a suite of pattern detectors against every paragraph's full text, and
outputs a Pattern Recognition Report classifying each paragraph into:

  GREEN  -- low-risk, regex handles these reliably
  RED    -- high-risk, regex is known to struggle here

Usage:
    python pattern_analysis.py
    python pattern_analysis.py --input-dir output/ --output output/pattern_report.json
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict


# ============================================================================
# Pattern detectors
# Each detector returns a (flag_colour, label, evidence) tuple when it fires,
# or None when it does not apply.
# ============================================================================

@dataclass
class Detection:
    colour:   str        # "GREEN" or "RED"
    label:    str        # short name for the pattern category
    evidence: list[str]  # the actual substrings / matches that triggered it


# ---------------------------------------------------------------------------
# GREEN detectors
# ---------------------------------------------------------------------------

# 1. Purely descriptive: no extracted labels AND ground truth is empty
def detect_purely_descriptive(text: str, case: dict) -> Detection | None:
    if not case["extracted_labels"] and not case["ground_truth_ids"]:
        return Detection("GREEN", "purely_descriptive", [])
    return None


# 2. Explicit numeric section marker resolved cleanly (no FP/FN)
_EXPLICIT_SECTION = re.compile(
    r"\b(?:sub-?)?paragraphs?\s+\d+(?:\.\d+)+|"
    r"\bparas?\.?\s+\d+(?:\.\d+)+|"
    r"\b(?:sections?|clauses?)\s+\d+(?:\.\d+)+",
    re.IGNORECASE,
)
def detect_explicit_section_ref(text: str, case: dict) -> Detection | None:
    hits = _EXPLICIT_SECTION.findall(text)
    if hits and not case["false_positives"] and not case["false_negatives"]:
        return Detection("GREEN", "explicit_section_reference", hits[:5])
    return None


# 3. Explicit Annex / Appendix marker resolved cleanly
_EXPLICIT_ANNEX = re.compile(
    r"\bAnnex(?:ure)?\s+(?:\d+|[IVXLCDM]+|[A-Z])\b|"
    r"\bAppendix\s+(?:\d+|[IVXLCDM]+|[A-Z])\b",
    re.IGNORECASE,
)
def detect_explicit_annex_ref(text: str, case: dict) -> Detection | None:
    hits = _EXPLICIT_ANNEX.findall(text)
    if hits and not case["false_positives"] and not case["false_negatives"]:
        return Detection("GREEN", "explicit_annex_reference", hits[:5])
    return None


# 4. Explicit Table / Figure marker resolved cleanly
_EXPLICIT_TABLE = re.compile(r"\b(?:Table|Figure)\s+\d+(?:\.\d+)?\b", re.IGNORECASE)
def detect_explicit_table_ref(text: str, case: dict) -> Detection | None:
    hits = _EXPLICIT_TABLE.findall(text)
    if hits and not case["false_positives"] and not case["false_negatives"]:
        return Detection("GREEN", "explicit_table_figure_reference", hits[:5])
    return None


# ---------------------------------------------------------------------------
# RED detectors
# ---------------------------------------------------------------------------

# 5. Numeric range references  ("paragraphs 4. to 7.", "4.2 to 4.5")
_RANGE = re.compile(
    r"\b(?:paragraphs?|paras?|sections?|clauses?)\s+"
    r"\d+(?:\.\d+)*\.?\s+(?:to|through|and)\s+\d+(?:\.\d+)*\.?|"
    r"\b\d+(?:\.\d+)+\s+(?:to|through)\s+\d+(?:\.\d+)+",
    re.IGNORECASE,
)
def detect_range_reference(text: str, case: dict) -> Detection | None:
    hits = _RANGE.findall(text)
    if hits:
        return Detection("RED", "range_reference", hits[:5])
    return None


# 6. Relative / anaphoric references
_RELATIVE = re.compile(
    r"\b(?:the\s+)?(?:preceding|following|above|below|previous|next|"
    r"aforementioned|foregoing|current|present)\s+"
    r"(?:paragraph|section|clause|annex|article|sub-?paragraph|requirement)\b|"
    r"\bthis\s+(?:paragraph|section|clause|annex|article)\b",
    re.IGNORECASE,
)
def detect_relative_reference(text: str, case: dict) -> Detection | None:
    hits = _RELATIVE.findall(text)
    if hits:
        return Detection("RED", "relative_reference", hits[:5])
    return None


# 7. Capitalised defined terms (Title Case words that are NOT standard labels)
_DEFINED_TERM = re.compile(
    r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,3})\b"
)
_IGNORE_DEFINED = re.compile(
    r"^(?:Annex|Annex(?:ure)|Appendix|Table|Figure|"
    r"The|This|These|That|Those|In|Of|For|With|And|Or|But|"
    r"Bearing|Noting|Recommends|Desiring)$",
    re.IGNORECASE,
)
def detect_defined_terms(text: str, case: dict) -> Detection | None:
    candidates = []
    for m in _DEFINED_TERM.finditer(text):
        word = m.group(1)
        # Skip if it's one of the known structural labels or common sentence starters
        if not _IGNORE_DEFINED.match(word):
            candidates.append(word)
    if candidates and (case["false_positives"] or case["unresolved_labels"]):
        return Detection("RED", "capitalised_defined_term", list(dict.fromkeys(candidates))[:8])
    return None


# 8. External document references
_EXTERNAL_DOC = re.compile(
    r"\b(?:UN\s+Regulation|ECE(?:/TRANS)?|ISO\s+\d+|IEC\s+\d+|"
    r"OECD|SAE\s+[A-Z]?\d+|Council\s+Directive|Commission\s+Regulation|"
    r"Directive\s+\d+/\d+|Regulation\s+(?:No\.?\s*)?\d+(?:/\d+)?|"
    r"Agreement\s+(?:of|concerning|on)|Convention\s+on\b|"
    r"Resolution\s+(?:No\.?)?\s*\d+|Special\s+Resolution)",
    re.IGNORECASE,
)
def detect_external_document(text: str, case: dict) -> Detection | None:
    hits = _EXTERNAL_DOC.findall(text)
    if hits:
        return Detection("RED", "external_document_reference", list(dict.fromkeys(hits))[:5])
    return None


# 9. Glossary / definition section references
_GLOSSARY = re.compile(
    r"\b(?:glossary|definitions?\s+(?:section|chapter|part)|"
    r"as\s+defined\s+in|within\s+the\s+meaning\s+of|"
    r"has\s+the\s+meaning\s+(?:given|assigned)|"
    r"shall\s+(?:have\s+the\s+)?meaning)\b",
    re.IGNORECASE,
)
def detect_glossary_reference(text: str, case: dict) -> Detection | None:
    hits = _GLOSSARY.findall(text)
    if hits:
        return Detection("RED", "glossary_or_definition_reference", hits[:5])
    return None


# 10. Implicit self-contained reference (a single bare number extracted as a label
#     but with nothing around it to confirm it is a cross-reference)
_BARE_NUMBER = re.compile(r"(?<!\w)(\d{1,2})(?!\w|\.)")
def detect_bare_number_false_positive(text: str, case: dict) -> Detection | None:
    if case["false_positives"]:
        # Check if any unresolved label or FP came from a bare number pattern
        bare = [l for l in case.get("unresolved_labels", []) if re.fullmatch(r"\d{1,2}", l)]
        if bare:
            return Detection("RED", "bare_number_false_positive", bare[:5])
    return None


# ============================================================================
# Detector registry
# ============================================================================

GREEN_DETECTORS = [
    detect_purely_descriptive,
    detect_explicit_section_ref,
    detect_explicit_annex_ref,
    detect_explicit_table_ref,
]

RED_DETECTORS = [
    detect_range_reference,
    detect_relative_reference,
    detect_defined_terms,
    detect_external_document,
    detect_glossary_reference,
    detect_bare_number_false_positive,
]


# ============================================================================
# Analysis engine
# ============================================================================

@dataclass
class AnalysedParagraph:
    paragraph_id:   str
    source:         str          # "success" or "failure"
    error_type:     str
    text_snippet:   str
    green_flags:    list[Detection] = field(default_factory=list)
    red_flags:      list[Detection] = field(default_factory=list)

    @property
    def overall_colour(self) -> str:
        """RED beats GREEN. A paragraph with any red flag is RED overall."""
        if self.red_flags:
            return "RED"
        if self.green_flags:
            return "GREEN"
        return "UNCLASSIFIED"


def analyse_case(case: dict, source: str) -> AnalysedParagraph:
    text = case.get("full_text") or case.get("text_snippet", "")
    ap = AnalysedParagraph(
        paragraph_id = case["paragraph_id"],
        source       = source,
        error_type   = case.get("error_type", "unknown"),
        text_snippet = case.get("text_snippet", text[:200]),
    )
    for detector in GREEN_DETECTORS:
        result = detector(text, case)
        if result:
            ap.green_flags.append(result)
    for detector in RED_DETECTORS:
        result = detector(text, case)
        if result:
            ap.red_flags.append(result)
    return ap


def run_analysis(
    success_cases: list[dict],
    failed_cases:  list[dict],
) -> list[AnalysedParagraph]:
    results = []
    for case in success_cases:
        results.append(analyse_case(case, "success"))
    for case in failed_cases:
        results.append(analyse_case(case, "failure"))
    return results


# ============================================================================
# Report generation
# ============================================================================

def build_report(results: list[AnalysedParagraph]) -> dict:
    """Produce the structured JSON report."""
    green_paragraphs = [r for r in results if r.overall_colour == "GREEN"]
    red_paragraphs   = [r for r in results if r.overall_colour == "RED"]
    unclassified     = [r for r in results if r.overall_colour == "UNCLASSIFIED"]

    # Count red-flag categories
    red_category_counts: dict[str, int] = defaultdict(int)
    for r in red_paragraphs:
        for flag in r.red_flags:
            red_category_counts[flag.label] += 1

    # Correlation: how often does each red-flag category appear in failures vs successes?
    red_correlation: dict[str, dict] = defaultdict(lambda: {"in_failures": 0, "in_successes": 0})
    for r in results:
        for flag in r.red_flags:
            key = "in_failures" if r.source == "failure" else "in_successes"
            red_correlation[flag.label][key] += 1

    def serialise(r: AnalysedParagraph) -> dict:
        return {
            "paragraph_id":  r.paragraph_id,
            "source":        r.source,
            "error_type":    r.error_type,
            "text_snippet":  r.text_snippet,
            "overall_colour": r.overall_colour,
            "green_flags": [{"label": f.label, "evidence": f.evidence} for f in r.green_flags],
            "red_flags":   [{"label": f.label, "evidence": f.evidence} for f in r.red_flags],
        }

    return {
        "summary": {
            "total_analysed":        len(results),
            "green_count":           len(green_paragraphs),
            "red_count":             len(red_paragraphs),
            "unclassified_count":    len(unclassified),
            "red_category_counts":   dict(red_category_counts),
            "red_flag_correlation":  {k: dict(v) for k, v in red_correlation.items()},
        },
        "green_paragraphs": [serialise(r) for r in green_paragraphs],
        "red_paragraphs":   [serialise(r) for r in red_paragraphs],
        "unclassified":     [serialise(r) for r in unclassified],
    }


def print_pattern_report(report: dict) -> None:
    s = report["summary"]
    print("\n" + "=" * 72)
    print("  PATTERN RECOGNITION REPORT")
    print("=" * 72)
    print(f"  Total analysed    : {s['total_analysed']}")
    print(f"  GREEN paragraphs  : {s['green_count']}")
    print(f"  RED paragraphs    : {s['red_count']}")
    print(f"  Unclassified      : {s['unclassified_count']}")
    print()
    print("  Red-flag category breakdown:")
    for label, count in sorted(s["red_category_counts"].items(), key=lambda x: -x[1]):
        corr = s["red_flag_correlation"].get(label, {})
        print(f"    {label:<40s}  total={count:>4}  "
              f"(failures={corr.get('in_failures', 0)}, "
              f"successes={corr.get('in_successes', 0)})")
    print("=" * 72)

    # Print a few illustrative examples per red category
    red_examples: dict[str, list] = defaultdict(list)
    for p in report["red_paragraphs"]:
        for flag in p["red_flags"]:
            red_examples[flag["label"]].append((p["source"], p["text_snippet"], flag["evidence"]))

    print("\n  Sample RED-flag cases (up to 3 per category):\n")
    sep = "-" * 72
    for label, examples in red_examples.items():
        print(sep)
        print(f"  Category: {label}")
        for source, snippet, evidence in examples[:3]:
            print(f"    [{source.upper()}] {snippet[:120]}")
            print(f"    Evidence: {evidence[:3]}")
        print()
    print(sep)


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pattern Recognition Report generator.")
    parser.add_argument("--input-dir", default="output/")
    parser.add_argument("--output",    default="output/pattern_report.json")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)

    with (in_dir / "success_cases.json").open(encoding="utf-8") as fh:
        success_data = json.load(fh)
    with (in_dir / "failed_cases.json").open(encoding="utf-8") as fh:
        failure_data = json.load(fh)

    success_cases = success_data.get("success_cases", [])
    failed_cases  = failure_data.get("failed_cases",  [])

    print(f"[pattern_analysis] Loaded {len(success_cases)} successes, "
          f"{len(failed_cases)} failures.")

    results = run_analysis(success_cases, failed_cases)
    report  = build_report(results)

    print_pattern_report(report)

    with Path(args.output).open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print(f"\n[pattern_analysis] Full report saved to '{args.output}'.")
