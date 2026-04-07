"""
indexer.py

Parses evaluation_data.json and builds a label -> UUID index.

Key design decisions:
  - All pattern matching is centralised in LABEL_PATTERNS (most-specific first).
  - `extract_label` is the single source of truth — no separate annex-header detector.
  - When kind == "annex", current_annex is updated to the full label, including
    any "- Appendix N" suffix, so sub-labels get a unique prefix.
  - Dots are required after bare numbers to skip footnotes.
  - Defined terms in quotes share the UUID of their parent section.
"""

import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Label patterns — order matters, most specific first.
# ---------------------------------------------------------------------------
LABEL_PATTERNS = [
    # Annex + appendix (with or without number): most specific first.
    # Uses lookahead instead of \b to avoid subtle word-boundary edge cases.
    (r"^(Annex(?:ure)?\s+(?:\d+|[IVXLCDM]+|[A-Z])\s*[-\u2013\u2014]\s*Appendix(?:\s+\d+)?)(?=[\s,.]|$)",
     "annex"),
    # Plain annex: "Annex 3", "Annex III", "Annex A"
    (r"^(Annex(?:ure)?\s+(?:\d+|[IVXLCDM]+|[A-Z]))(?=[\s,.]|$)",                            "annex"),

    (r"^(Appendix\s+(?:\d+|[IVXLCDM]+|[A-Z]))(?=[\s,.]|$)",                                  "appendix"),
    (r"^(Table\s+\d+(?:\.\d+)?)(?=[\s,.]|$)",                                                "table"),

    # Figure with lettered sub-part must come before plain figure.
    (r"^(Figure\s+\d+(?:\.\d+)?\s*\([a-zA-Z]\))(?=[\s,.]|$)",                               "figure"),
    (r"^(Figure\s+\d+(?:\.\d+)?)(?=[\s,.]|$)",                                               "figure"),

    (r"^(Schedule\s+(?:\d+|[IVXLCDM]+|[A-Z]))(?=[\s,.]|$)",                                  "schedule"),
    # Numbered section — dot is REQUIRED to skip footnotes like "1 TRANS/WP.29/..."
    (r"^(\d+(?:\.\d+){0,4})\.\s",                                                             "section"),
    # Roman numeral section headers: "I.", "II.", "III.", "IV.", "V." etc.
    (r"^((?:I{1,3}|IV|VI{0,3}|IX|XI{0,3}|XIV|XV|XVI{0,3}|XIX|XX))\.\s",                     "roman"),
    # Single letter section headers: "A.", "B.", etc.
    (r"^([A-Z])\.\s",                                                                          "letter"),
    (r"^(Preamble)\b",                                                                         "named"),
    (r"^(Introduction)\b",                                                                     "named"),
    (r"^(Scope)\b",                                                                            "named"),
    (r"^(Definitions?)\b",                                                                     "named"),
    (r"^(General\s+[Pp]rovisions?)\b",                                                        "named"),
    (r"^(Bibliography)\b",                                                                     "named"),
]

DEFINED_TERM_PATTERN = re.compile(
    r'^(\d+(?:\.\d+){0,4})\.\s+'
    r'[\u201c\u201f\u0022"]'
    r'([^"\u201d\u201c\u201f]+)'
    r'[\u201d\u0022"]'
    r'\s*(?:means?|:)?',
    re.IGNORECASE
)

_STRUCTURAL_PREFIX = re.compile(
    r"^(\d+(?:\.\d+)*|Annex|Annexure|Appendix|Table|Figure|Schedule"
    r"|Preamble|Introduction|Scope|Definitions?|General|Bibliography)",
    re.IGNORECASE
)


def extract_label(text: str) -> tuple[str | None, str]:
    text = text.strip()
    for pattern, kind in LABEL_PATTERNS:
        m = re.match(pattern, text, re.IGNORECASE)
        if m:
            return m.group(1).strip(), kind
    return None, ""


def extract_defined_term(text: str) -> str | None:
    m = DEFINED_TERM_PATTERN.match(text.strip())
    return m.group(2).strip() if m else None


def build_index(data_path: str | Path = "evaluation_data.json") -> dict[str, str]:
    data_path = Path(data_path)
    with data_path.open(encoding="utf-8") as fh:
        data = json.load(fh)

    index: dict[str, str] = {}
    skipped = 0
    terms_added = 0
    current_annex: str | None = None

    for item in data.get("paragraphLinks", []):
        uuid = item.get("id", "")
        text = item.get("text", "")

        label, kind = extract_label(text)
        if label is None:
            skipped += 1
            continue

        # ------------------------------------------------------------------
        # When we hit any annex header (including "Annex 4 - Appendix 1"),
        # update the running context so sub-labels get the right prefix.
        # ------------------------------------------------------------------
        if kind == "annex":
            current_annex = label
            storage_key = label
        elif current_annex and kind in ("section", "named", "appendix", "table", "figure",
                                         "schedule", "roman", "letter"):
            storage_key = f"{current_annex}::{label}"
        else:
            storage_key = label

        if storage_key in index:
            print(f"[WARN] Duplicate key '{storage_key}' — keeping {index[storage_key]}, ignoring {uuid}")
        else:
            index[storage_key] = uuid

        term = extract_defined_term(text)
        if term:
            if term in index:
                print(f"[WARN] Duplicate term '{term}' — keeping {index[term]}, ignoring {uuid}")
            else:
                index[term] = uuid
                terms_added += 1

    print(
        f"[indexer] Built index with {len(index)} entries "
        f"({skipped} paragraphs skipped, {terms_added} defined terms added)."
    )
    return index


def save_index(index: dict[str, str], out_path: str | Path = "data/paragraph_index.json") -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2, ensure_ascii=False)
    print(f"[indexer] Index saved to '{out_path}'.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build a label-to-UUID index from evaluation_data.json.")
    parser.add_argument("--input",  default="data/evaluation_data.json")
    parser.add_argument("--output", default="data/paragraph_index.json")
    args = parser.parse_args()

    idx = build_index(args.input)
    save_index(idx, args.output)

    print("\n--- Sample entries ---")
    for label, uid in list(idx.items())[:15]:
        print(f"  {label!r:40s}  ->  {uid}")
