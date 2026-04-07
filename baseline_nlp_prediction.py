"""
baseline_nlp_prediction.py

Reads data/test_data.json, extracts paragraph references using the regex
baseline, resolves them to UUIDs, and writes the populated document to
output/test_predictions.json with targetIds filled in.

Usage:
    python baseline_nlp_prediction.py
"""

import json
import re
from pathlib import Path

from indexer import build_index

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INPUT_PATH  = Path("data/test_data.json")
OUTPUT_PATH = Path("output/test_predictions.json")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reference-extraction patterns
# ---------------------------------------------------------------------------

def _norm_section(m: re.Match) -> str:
    return m.group("label").rstrip(".")

def _norm_annex(m: re.Match) -> str:
    return re.sub(r"\s+", " ", m.group("label").strip())

def _norm_table(m: re.Match) -> str:
    return re.sub(r"\s+", " ", m.group("label").strip())


REFERENCE_PATTERNS: list[tuple[str, callable]] = [
    (r"\b(?:sub-?)?paragraphs?\s+(?P<label>\d+(?:\.\d+){0,4})\.?",                _norm_section),
    (r"\bparas?\.?\s+(?P<label>\d+(?:\.\d+){0,4})\.?",                             _norm_section),
    (r"\b(?:sections?|clauses?|points?|items?)\s+(?P<label>\d+(?:\.\d+){0,4})\.?", _norm_section),
    (r"(?<![.\d])(?P<label>\d+(?:\.\d+){2,4})\.?(?!\d)",                           _norm_section),
    (r"\b(?P<label>Annex(?:ure)?\s+(?:\d+|[IVXLCDM]+|[A-Z]))(?=[,.\s;]|$)",       _norm_annex),
    (r"\b(?P<label>Appendix\s+(?:\d+|[IVXLCDM]+|[A-Z]))(?=[,.\s;]|$)",            _norm_annex),
    (r"\b(?P<label>Table\s+\d+(?:\.\d+)?)(?=[,.\s;]|$)",                           _norm_table),
    (r"\b(?P<label>Figure\s+\d+(?:\.\d+)?)(?=[,.\s;]|$)",                          _norm_table),
]


def extract_references(text: str) -> list[str]:
    found, seen = [], set()
    for pattern, normaliser in REFERENCE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            label = normaliser(m)
            if label not in seen:
                seen.add(label)
                found.append(label)
    return found


def resolve_labels(labels: list[str], index: dict[str, str]) -> set[str]:
    return {index[l] for l in labels if l in index}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
index = build_index(str(INPUT_PATH))

with INPUT_PATH.open(encoding="utf-8") as fh:
    data = json.load(fh)

paragraphs = data.get("paragraphLinks", [])
total      = len(paragraphs)
filled     = 0

print(f"Processing {total} paragraphs...")

populated = []
for item in paragraphs:
    uid           = item["id"]
    text          = item.get("text", "")
    labels        = extract_references(text)
    predicted_ids = resolve_labels(labels, index)
    predicted_ids.discard(uid)   # never link a paragraph to itself

    if predicted_ids:
        filled += 1

    populated.append({**item, "targetIds": sorted(predicted_ids)})

output = {**data, "paragraphLinks": populated}
with OUTPUT_PATH.open("w", encoding="utf-8") as fh:
    json.dump(output, fh, indent=2, ensure_ascii=False)

print(f"Paragraphs with at least one link : {filled} / {total}")
print(f"Predictions saved to '{OUTPUT_PATH}'.")
