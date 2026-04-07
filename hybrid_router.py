"""
hybrid_router.py

Traffic-cop script that routes each paragraph to either:
  - the fast regex baseline  (GREEN paragraphs)
  - the LLM via AWS Bedrock  (RED / UNCLASSIFIED paragraphs)

Saves all predictions to output/hybrid_predictions.json.
"""

import json
import re
import time
from pathlib import Path

from config import bedrock_client, BEDROCK_MODEL_ID, MAX_TOKENS, TEMPERATURE

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
EVAL_DATA_PATH      = Path("data/evaluation_data.json")
LOW_ACC_INDEX_PATH  = Path("data/paragraph_index.json")
PROMPT_TEMPLATE_PATH = Path("prompts/eval_prompt.txt")
OUTPUT_PATH         = Path("output/hybrid_predictions.json")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load assets
# ---------------------------------------------------------------------------
with EVAL_DATA_PATH.open(encoding="utf-8") as fh:
    eval_data = json.load(fh)

with LOW_ACC_INDEX_PATH.open(encoding="utf-8") as fh:
    low_acc_index: dict[str, str] = json.load(fh)

with PROMPT_TEMPLATE_PATH.open(encoding="utf-8") as fh:
    PROMPT_TEMPLATE = fh.read()

paragraphs = eval_data.get("paragraphLinks", [])

# ---------------------------------------------------------------------------
# RED-flag triggers  (any match -> route to LLM)
# ---------------------------------------------------------------------------
RED_FLAG_PATTERNS = [
    re.compile(r'\bparagraphs\b', re.IGNORECASE),         # plural references
    re.compile(r'\d+\s+to\s+\d+', re.IGNORECASE),         # numeric ranges
    re.compile(r'\bto\s+\d+\b', re.IGNORECASE),           # trailing range end
    re.compile(r'\bannex\s+to\b', re.IGNORECASE),         # vague annex refs
    re.compile(r'\bthe\s+annex\b', re.IGNORECASE),        # implicit annex ref
    re.compile(r'\bthis\s+(?:resolution|regulation)\b', re.IGNORECASE),
    re.compile(r'\bhereinafter\b', re.IGNORECASE),
    re.compile(r'\bsaid\s+(?:paragraph|section|annex)\b', re.IGNORECASE),
]

# GREEN: only simple, explicit section/annex patterns that the baseline handles well
GREEN_PATTERN = re.compile(
    r'\b(?:paragraph|para\.?|section|clause|Annex)\s+\d+(?:\.\d+)*\b',
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Regex baseline (mirrors baseline_nlp.py logic, self-ref excluded there)
# ---------------------------------------------------------------------------
BASELINE_REFERENCE_PATTERNS: list[tuple[re.Pattern, callable]] = [
    (
        re.compile(r"\b(?:sub-?)?paragraphs?\s+(?P<label>\d+(?:\.\d+){0,4})\.?", re.IGNORECASE),
        lambda m: m.group("label").rstrip("."),
    ),
    (
        re.compile(r"\bparas?\.?\s+(?P<label>\d+(?:\.\d+){0,4})\.?", re.IGNORECASE),
        lambda m: m.group("label").rstrip("."),
    ),
    (
        re.compile(r"\b(?:sections?|clauses?|points?|items?)\s+(?P<label>\d+(?:\.\d+){0,4})\.?", re.IGNORECASE),
        lambda m: m.group("label").rstrip("."),
    ),
    (
        re.compile(r"(?<![.\d])(?P<label>\d+(?:\.\d+){2,4})\.?(?!\d)"),
        lambda m: m.group("label").rstrip("."),
    ),
    (
        re.compile(r"\b(?P<label>Annex(?:ure)?\s+(?:\d+|[IVXLCDM]+|[A-Z]))(?=[,.\s;]|$)", re.IGNORECASE),
        lambda m: re.sub(r"\s+", " ", m.group("label").strip()),
    ),
    (
        re.compile(r"\b(?P<label>Table\s+\d+(?:\.\d+)?)(?=[,.\s;]|$)", re.IGNORECASE),
        lambda m: re.sub(r"\s+", " ", m.group("label").strip()),
    ),
    (
        re.compile(r"\b(?P<label>Figure\s+\d+(?:\.\d+)?)(?=[,.\s;]|$)", re.IGNORECASE),
        lambda m: re.sub(r"\s+", " ", m.group("label").strip()),
    ),
]

_STRUCTURAL_PREFIX = re.compile(
    r"^(\d+(?:\.\d+)*|Annex|Annexure|Appendix|Table|Figure|Schedule"
    r"|Preamble|Introduction|Scope|Definitions?|General|Bibliography)",
    re.IGNORECASE,
)
_ANNEX_PREFIXED = re.compile(r"^Annex\S*::", re.IGNORECASE)


def _is_defined_term(key: str) -> bool:
    if _STRUCTURAL_PREFIX.match(key):
        return False
    if _ANNEX_PREFIXED.match(key):
        return False
    words = key.split()
    if len(words) < 2 and len(key) < 6:
        return False
    return True


def run_baseline(text: str) -> list[str]:
    found, seen = [], set()
    for pattern, norm in BASELINE_REFERENCE_PATTERNS:
        for m in pattern.finditer(text):
            label = norm(m)
            if label not in seen:
                seen.add(label)
                found.append(label)
    for key in low_acc_index:
        if _is_defined_term(key) and key not in seen:
            if re.search(r'\b' + re.escape(key) + r'\b', text, re.IGNORECASE):
                seen.add(key)
                found.append(key)
    return found


def labels_to_uuids(labels: list[str], own_id: str) -> list[str]:
    uuids = {low_acc_index[l] for l in labels if l in low_acc_index}
    uuids.discard(own_id)
    return sorted(uuids)


# ---------------------------------------------------------------------------
# Traffic-cop classifier
# ---------------------------------------------------------------------------
def classify(text: str) -> str:
    for pat in RED_FLAG_PATTERNS:
        if pat.search(text):
            return "RED"
    if GREEN_PATTERN.search(text):
        return "GREEN"
    return "UNCLASSIFIED"


# ---------------------------------------------------------------------------
# Context filtering: only pass index keys whose words appear in the text
# ---------------------------------------------------------------------------
_STRUCTURAL_KEY = re.compile(
    r"^(\d+(?:\.\d+)*|Annex|Annexure|Appendix|Table|Figure|Schedule"
    r"|Preamble|Introduction|Scope|Definitions?|General|Bibliography)",
    re.IGNORECASE,
)


def build_valid_terms(text: str) -> list[str]:
    """Return only structural keys (section numbers, annex labels, figures, tables)
    whose label appears as a substring in the paragraph text.
    Defined terms are excluded — they are too ambiguous for reliable matching."""
    text_lower = text.lower()
    valid = []
    for key in low_acc_index:
        if not _STRUCTURAL_KEY.match(key):
            continue
        match_str = key.split("::")[0] if "::" in key else key
        if match_str.lower() in text_lower:
            valid.append(key)
    return valid


# ---------------------------------------------------------------------------
# LLM call via AWS Bedrock
# ---------------------------------------------------------------------------
def call_llm(text: str) -> list[str]:
    prompt = PROMPT_TEMPLATE.format(text=text)
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "messages": [{"role": "user", "content": prompt}],
    })

    try:
        response = bedrock_client.invoke_model(
            modelId=BEDROCK_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=body,
        )
        raw = json.loads(response["body"].read())
        content = raw.get("content", [{}])[0].get("text", "[]").strip()
        # strip markdown fences and isolate the JSON array even if the model
        # outputs stray text before or after it
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.MULTILINE).strip()
        array_match = re.search(r"\[.*?\]", content, re.DOTALL)
        content = array_match.group(0) if array_match else "[]"
        extracted: list[str] = json.loads(content)
        if not isinstance(extracted, list):
            extracted = []
    except Exception as exc:
        if "ThrottlingException" in str(exc):
            print(f"    [WARN] Throttled, waiting 10s before continuing...")
            time.sleep(10)
        else:
            print(f"    [WARN] LLM call failed: {exc}")
        extracted = []

    return extracted


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
results = []
llm_count = regex_count = 0

print(f"Processing {len(paragraphs)} paragraphs...\n")

for i, item in enumerate(paragraphs, 1):
    uid   = item["id"]
    text  = item.get("text", "")
    route = classify(text)

    if route == "GREEN":
        regex_count += 1
        labels = run_baseline(text)
        predicted_ids = labels_to_uuids(labels, uid)
        method = "regex"
    else:
        llm_count += 1
        llm_labels    = call_llm(text)
        predicted_ids = labels_to_uuids(llm_labels, uid)
        labels        = llm_labels
        method        = "llm"
        time.sleep(2)  # respect Bedrock rate limits

    results.append({
        "paragraph_id":   uid,
        "text":           text,
        "route":          route,
        "method":         method,
        "extracted_labels": labels,
        "predicted_ids":  predicted_ids,
        "ground_truth_ids": sorted(item.get("targetIds", [])),
    })

    if i % 100 == 0 or i == len(paragraphs):
        print(f"  [{i}/{len(paragraphs)}]  regex={regex_count}  llm={llm_count}")

with OUTPUT_PATH.open("w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2, ensure_ascii=False)

print(f"\nDone. Predictions saved to '{OUTPUT_PATH}'.")
print(f"  Regex path : {regex_count} paragraphs")
print(f"  LLM path   : {llm_count} paragraphs")