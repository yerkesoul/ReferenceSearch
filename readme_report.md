# Certivity Senior AI Engineer – Take Home Task
**Author:** Yerkezhan Abdullayeva  
**Date:** 27.03.2026

---

## Overview

The goal of this task was to build a system that extracts internal paragraph references from regulatory documents and resolves them to their target paragraph UUIDs. The system was developed and evaluated against `evaluation_data.json`, and final predictions were produced for `test_data.json`.

---

## Challenges and Initial Observations

Before building anything, manually exploring `evaluation_data.json` revealed several non-obvious challenges that shaped the entire approach.

### 1. The Task Description Example is Misleading

The example paragraph given in the task description reads:

```
"8.38.1.5. The rotational speed of the engine shall be measured by an independent
tachometer whose accuracy is within 3 per cent of the actual speed of rotation."
```

This text contains no visible reference to any other paragraph, yet its `targetIds` array is non-empty:

```json
"targetIds": ["659d4ec2cbbf0962d3573858", "659d4ec2cbbf0962d3573944"]
```

Significant time was spent trying to understand why these two UUIDs should be the target references for this paragraph. This was confusing because it implied some references are not textually explicit at all, which would make regex-based extraction fundamentally insufficient for the full problem.

### 2. Indexing is Not Straightforward

Not all paragraphs have simple numeric labels. The data includes cases like:

```
"paragraph_id": "659d4ec2cbbf0962d3573b13",
"text_snippet": "2.3. \"H\" point means the pivot..."
```

Here the paragraph defines the term `"H" point`. The indexer needs to handle both the numeric label `2.3` and the defined term `"H" point` as potential lookup keys, since other paragraphs may reference it by either.

### 3. Internal vs. External Reference Disambiguation

This turned out to be the core challenge of the task. Consider this paragraph:

```
"2. According to the Convention on Road Traffic of Vienna, 8 November 1968 and of
the European Agreements supplementing that Convention, except paragraph 1.8.,
taken from OECD \"Glossary of statistical terms\"."
```

At first glance, `paragraph 1.8.` looks like an internal cross-reference that should be resolved to a UUID. However, looking at the ground truth, this paragraph's `targetIds` contains only the UUID of the paragraph that defines the term `"Road tractor"`. The phrase `except paragraph 1.8., taken from OECD "Glossary of statistical terms"` is an external reference, pointing to a completely different legal document. The regex has no way of knowing this without semantic understanding of the context.

### 4. Defined Terms Cause Massive False Positives

An early attempt to expand the indexer to resolve capitalised defined terms such as `"Manufacturer"`, `"Vehicle"`, or `"Software"` to their definition paragraphs caused accuracy to drop from 86.93% to 37.62%. The problem is that these words appear constantly throughout the document in non-referential contexts. For example:

```
[586] Paragraph ID : 65c4a16196f2e45668ab11c9
      Error type   : spurious_extraction
      Text         : 4.2. The production is not considered definitely discontinued
                     if the vehicle manufacturer intends to obtain further approvals
                     for software updates for vehicles already registered in the market.

      Extracted labels    : ['Manufacturer', 'Vehicle', 'Software']
      Unresolved labels   : []
      Predicted IDs       : ['659d4ec2cbbf0962d357385a', '659d4ec2cbbf0962d3573a4b',
                             '65c49fbf96f2e45668ab1161']
      Ground-truth IDs    : []
```

This paragraph makes no cross-references at all. The words `Manufacturer`, `Vehicle`, and `Software` are simply being used descriptively, not as references. This experiment was reverted and defined-term matching was dropped from the solution.

### 5. Range References are Silently Wrong

The regex extracts individual labels, so a phrase like `"paragraphs 4. to 7."` would only capture `4` and `7`, silently missing `5` and `6`. There is no straightforward way to handle this with pattern matching alone since the resolver needs to understand that a range implies all intermediate labels.

---

### How Patterns Were Detected

The pattern recognition process followed these steps:

1. Run the baseline and save both `failed_cases.json` and `success_cases.json`.
2. Manually inspect failures to identify recurring error types: ranges, relative references, external document names, and defined-term false positives.
3. Build `pattern_analysis.py` to automatically detect these patterns across all paragraphs and classify each one as GREEN (safe for regex) or RED (needs LLM).
4. Validate the classification by checking how often each flag type correlates with actual NLP failures vs. successes.

The routing overview from the pattern analysis stage confirmed the classification was meaningful:

| Colour | Paragraphs | NLP Accuracy |
|---|---|---|
| GREEN | 219 (23%) | 100% |
| RED | 320 (34%) | 81% |
| UNCLASSIFIED | 402 (43%) | 89% |

GREEN paragraphs reached 100% accuracy, though as noted above this is partly because many of them are purely descriptive with empty `targetIds` rather than because the regex resolved complex references perfectly.

---

## Solution Architecture

The solution was built iteratively across multiple scripts. Each stage informed the next.

### 1. `indexer.py` – Label-to-UUID Index Builder

Parses `evaluation_data.json` and constructs a dictionary mapping structural paragraph labels (e.g. `"5.2.1"`, `"Annex 3"`, `"Table 1"`) to their corresponding UUIDs. Key design decisions include:

- Label patterns are ordered from most specific to least specific to avoid ambiguous matches.
- Annex context tracking: when the parser encounters an annex header, it stores it as the current annex context so that sub-labels get a namespaced key (e.g. `"Annex 3::1.2"`).
- Defined terms (e.g. `"Road tractor"`) found in paragraph openings are also indexed and mapped to the parent section's UUID.

### 2. `baseline_nlp.py` – Regex Baseline Extractor

Reads `evaluation_data.json`, extracts reference labels from each paragraph's text using regex patterns, resolves them to UUIDs via the index, and compares predictions against ground-truth `targetIds`.

**Reference patterns handled:**
- Numbered sections: `paragraph 5.2.1`, `para. 5.2`, `clause 4.3`
- Standalone dotted numbers: e.g. `(see 5.2.1)`
- Annex and Appendix references: `Annex 3`, `Annex III`, `Appendix A`
- Table and Figure references: `Table 1`, `Figure 2`

**Key fix:** The script initially produced a large number of false positives because every paragraph's own label appeared at the start of its text and was being extracted and resolved back to itself. Removing self-references from predictions brought accuracy from ~40% up to **86.93%**.

The script saves both `failed_cases.json` and `success_cases.json` to the `output/` directory for downstream analysis.

### 3. `pattern_analysis.py` – Pattern Recognition and Routing Classifier

Analyses both success and failure cases to classify each paragraph as GREEN or RED based on the presence of specific textual patterns.

**GREEN detectors (regex handles these reliably):**
- Purely descriptive text with no references
- Explicit section references (`paragraph X.Y.Z`)
- Explicit annex references (`Annex N`, `Appendix N`)
- Explicit table or figure references (`Table N`, `Figure N`)

**RED detectors (LLM required for reliable resolution):**
- Range references: `paragraphs 4 to 7`
- Relative references: `the preceding paragraph`, `this section`
- Capitalised defined terms without explicit markers
- External document names: `UN Regulation No. 13`, `ISO 3833`, `OECD Glossary`
- Glossary or definition pointers: `as defined in`, `has the meaning given`

As shown in the routing overview chart from the pattern analysis stage, GREEN paragraphs achieved **100% NLP accuracy**, RED paragraphs achieved **81%**, and UNCLASSIFIED paragraphs achieved **89%**.

> **Important note:** The 100% accuracy for GREEN paragraphs is largely because many of them are purely descriptive and have empty `targetIds` in the ground truth. It does not mean the regex resolved all of their references perfectly.

### 4. `visualize_results.py` – Pattern Analysis Visualizations

Produces 9 charts from `pattern_report.json` and `success_cases.json`, saved to the `graphs/` directory. Charts cover routing split, red flag frequency, failure rate per flag category, green flag reliability, red flag co-occurrence, error type breakdown, routing confidence matrix, red flag count distribution, and a routing decision summary card.

### 5. `hybrid_router.py` – Traffic-Cop Hybrid System

Routes each paragraph to either the regex baseline (GREEN) or the LLM via AWS Bedrock (RED and UNCLASSIFIED). Claude Haiku 3 (`anthropic.claude-3-haiku-20240307-v1:0`) was chosen as the LLM because it is the cheapest available model. As the task description contained no mention of cost reimbursement, minimising API spend was a priority.

**Known issue:** The hybrid router classified **827 paragraphs (88%) as GREEN** and sent them to the regex path, compared to only **219 GREEN paragraphs (23%)** identified during the pattern analysis stage. This mismatch means the router did not behave as intended. The regex path inside the hybrid router was supposed to replicate `baseline_nlp.py` exactly, but something diverged. As a result, 303 out of 345 failures in the hybrid were `spurious_extraction` errors, meaning the router was extracting references where there were none. This caused the hybrid accuracy to drop to **63.34%**, significantly worse than the standalone baseline.

### 6. `analyze_hybrid.py` – Hybrid System Evaluation

Loads `output/hybrid_predictions.json` and produces a terminal report plus 8 analysis charts in the `hybrid_report/` directory, covering routing overview, accuracy comparison, error type breakdown, routing confidence matrix, method accuracy, error distribution per method, text length vs accuracy, and an executive summary card.

**Hybrid evaluation results:**

| Metric | Value |
|---|---|
| Total paragraphs | 941 |
| Perfect matches | 596 |
| Hybrid accuracy | 63.34% |
| Baseline accuracy | 86.93% |
| Difference | -23.59 pp |
| Paragraphs routed to regex | 827 (88%) |
| Paragraphs routed to LLM | 114 (12%) |
| Regex path accuracy | 63.97% |
| LLM path accuracy | 58.77% |

### 7. `baseline_nlp_prediction.py` – Final Test Set Predictions

Given the hybrid router's routing bug and the limited time available to debug it, the final predictions for `test_data.json` were generated using the plain NLP baseline rather than the hybrid system. The baseline achieved 86.93% on the evaluation set and is expected to perform similarly on the test set.

The output is saved to `output/test_predictions.json` with `targetIds` populated.

---

## AI Prompts Used

The solution was developed with the assistance of an AI coding assistant. Below are the prompts sent during the process. Model responses and file contents are not included.

---

**Prompt 1**

> I'm currently dealing with a document analysis job, and my main objective is to pull internal paragraph references out of regulatory documents. I'm working with a JSON file named evaluation_data.json. Inside this file, there's an array called paragraphLinks. Every single item in there contains three things: an id (which is a UUID), a text field holding the paragraph content, and targetIds basically an array of the UUIDs that the paragraph actually references. To give you a clear picture of what the data looks like, here is a quick snippet from evaluation_data.json:
>
> [JSON snippet attached]
>
> Here is exactly what I need you to build based on this: First, put together a Python script and name it indexer.py. What this script needs to do is loop through the JSON data and construct a dictionary. The whole purpose of this dictionary is to map the official name of each standard paragraph (for example, '5.2.1' or 'Annex 3') directly to its corresponding ID. Once that's done, I need a second script named baseline_nlp.py. For this one, please stick to standard NLP techniques and Regex to scrape the references right out of the text field (you know, searching for things like 'paragraph X.Y' or 'Annex Z'). After extracting those names, the script has to map them back to their UUIDs using the dictionary from our indexer. The final step is to compare these mapped UUIDs against the ground-truth targetIds. I want it to generate a report detailing the Failed Cases essentially any instance where the Regex extraction failed to perfectly match the ground truth. This is crucial because I need to study where traditional NLP falls short.

---

**Prompt 2**

> Take a look at the attached scripts, I went in and manually tweaked indexer.py and baseline_nlp.py myself to get things moving.
>
> I want to completely shift our focus to pure pattern recognition for a minute. We really need a side-by-side view of what is working versus what is breaking so we can actually see our blind spots.
>
> To do that, step one is updating baseline_nlp.py. Right now, the evaluation loop only logs the failures. Can you modify it so it also saves all the success_cases (the perfect matches)? Just keep the exact same detailed dictionary structure we use for the errors, but store the successes in a separate list.
>
> Step two is the actual comparative analysis. Once both the successes and failures are logging, I want you to write a new function (or just a quick standalone script) that compares the text from both sets.
>
> Just from my own manual review of the data, I already know standard NLP is getting crushed by a few specific things:
> - Ranges: It completely bungles them (for instance, it saw "paragraphs 4. to 7." and just totally missed 5 and 6).
> - Generic Definitions: We are getting massive false positives when generic words act as definitions (like 'Vehicle' or 'Manufacturer').
> - Internal vs. External: This is the real challenge. The script doesn't know when a reference is pointing outside the document, so it gets confused by external pointers like "UN Regulation No. 13" or the OECD "Glossary of statistical terms".
>
> The end goal here is to have this new script generate a Pattern Recognition Report that automatically flags these high-risk, "suspicious" texts.
>
> It should categorize things into two buckets:
> 1. 100% Green Flags: The easy stuff. This means purely descriptive text with zero references, or explicit markers where the regex actually works flawlessly (like "paragraph 2.1", "Annex 3", "Table 1").
> 2. 100% Red Flags: The dangerous stuff. This includes those capitalized defined terms that lack explicit markers, relative references ("the preceding paragraph"), tricky ranges ("paragraphs 4.2 to 4.5"), and the names of potential external documents.
>
> Check out my attached scripts, make the updates to the logging, and let me know what kind of pattern report you can put together from this!

---

**Prompt 3**

> Currently I have run pattern_analysis.py and now want a quantitative analysis with visualizations on output/pattern_report.json. The graphs should be saved in "graphs" folder. Please also take into consideration all info from output/success_cases.json. These visualizations should help me to understand which texts could be sent to NLP baseline script with a high confidence and which texts must be sent to an LLM because they require semantic understanding and context.

---

## Key Findings and Observations

**The real challenge is internal vs. external reference disambiguation.** The initial assumption was that regex would struggle with complex patterns. In practice, the harder problem is knowing whether a reference like `paragraph 1.8` points to a paragraph within the same document or to a completely different legal text. The ground truth confirmed this, for example a reference to the OECD "Glossary of Statistical Terms" had a non-empty `targetIds` array pointing to an internal paragraph that quotes it, not to an external document.

**Trying to resolve defined terms hurt accuracy badly.** One iteration of the indexer attempted to match capitalised defined terms like `"Manufacturer"` or `"Vehicle"` to their definition paragraphs. This caused the accuracy to drop from 86.93% to 37.62% because those terms appear constantly in non-referential contexts throughout the document.

**The hybrid router's GREEN classifier was too permissive.** The router's GREEN pattern only checked for simple explicit section or annex markers and used RED flag patterns as an override. In practice, it classified 827 out of 941 paragraphs as GREEN (88%), far more than the 219 identified by the more careful pattern_analysis.py classifier (23%). This resulted in the regex path being applied to many paragraphs it was not suited for, generating spurious extractions and dragging accuracy below the plain baseline.

---

## Accuracy Summary

| Stage | Accuracy |
|---|---|
| Initial baseline (with self-reference bug) | ~40% |
| Baseline after self-reference fix | 86.93% |
| Hybrid router (evaluation set) | 63.34% |
| Expected on test set (NLP baseline) | ~86-88% |

---

## Future Work

Given more time, the following improvements would be explored:

**Fix the hybrid router.** The regex logic inside `hybrid_router.py` should produce identical results to `baseline_nlp.py` for GREEN paragraphs. The divergence needs to be debugged and resolved before the hybrid system can be trusted.

**Try stronger LLM models.** Claude Haiku 3 was chosen purely for cost reasons. Larger Claude versions, Llama, Mixtral, and GPT-4 class models would likely handle complex references much better, particularly ranges, relative references, and external document disambiguation.

**Iterate on the LLM prompt.** The current prompt was a first attempt with no iteration. Structured output formatting, few-shot examples drawn from the evaluation set, and explicit instructions about internal vs. external reference handling would all be worth testing.

**Investigate the indexer further.** Some reference types are likely not indexed correctly. For example, paragraphs with labels like "Road tractor" (category names rather than numbers) or "Category L7" style identifiers may not be captured by the current label patterns.

**Deeper RED and UNCLASSIFIED case analysis.** The pattern analysis focused mostly on identifying GREEN cases. A dedicated pass through RED and UNCLASSIFIED failures could surface new regex-solvable patterns and reduce unnecessary LLM calls.

---

## How to Run

**Requirements**

```
pip install boto3 python-dotenv matplotlib numpy
```

AWS credentials must be configured via environment variables or `~/.aws/credentials`. Set `AWS_REGION` if needed (defaults to `us-east-1`).

**Run order**

```bash
# Build the label-to-UUID index
python indexer.py

# Evaluate the regex baseline on evaluation_data.json
python baseline_nlp.py

# Run pattern analysis
python pattern_analysis.py

# Visualize pattern analysis results
python visualize_results.py

# Run the hybrid router on evaluation_data.json (experimental)
python hybrid_router.py

# Evaluate hybrid router results
python analyze_hybrid.py

# Generate final test predictions using the NLP baseline
python baseline_nlp_prediction.py
```

**Output files**

| File | Description |
|---|---|
| `output/test_predictions.json` | Final predictions for submission |
| `output/failed_cases.json` | Baseline failure report |
| `output/success_cases.json` | Baseline success cases |
| `output/pattern_report.json` | Pattern recognition report |
| `output/hybrid_predictions.json` | Hybrid router predictions |
| `graphs_nlp/` | 9 NLP baseline pattern analysis charts |
| `graphs_hybrid/` | 8 hybrid evaluation charts and report |

---

## Notes on AI Usage

All scripts in this repository were produced with AI assistance as described in the prompts section above. Manual changes were applied to `indexer.py` and `baseline_nlp.py` after the initial AI-generated versions were reviewed and tested against the data. The prompts above reflect the actual messages sent; model responses and file contents are not included per the task instructions.
