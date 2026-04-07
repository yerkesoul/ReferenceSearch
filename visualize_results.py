"""
visualize_results.py

Quantitative analysis and visualizations for the Pattern Recognition pipeline.
Reads output/pattern_report.json and output/success_cases.json.
All graphs are saved to the graphs/ directory.

Usage:
    python visualize_results.py
    python visualize_results.py --report output/pattern_report.json
                                --successes output/success_cases.json
                                --out-dir graphs/
"""

import json
import argparse
import textwrap
from pathlib import Path
from collections import defaultdict, Counter

import matplotlib
matplotlib.use("Agg")  # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------
GREEN  = "#2ecc71"
RED    = "#e74c3c"
AMBER  = "#f39c12"
BLUE   = "#3498db"
PURPLE = "#9b59b6"
GREY   = "#95a5a6"
BG     = "#f8f9fa"
DARK   = "#2c3e50"

PALETTE = [BLUE, GREEN, RED, AMBER, PURPLE, GREY,
           "#1abc9c", "#e67e22", "#34495e", "#c0392b"]

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    BG,
    "axes.edgecolor":    DARK,
    "axes.labelcolor":   DARK,
    "xtick.color":       DARK,
    "ytick.color":       DARK,
    "text.color":        DARK,
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        130,
})

def save(fig: plt.Figure, path: Path, name: str) -> None:
    out = path / name
    fig.savefig(out, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved -> {out}")


# ---------------------------------------------------------------------------
# Data loading and pre-processing
# ---------------------------------------------------------------------------

def load_data(report_path: Path, successes_path: Path) -> dict:
    with report_path.open(encoding="utf-8") as fh:
        report = json.load(fh)
    with successes_path.open(encoding="utf-8") as fh:
        successes = json.load(fh)

    summary      = report["summary"]
    green_paras  = report["green_paragraphs"]
    red_paras    = report["red_paragraphs"]
    unclassified = report["unclassified"]
    all_paras    = green_paras + red_paras + unclassified

    # Build a quick lookup: paragraph_id -> source ("success" / "failure")
    source_map: dict[str, str] = {p["paragraph_id"]: p["source"] for p in all_paras}

    # Pull error_type from every paragraph
    error_type_map: dict[str, str] = {p["paragraph_id"]: p["error_type"] for p in all_paras}

    # Collect all red-flag labels that appear in the data
    all_red_labels: list[str] = sorted(summary["red_category_counts"].keys())

    # Per-paragraph red-flag label sets (for co-occurrence)
    para_red_flags: dict[str, set[str]] = {}
    for p in red_paras:
        para_red_flags[p["paragraph_id"]] = {f["label"] for f in p["red_flags"]}

    # Per-paragraph green-flag label sets
    para_green_flags: dict[str, set[str]] = {}
    for p in green_paras:
        para_green_flags[p["paragraph_id"]] = {f["label"] for f in p["green_flags"]}

    # Green flag breakdown
    green_flag_counts: Counter = Counter()
    for p in green_paras:
        for f in p["green_flags"]:
            green_flag_counts[f["label"]] += 1

    # Success / failure counts inside each colour bucket
    colour_source: dict[str, Counter] = {
        "GREEN":        Counter(p["source"] for p in green_paras),
        "RED":          Counter(p["source"] for p in red_paras),
        "UNCLASSIFIED": Counter(p["source"] for p in unclassified),
    }

    # Error type counts across ALL paragraphs (failures only carry meaningful types)
    error_counts: Counter = Counter()
    for p in all_paras:
        et = p.get("error_type", "unknown")
        if et != "perfect":
            error_counts[et] += 1

    return {
        "summary":          summary,
        "green_paras":      green_paras,
        "red_paras":        red_paras,
        "unclassified":     unclassified,
        "all_paras":        all_paras,
        "source_map":       source_map,
        "error_type_map":   error_type_map,
        "all_red_labels":   all_red_labels,
        "para_red_flags":   para_red_flags,
        "para_green_flags": para_green_flags,
        "green_flag_counts":green_flag_counts,
        "colour_source":    colour_source,
        "error_counts":     error_counts,
        "success_cases":    successes.get("success_cases", []),
    }


# ---------------------------------------------------------------------------
# Helper: short display name for long category labels
# ---------------------------------------------------------------------------
_SHORT = {
    "purely_descriptive":              "Purely descriptive",
    "explicit_section_reference":      "Explicit section ref",
    "explicit_annex_reference":        "Explicit annex ref",
    "explicit_table_figure_reference": "Explicit table/figure",
    "range_reference":                 "Range ref",
    "relative_reference":              "Relative ref",
    "capitalised_defined_term":        "Defined term (caps)",
    "external_document_reference":     "External doc ref",
    "glossary_or_definition_reference":"Glossary/def ref",
    "bare_number_false_positive":      "Bare number FP",
}
def short(label: str) -> str:
    return _SHORT.get(label, label.replace("_", " ").capitalize())


# ===========================================================================
# Plot 1 – Routing Decision Overview (donut)
# ===========================================================================

def plot_routing_overview(d: dict, out: Path) -> None:
    s = d["summary"]
    green_n  = s["green_count"]
    red_n    = s["red_count"]
    unc_n    = s["unclassified_count"]
    total    = s["total_analysed"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Routing Decision Overview\n"
                 "GREEN = send to NLP baseline   |   RED = send to LLM",
                 fontsize=14, fontweight="bold", y=1.02)

    # -- Left: donut --
    ax = axes[0]
    sizes  = [green_n, red_n, unc_n]
    colors = [GREEN, RED, GREY]
    labels = [f"GREEN\n{green_n} ({green_n/total:.0%})",
              f"RED\n{red_n} ({red_n/total:.0%})",
              f"Unclassified\n{unc_n} ({unc_n/total:.0%})"]
    wedges, _ = ax.pie(sizes, colors=colors, startangle=90,
                       wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2))
    ax.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.18),
              frameon=False, fontsize=10)
    ax.set_title("Paragraph Routing Split", pad=12)

    # -- Right: stacked bar — success vs failure inside each colour bucket --
    ax2 = axes[1]
    colours_order = ["GREEN", "RED", "UNCLASSIFIED"]
    succ_vals = [d["colour_source"][c].get("success", 0) for c in colours_order]
    fail_vals = [d["colour_source"][c].get("failure", 0) for c in colours_order]
    x = np.arange(len(colours_order))
    width = 0.5
    b1 = ax2.bar(x, succ_vals, width, label="Success (NLP got it right)", color=GREEN, alpha=0.85)
    b2 = ax2.bar(x, fail_vals, width, bottom=succ_vals, label="Failure (NLP got it wrong)", color=RED, alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(colours_order)
    ax2.set_ylabel("Number of paragraphs")
    ax2.set_title("Ground-truth NLP Accuracy\nby Colour Bucket")
    ax2.legend(frameon=False)

    # Annotate bars
    for i, (sv, fv) in enumerate(zip(succ_vals, fail_vals)):
        tot = sv + fv
        if tot:
            ax2.text(i, tot + 0.3, f"{sv/tot:.0%}\naccuracy", ha="center",
                     fontsize=9, color=DARK)

    fig.tight_layout()
    save(fig, out, "01_routing_overview.png")


# ===========================================================================
# Plot 2 – Red Flag Category Frequency
# ===========================================================================

def plot_red_flag_frequency(d: dict, out: Path) -> None:
    counts = d["summary"]["red_category_counts"]
    if not counts:
        print("  No red flags found; skipping plot 2.")
        return

    labels = [short(k) for k in counts]
    values = list(counts.values())
    order  = np.argsort(values)[::-1]
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.barh(labels[::-1], values[::-1], color=RED, alpha=0.8, edgecolor="white")
    for bar, val in zip(bars, values[::-1]):
        ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=10)
    ax.set_xlabel("Number of paragraphs flagged")
    ax.set_title("Red Flag Category Frequency\n(how many paragraphs carry each risk signal)")
    fig.tight_layout()
    save(fig, out, "02_red_flag_frequency.png")


# ===========================================================================
# Plot 3 – Red Flag Failure Rate (predictive power)
# ===========================================================================

def plot_red_flag_failure_rate(d: dict, out: Path) -> None:
    corr = d["summary"]["red_flag_correlation"]
    if not corr:
        return

    labels, failure_rates, totals = [], [], []
    for label, vals in sorted(corr.items(),
                               key=lambda x: -(x[1].get("in_failures", 0) /
                                               max(1, sum(x[1].values())))):
        f = vals.get("in_failures",  0)
        s = vals.get("in_successes", 0)
        total = f + s
        if total == 0:
            continue
        labels.append(short(label))
        failure_rates.append(f / total)
        totals.append(total)

    x     = np.arange(len(labels))
    cmap  = plt.cm.RdYlGn_r
    colors = [cmap(r) for r in failure_rates]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(x, [r * 100 for r in failure_rates], color=colors,
                  edgecolor="white", linewidth=0.8)
    ax.axhline(50, color=DARK, linestyle="--", linewidth=1, alpha=0.5,
               label="50% threshold")
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(l, 14) for l in labels],
                       fontsize=9, ha="right", rotation=30)
    ax.set_ylabel("Failure rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Red Flag Predictive Power\n"
                 "How often a red flag co-occurs with an NLP failure")
    ax.legend(frameon=False)

    for bar, rate, total in zip(bars, failure_rates, totals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2,
                f"{rate:.0%}\n(n={total})",
                ha="center", va="bottom", fontsize=8.5)

    # Colourbar as legend
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.03, pad=0.02)
    cbar.set_label("Failure rate", fontsize=9)

    fig.tight_layout()
    save(fig, out, "03_red_flag_failure_rate.png")


# ===========================================================================
# Plot 4 – Green Flag Reliability
# ===========================================================================

def plot_green_flag_reliability(d: dict, out: Path) -> None:
    green_paras = d["green_paras"]
    if not green_paras:
        return

    # For each green-flag category: how many of the paragraphs carrying it are
    # actual successes vs failures?
    category_source: dict[str, Counter] = defaultdict(Counter)
    for p in green_paras:
        src = p["source"]
        for f in p["green_flags"]:
            category_source[f["label"]][src] += 1

    labels, reliability, totals = [], [], []
    for label, counter in sorted(category_source.items(),
                                  key=lambda x: -(x[1].get("success", 0) /
                                                  max(1, sum(x[1].values())))):
        s = counter.get("success", 0)
        f = counter.get("failure", 0)
        total = s + f
        labels.append(short(label))
        reliability.append(s / total if total else 0)
        totals.append(total)

    x = np.arange(len(labels))
    colors = [GREEN if r >= 0.85 else AMBER if r >= 0.6 else RED
              for r in reliability]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, [r * 100 for r in reliability], color=colors,
                  edgecolor="white")
    ax.axhline(85, color=GREEN, linestyle="--", linewidth=1.2,
               label="85% reliability threshold")
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(l, 16) for l in labels],
                       fontsize=9, ha="right", rotation=25)
    ax.set_ylabel("% that are true successes")
    ax.set_ylim(0, 115)
    ax.set_title("Green Flag Reliability\n"
                 "How trustworthy each green signal really is")
    ax.legend(frameon=False)

    for bar, rate, total in zip(bars, reliability, totals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{rate:.0%}\n(n={total})",
                ha="center", va="bottom", fontsize=9)

    legend_patches = [
        mpatches.Patch(color=GREEN, label="High confidence (>=85%)"),
        mpatches.Patch(color=AMBER, label="Medium (60-84%)"),
        mpatches.Patch(color=RED,   label="Low (<60%)"),
    ]
    ax.legend(handles=legend_patches, frameon=False, loc="lower right")

    fig.tight_layout()
    save(fig, out, "04_green_flag_reliability.png")


# ===========================================================================
# Plot 5 – Red Flag Co-occurrence Heatmap
# ===========================================================================

def plot_cooccurrence_heatmap(d: dict, out: Path) -> None:
    para_flags = d["para_red_flags"]
    labels     = d["all_red_labels"]
    if len(labels) < 2:
        print("  Not enough red flag categories for co-occurrence; skipping.")
        return

    n    = len(labels)
    idx  = {l: i for i, l in enumerate(labels)}
    mat  = np.zeros((n, n), dtype=int)

    for flags in para_flags.values():
        flist = sorted(flags)
        for i, a in enumerate(flist):
            for b in flist[i:]:
                if a in idx and b in idx:
                    mat[idx[a]][idx[b]] += 1
                    if a != b:
                        mat[idx[b]][idx[a]] += 1

    short_labels = [textwrap.fill(short(l), 12) for l in labels]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    plt.colorbar(im, ax=ax, label="Co-occurrence count")

    for i in range(n):
        for j in range(n):
            if mat[i, j] > 0:
                ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                        fontsize=8, color="black" if mat[i, j] < mat.max() * 0.6 else "white")

    ax.set_title("Red Flag Co-occurrence Heatmap\n"
                 "How often two risk signals appear in the same paragraph")
    fig.tight_layout()
    save(fig, out, "05_red_flag_cooccurrence.png")


# ===========================================================================
# Plot 6 – NLP Error Type Breakdown
# ===========================================================================

def plot_error_type_breakdown(d: dict, out: Path) -> None:
    ec = d["error_counts"]
    if not ec:
        return

    labels = list(ec.keys())
    values = list(ec.values())
    colors = [RED, AMBER, PURPLE, BLUE, GREY][:len(labels)]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="white")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2, str(val),
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Number of paragraphs")
    ax.set_title("NLP Failure Mode Breakdown\n"
                 "What kind of error the baseline makes when it fails")
    ax.set_xticklabels(labels, rotation=20, ha="right")
    fig.tight_layout()
    save(fig, out, "06_error_type_breakdown.png")


# ===========================================================================
# Plot 7 – Routing Confidence Matrix
# ===========================================================================

def plot_confidence_matrix(d: dict, out: Path) -> None:
    """
    A 2x2-style matrix:
        Rows    = Routing decision (GREEN = NLP, RED = LLM)
        Columns = Actual NLP outcome (success / failure)

    This makes it easy to see True Positives (correctly routed to NLP)
    vs False Negatives (should have gone to LLM, but was marked GREEN).
    """
    green_success = d["colour_source"]["GREEN"].get("success", 0)
    green_failure = d["colour_source"]["GREEN"].get("failure", 0)
    red_success   = d["colour_source"]["RED"].get("success",   0)
    red_failure   = d["colour_source"]["RED"].get("failure",   0)

    matrix = np.array([[green_success, green_failure],
                       [red_success,   red_failure]])

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["NLP Succeeded", "NLP Failed"], fontsize=11)
    ax.set_yticklabels(["Routed -> NLP\n(GREEN)", "Routed -> LLM\n(RED)"], fontsize=11)

    cell_labels = [
        ["True Positive\n(Correct: NLP worked)", "False Negative\n(Risk: NLP failed\nbut we trusted it)"],
        ["True Negative\n(Safe: Sent to LLM\nunnecessarily)", "True Negative\n(Correct: Sent to LLM)"],
    ]

    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            txt = f"{val}\n{cell_labels[i][j]}"
            color = "white" if val > matrix.max() * 0.55 else DARK
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=9.5, color=color, fontweight="bold" if (i == 0 and j == 1) else "normal")

    ax.set_title("Routing Confidence Matrix\n"
                 "Evaluating routing decisions against actual NLP outcomes",
                 pad=14)
    plt.colorbar(im, ax=ax, label="Paragraph count", fraction=0.04)
    fig.tight_layout()
    save(fig, out, "07_routing_confidence_matrix.png")


# ===========================================================================
# Plot 8 – Red Flag Count Distribution per Paragraph
# ===========================================================================

def plot_red_flag_count_dist(d: dict, out: Path) -> None:
    red_paras = d["red_paras"]
    if not red_paras:
        return

    counts_succ = Counter()
    counts_fail = Counter()

    for p in red_paras:
        n = len(p["red_flags"])
        if p["source"] == "success":
            counts_succ[n] += 1
        else:
            counts_fail[n] += 1

    all_counts = sorted(set(counts_succ) | set(counts_fail))
    x     = np.arange(len(all_counts))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, [counts_succ.get(c, 0) for c in all_counts],
           width, label="NLP Success", color=GREEN, alpha=0.85)
    ax.bar(x + width / 2, [counts_fail.get(c, 0) for c in all_counts],
           width, label="NLP Failure", color=RED, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in all_counts])
    ax.set_xlabel("Number of red flags in paragraph")
    ax.set_ylabel("Number of paragraphs")
    ax.set_title("Red Flag Count Distribution\n"
                 "More simultaneous red flags = harder for NLP")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "08_red_flag_count_distribution.png")


# ===========================================================================
# Plot 9 – Summary Decision Card (text-based figure)
# ===========================================================================

def plot_decision_card(d: dict, out: Path) -> None:
    s      = d["summary"]
    total  = s["total_analysed"]
    corr   = s["red_flag_correlation"]

    # Derive routing recommendation thresholds from data
    high_risk_flags = sorted(
        [(short(l), v.get("in_failures", 0) / max(1, sum(v.values())))
         for l, v in corr.items()],
        key=lambda x: -x[1],
    )

    fig = plt.figure(figsize=(13, 7))
    fig.patch.set_facecolor(BG)
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.08)

    def card(ax, title, colour, lines):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.03, 0.03), 0.94, 0.94,
            boxstyle="round,pad=0.02",
            linewidth=2, edgecolor=colour,
            facecolor=colour + "18",
        ))
        ax.text(0.5, 0.91, title, ha="center", va="top",
                fontsize=13, fontweight="bold", color=colour)
        for i, line in enumerate(lines):
            ax.text(0.08, 0.82 - i * 0.095, line, ha="left", va="top",
                    fontsize=9.5, color=DARK,
                    wrap=True)

    # GREEN card
    ax_g = fig.add_subplot(gs[0])
    green_lines = [
        f"Total GREEN paragraphs: {s['green_count']} / {total}",
        "",
        "Send to NLP when text shows:",
        "  * Purely descriptive language (no refs)",
        "  * 'paragraph X.Y.Z' explicit citations",
        "  * 'Annex N' / 'Appendix N' markers",
        "  * 'Table N' / 'Figure N' markers",
        "",
        "These patterns are resolved reliably by",
        "regex with minimal ambiguity.",
    ]
    card(ax_g, "SEND TO NLP BASELINE", GREEN, green_lines)

    # RED card
    ax_r = fig.add_subplot(gs[1])
    top3 = high_risk_flags[:3]
    red_lines = [
        f"Total RED paragraphs: {s['red_count']} / {total}",
        "",
        "Send to LLM when text shows:",
        "  * Range references ('paras 4 to 7')",
        "  * Relative refs ('preceding paragraph')",
        "  * Capitalised defined terms",
        "  * External document names",
        "  * Glossary / definition pointers",
        "",
        "Top failure-correlated signals:",
    ] + [f"  {i+1}. {lbl} ({rate:.0%} failure rate)"
         for i, (lbl, rate) in enumerate(top3)]
    card(ax_r, "SEND TO LLM", RED, red_lines)

    fig.suptitle("Routing Decision Cheat Sheet", fontsize=15, fontweight="bold", y=1.01)
    save(fig, out, "09_routing_decision_card.png")


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize pattern analysis results.")
    parser.add_argument("--report",    default="output/pattern_report.json")
    parser.add_argument("--successes", default="output/success_cases.json")
    parser.add_argument("--out-dir",   default="graphs/")
    args = parser.parse_args()

    report_path    = Path(args.report)
    successes_path = Path(args.successes)
    out_dir        = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {report_path} and {successes_path} ...")
    d = load_data(report_path, successes_path)

    s = d["summary"]
    print(f"\nDataset: {s['total_analysed']} paragraphs  |  "
          f"GREEN={s['green_count']}  RED={s['red_count']}  "
          f"Unclassified={s['unclassified_count']}\n")
    print("Generating graphs ...")

    plot_routing_overview(d, out_dir)
    plot_red_flag_frequency(d, out_dir)
    plot_red_flag_failure_rate(d, out_dir)
    plot_green_flag_reliability(d, out_dir)
    plot_cooccurrence_heatmap(d, out_dir)
    plot_error_type_breakdown(d, out_dir)
    plot_confidence_matrix(d, out_dir)
    plot_red_flag_count_dist(d, out_dir)
    plot_decision_card(d, out_dir)

    print(f"\nAll done. 9 graphs saved to '{out_dir}'.")


if __name__ == "__main__":
    main()
