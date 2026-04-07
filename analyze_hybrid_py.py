"""
analyze_hybrid.py

Loads output/hybrid_predictions.json, computes accuracy metrics, and produces:
  - A terminal report
  - hybrid_report/report.txt          — full text report
  - hybrid_report/*.png               — 8 analysis charts (mirroring
                                         visualize_results.py style)

Charts produced:
  1. 01_routing_overview.png          — routing split donut + success/fail stacked bar
  2. 02_accuracy_comparison.png       — baseline vs hybrid accuracy bar
  3. 03_error_type_breakdown.png      — error-type counts (baseline vs hybrid)
  4. 04_routing_confidence_matrix.png — route decision vs actual outcome heatmap
  5. 05_method_accuracy.png           — regex vs llm accuracy comparison
  6. 06_error_by_method.png           — error-type breakdown per routing method
  7. 07_text_length_vs_accuracy.png   — paragraph length distribution correct vs failed
  8. 08_summary_card.png              — text summary decision card
"""

import json
import textwrap
from collections import defaultdict, Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PREDICTIONS_PATH = Path("output/hybrid_predictions.json")
OUT_DIR          = Path("hybrid_report")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_ACCURACY = 86.93
BASELINE_FAILED   = 123
BASELINE_TOTAL    = 941

BASELINE_ERROR_COUNTS = {
    "mixed": 31,
    "spurious_extraction": 76,
    "under_extraction": 4,
    "over_extraction": 4,
    "complete_miss": 8,
}

# ---------------------------------------------------------------------------
# Shared style (mirrors visualize_results.py)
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


def save(fig: plt.Figure, name: str) -> None:
    out = OUT_DIR / name
    fig.savefig(out, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved -> {out}")


# ---------------------------------------------------------------------------
# Load & compute metrics
# ---------------------------------------------------------------------------
with PREDICTIONS_PATH.open(encoding="utf-8") as fh:
    predictions: list[dict] = json.load(fh)

total   = len(predictions)
perfect = 0
failed_cases: list[dict] = []
error_counts: dict[str, int]  = defaultdict(int)
route_correct: dict[str, int] = defaultdict(int)
route_total:   dict[str, int] = defaultdict(int)

# For text-length analysis
text_lengths_correct: list[int] = []
text_lengths_failed:  list[int] = []

# Per-method error breakdown
method_errors: dict[str, Counter] = defaultdict(Counter)

for item in predictions:
    uid       = item["paragraph_id"]
    predicted = set(item.get("predicted_ids", []))
    truth     = set(item.get("ground_truth_ids", []))
    route     = item.get("method", "unknown")
    text_len  = len(item.get("text", ""))

    route_total[route] += 1

    if predicted == truth:
        perfect += 1
        route_correct[route] += 1
        text_lengths_correct.append(text_len)
        method_errors[route]["perfect"] += 1
        continue

    fp = predicted - truth
    fn = truth - predicted

    if truth and not predicted:
        etype = "complete_miss"
    elif not truth and predicted:
        etype = "spurious_extraction"
    elif fp and not fn:
        etype = "over_extraction"
    elif fn and not fp:
        etype = "under_extraction"
    else:
        etype = "mixed"

    error_counts[etype] += 1
    method_errors[route][etype] += 1
    text_lengths_failed.append(text_len)
    failed_cases.append({
        "paragraph_id":    uid,
        "method":          route,
        "error_type":      etype,
        "false_positives": sorted(fp),
        "false_negatives": sorted(fn),
    })

failed       = len(failed_cases)
accuracy     = round(100 * perfect / total, 2) if total else 0
improvement  = round(accuracy - BASELINE_ACCURACY, 2)
cases_resolved = BASELINE_FAILED - failed

# Route breakdown for routing overview (GREEN/RED/UNCLASSIFIED as route values)
# 'route' in predictions is the traffic-cop colour; 'method' is regex/llm.
# We reconstruct colour counts from the raw predictions.
colour_source: dict[str, Counter] = defaultdict(Counter)
for item in predictions:
    colour = item.get("route", "UNCLASSIFIED")
    predicted = set(item.get("predicted_ids", []))
    truth     = set(item.get("ground_truth_ids", []))
    src = "success" if predicted == truth else "failure"
    colour_source[colour][src] += 1

colour_totals = {c: sum(v.values()) for c, v in colour_source.items()}

# ---------------------------------------------------------------------------
# Terminal + file report
# ---------------------------------------------------------------------------
SEP  = "-" * 64
SEP2 = "=" * 64

lines = [
    SEP2,
    "  HYBRID ROUTER  -  EVALUATION REPORT",
    SEP2,
    f"  Total paragraphs          : {total}",
    f"  Perfect matches           : {perfect}",
    f"  Failed paragraphs         : {failed}",
    f"  Hybrid accuracy           : {accuracy} %",
    f"  Baseline accuracy         : {BASELINE_ACCURACY} %",
    f"  Improvement               : +{improvement} pp",
    f"  Cases resolved vs baseline: {cases_resolved} / {BASELINE_FAILED}",
    "",
    "  Accuracy by routing method:",
]
for method in sorted(route_total):
    n_c = route_correct[method]
    n_t = route_total[method]
    pct = round(100 * n_c / n_t, 2) if n_t else 0
    lines.append(f"    {method:<10s}: {n_c:>4} / {n_t:<4}  ({pct} %)")

lines += ["", "  Remaining error-type breakdown:"]
for etype, count in sorted(error_counts.items(), key=lambda x: -x[1]):
    pct = round(100 * count / failed, 1) if failed else 0
    bar = "#" * count
    lines.append(f"    {etype:<25s}: {count:>4}  ({pct:>5.1f}%)  {bar}")

lines += [
    SEP2,
    "",
    "  Routing colour split:",
]
for colour in ("GREEN", "RED", "UNCLASSIFIED"):
    n = colour_totals.get(colour, 0)
    pct = round(100 * n / total, 1) if total else 0
    lines.append(f"    {colour:<15s}: {n:>4}  ({pct} %)")

lines += [SEP2]

report_text = "\n".join(lines)
print(report_text)

txt_path = OUT_DIR / "report.txt"
with txt_path.open("w", encoding="utf-8") as fh:
    fh.write(report_text + "\n")
print(f"\n  Report saved -> {txt_path}")


# ===========================================================================
# Plot 1 - Routing Overview (donut + stacked bar)
# ===========================================================================
def plot_routing_overview() -> None:
    colours_order = ["GREEN", "RED", "UNCLASSIFIED"]
    colour_map    = {"GREEN": GREEN, "RED": RED, "UNCLASSIFIED": GREY}

    sizes  = [colour_totals.get(c, 0) for c in colours_order]
    colors = [colour_map[c] for c in colours_order]
    labels = [
        f"{c}\n{colour_totals.get(c, 0)} ({colour_totals.get(c, 0)/total:.0%})"
        for c in colours_order
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(
        "Routing Decision Overview\n"
        "GREEN = regex baseline   |   RED / UNCLASSIFIED = LLM",
        fontsize=14, fontweight="bold", y=1.02,
    )

    # Donut
    ax = axes[0]
    wedges, _ = ax.pie(
        sizes, colors=colors, startangle=90,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
    )
    ax.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.2),
              frameon=False, fontsize=10)
    ax.set_title("Paragraph Routing Split", pad=12)

    # Stacked bar
    ax2 = axes[1]
    succ_vals = [colour_source.get(c, Counter()).get("success", 0) for c in colours_order]
    fail_vals = [colour_source.get(c, Counter()).get("failure", 0) for c in colours_order]
    x = np.arange(len(colours_order))
    w = 0.5
    ax2.bar(x, succ_vals, w, label="Correct prediction", color=GREEN, alpha=0.85)
    ax2.bar(x, fail_vals, w, bottom=succ_vals, label="Wrong prediction", color=RED, alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(colours_order)
    ax2.set_ylabel("Number of paragraphs")
    ax2.set_title("Prediction Accuracy\nby Colour Bucket")
    ax2.legend(frameon=False)
    for i, (sv, fv) in enumerate(zip(succ_vals, fail_vals)):
        tot = sv + fv
        if tot:
            ax2.text(i, tot + 0.5, f"{sv/tot:.0%}\naccuracy",
                     ha="center", fontsize=9, color=DARK)

    fig.tight_layout()
    save(fig, "01_routing_overview.png")


# ===========================================================================
# Plot 2 - Accuracy Comparison
# ===========================================================================
def plot_accuracy_comparison() -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["Regex Baseline", "Hybrid (Regex + LLM)"]
    values = [BASELINE_ACCURACY, accuracy]
    bars   = ax.bar(labels, values, color=[RED, GREEN], width=0.45, zorder=3)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{val}%",
            ha="center", va="bottom", fontsize=13, fontweight="bold",
        )

    ax.set_ylim(80, 101)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Accuracy: Regex Baseline vs Hybrid Router")
    ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)

    ax.annotate(
        f"+{improvement} pp",
        xy=(1, accuracy),
        xytext=(1.3, (BASELINE_ACCURACY + accuracy) / 2),
        arrowprops=dict(arrowstyle="->", color=DARK),
        fontsize=11, color=DARK,
    )

    fig.tight_layout()
    save(fig, "02_accuracy_comparison.png")


# ===========================================================================
# Plot 3 - Error Type Breakdown (baseline vs hybrid grouped)
# ===========================================================================
def plot_error_type_breakdown() -> None:
    ALL_ERROR_TYPES = ["mixed", "spurious_extraction", "under_extraction",
                       "over_extraction", "complete_miss"]
    b_vals = [BASELINE_ERROR_COUNTS.get(et, 0) for et in ALL_ERROR_TYPES]
    h_vals = [error_counts.get(et, 0) for et in ALL_ERROR_TYPES]

    x     = np.arange(len(ALL_ERROR_TYPES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    bars_b = ax.bar(x - width / 2, b_vals, width, label=f"Baseline (n={BASELINE_FAILED})",
                    color=RED, alpha=0.5, edgecolor="white")
    bars_h = ax.bar(x + width / 2, h_vals, width, label=f"Hybrid (n={failed})",
                    color=BLUE, edgecolor="white")

    for bar, val in zip(bars_b, b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.2,
                str(val), ha="center", fontsize=9, color="gray")
    for bar, val in zip(bars_h, h_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.2,
                str(val), ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([et.replace("_", "\n") for et in ALL_ERROR_TYPES], fontsize=9)
    ax.set_ylabel("Number of failed cases")
    ax.set_title("Remaining Errors: Baseline vs Hybrid")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)

    fig.tight_layout()
    save(fig, "03_error_type_breakdown.png")


# ===========================================================================
# Plot 4 - Routing Confidence Matrix
# ===========================================================================
def plot_confidence_matrix() -> None:
    green_success = colour_source.get("GREEN", Counter()).get("success", 0)
    green_failure = colour_source.get("GREEN", Counter()).get("failure", 0)
    red_success   = (colour_source.get("RED",          Counter()).get("success", 0) +
                     colour_source.get("UNCLASSIFIED",  Counter()).get("success", 0))
    red_failure   = (colour_source.get("RED",          Counter()).get("failure", 0) +
                     colour_source.get("UNCLASSIFIED",  Counter()).get("failure", 0))

    matrix = np.array([[green_success, green_failure],
                       [red_success,   red_failure]])

    cell_labels = [
        ["True Positive\n(NLP routed correctly\nand succeeded)",
         "False Negative\n(NLP routed but\nactually failed)"],
        ["True Negative\n(LLM used safely,\nNLP would have passed)",
         "True Negative\n(LLM used correctly,\nNLP would have failed)"],
    ]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Prediction Correct", "Prediction Wrong"], fontsize=11)
    ax.set_yticklabels(["Routed to NLP\n(GREEN)", "Routed to LLM\n(RED/UNCLASSIFIED)"],
                       fontsize=11)

    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            color = "white" if val > matrix.max() * 0.55 else DARK
            ax.text(j, i, f"{val}\n{cell_labels[i][j]}",
                    ha="center", va="center", fontsize=9, color=color,
                    fontweight="bold" if i == 0 and j == 1 else "normal")

    ax.set_title("Routing Confidence Matrix\n"
                 "Routing decision vs actual prediction outcome", pad=14)
    plt.colorbar(im, ax=ax, label="Paragraph count", fraction=0.04)
    fig.tight_layout()
    save(fig, "04_routing_confidence_matrix.png")


# ===========================================================================
# Plot 5 - Method Accuracy (regex vs llm)
# ===========================================================================
def plot_method_accuracy() -> None:
    methods = sorted(route_total)
    n_correct = [route_correct[m] for m in methods]
    n_failed  = [route_total[m] - route_correct[m] for m in methods]
    pcts      = [100 * route_correct[m] / route_total[m]
                 if route_total[m] else 0 for m in methods]

    x = np.arange(len(methods))
    w = 0.5

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Method-level Performance: Regex vs LLM", fontsize=14,
                 fontweight="bold")

    # Stacked count bars
    ax = axes[0]
    ax.bar(x, n_correct, w, label="Correct", color=GREEN, alpha=0.85)
    ax.bar(x, n_failed,  w, bottom=n_correct, label="Failed", color=RED, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in methods])
    ax.set_ylabel("Number of paragraphs")
    ax.set_title("Paragraph Count by Outcome")
    ax.legend(frameon=False)
    for i, (tot, pct) in enumerate(zip(route_total.values(), pcts)):
        ax.text(i, tot + 0.5, f"{pct:.1f}%\naccuracy",
                ha="center", fontsize=10, color=DARK)

    # Accuracy bar
    ax2 = axes[1]
    bar_colors = [GREEN if p >= BASELINE_ACCURACY else AMBER for p in pcts]
    bars = ax2.bar(x, pcts, w, color=bar_colors, edgecolor="white")
    ax2.axhline(BASELINE_ACCURACY, color=RED, linestyle="--", linewidth=1.5,
                label=f"Baseline ({BASELINE_ACCURACY}%)")
    ax2.axhline(accuracy, color=GREEN, linestyle="--", linewidth=1.5,
                label=f"Hybrid overall ({accuracy}%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.upper() for m in methods])
    ax2.set_ylim(60, 102)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy vs Baselines")
    ax2.legend(frameon=False, fontsize=9)
    for bar, val in zip(bars, pcts):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.4, f"{val:.1f}%",
                 ha="center", fontsize=10, fontweight="bold")

    fig.tight_layout()
    save(fig, "05_method_accuracy.png")


# ===========================================================================
# Plot 6 - Error Distribution by Method
# ===========================================================================
def plot_error_by_method() -> None:
    methods    = sorted(route_total)
    ALL_ETYPES = ["perfect", "mixed", "spurious_extraction",
                  "under_extraction", "over_extraction", "complete_miss"]
    etype_colors = {
        "perfect":            GREEN,
        "mixed":              AMBER,
        "spurious_extraction": RED,
        "under_extraction":   BLUE,
        "over_extraction":    PURPLE,
        "complete_miss":      DARK,
    }

    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 5),
                             sharey=False)
    if len(methods) == 1:
        axes = [axes]
    fig.suptitle("Error Distribution by Routing Method", fontsize=14,
                 fontweight="bold")

    for ax, method in zip(axes, methods):
        counter = method_errors[method]
        etypes  = [et for et in ALL_ETYPES if counter.get(et, 0) > 0]
        values  = [counter[et] for et in etypes]
        colors  = [etype_colors[et] for et in etypes]
        n_total = route_total[method]

        wedges, texts, autotexts = ax.pie(
            values, colors=colors, startangle=90,
            autopct=lambda p: f"{p:.1f}%" if p > 3 else "",
            wedgeprops=dict(edgecolor="white", linewidth=1.5),
        )
        for at in autotexts:
            at.set_fontsize(9)

        ax.set_title(f"{method.upper()}\n(n={n_total})", pad=12)

        legend_patches = [
            mpatches.Patch(color=etype_colors[et], label=f"{et.replace('_',' ')} ({counter[et]})")
            for et in etypes
        ]
        ax.legend(handles=legend_patches, loc="lower center",
                  bbox_to_anchor=(0.5, -0.32), frameon=False, fontsize=8.5)

    fig.tight_layout()
    save(fig, "06_error_by_method.png")


# ===========================================================================
# Plot 7 - Text Length vs Accuracy
# ===========================================================================
def plot_text_length_vs_accuracy() -> None:
    if not text_lengths_correct and not text_lengths_failed:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Paragraph Text Length vs Prediction Outcome", fontsize=14,
                 fontweight="bold")

    # Box plot
    ax = axes[0]
    data_to_plot = []
    tick_labels  = []
    if text_lengths_correct:
        data_to_plot.append(text_lengths_correct)
        tick_labels.append(f"Correct\n(n={len(text_lengths_correct)})")
    if text_lengths_failed:
        data_to_plot.append(text_lengths_failed)
        tick_labels.append(f"Failed\n(n={len(text_lengths_failed)})")

    bp = ax.boxplot(data_to_plot, patch_artist=True, widths=0.4,
                    medianprops=dict(color=DARK, linewidth=2))
    box_colors = [GREEN, RED]
    for patch, color in zip(bp["boxes"], box_colors[:len(data_to_plot)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("Character count")
    ax.set_title("Length Distribution (Box Plot)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)

    # Histogram overlay
    ax2 = axes[1]
    bins = np.linspace(
        0,
        max(max(text_lengths_correct or [0]), max(text_lengths_failed or [0])) + 50,
        40,
    )
    if text_lengths_correct:
        ax2.hist(text_lengths_correct, bins=bins, color=GREEN, alpha=0.6,
                 label=f"Correct (n={len(text_lengths_correct)})")
    if text_lengths_failed:
        ax2.hist(text_lengths_failed, bins=bins, color=RED, alpha=0.6,
                 label=f"Failed (n={len(text_lengths_failed)})")
    ax2.set_xlabel("Character count")
    ax2.set_ylabel("Number of paragraphs")
    ax2.set_title("Length Distribution (Histogram)")
    ax2.legend(frameon=False)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    save(fig, "07_text_length_vs_accuracy.png")


# ===========================================================================
# Plot 8 - Summary Decision Card
# ===========================================================================
def plot_summary_card() -> None:
    fig = plt.figure(figsize=(14, 7))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.08)

    def card(ax, title, colour, lines) -> None:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.03, 0.03), 0.94, 0.94,
            boxstyle="round,pad=0.02",
            linewidth=2, edgecolor=colour,
            facecolor=colour + "18",
        ))
        ax.text(0.5, 0.93, title, ha="center", va="top",
                fontsize=13, fontweight="bold", color=colour)
        for i, line in enumerate(lines):
            ax.text(0.07, 0.84 - i * 0.085, line, ha="left", va="top",
                    fontsize=9.5, color=DARK)

    # Left card: overall results
    ax_l = fig.add_subplot(gs[0])
    green_n = colour_totals.get("GREEN", 0)
    llm_n   = colour_totals.get("RED", 0) + colour_totals.get("UNCLASSIFIED", 0)
    regex_acc = (round(100 * route_correct.get("regex", 0) /
                       route_total.get("regex", 1), 1))
    llm_acc   = (round(100 * route_correct.get("llm", 0) /
                       route_total.get("llm", 1), 1))

    left_lines = [
        f"Total paragraphs  : {total}",
        f"Perfect matches   : {perfect}  ({accuracy}%)",
        f"Failed paragraphs : {failed}",
        f"Cases resolved    : {cases_resolved} / {BASELINE_FAILED}",
        "",
        f"Baseline accuracy : {BASELINE_ACCURACY}%",
        f"Hybrid accuracy   : {accuracy}%  (+{improvement} pp)",
        "",
        f"Routed to NLP     : {green_n}  ({green_n/total:.0%})",
        f"Routed to LLM     : {llm_n}  ({llm_n/total:.0%})",
        "",
        f"Regex accuracy    : {regex_acc}%",
        f"LLM accuracy      : {llm_acc}%",
    ]
    card(ax_l, "HYBRID ROUTER RESULTS", BLUE, left_lines)

    # Right card: top remaining failure modes
    ax_r = fig.add_subplot(gs[1])
    sorted_errors = sorted(error_counts.items(), key=lambda x: -x[1])
    right_lines = [
        "Remaining failure breakdown:",
        "",
    ]
    for etype, count in sorted_errors:
        pct = round(100 * count / failed, 1) if failed else 0
        right_lines.append(f"  {etype.replace('_',' '):<22}: {count} ({pct}%)")

    right_lines += [
        "",
        "Error comparison (baseline -> hybrid):",
        "",
    ]
    for etype in ["spurious_extraction", "mixed", "complete_miss"]:
        b = BASELINE_ERROR_COUNTS.get(etype, 0)
        h = error_counts.get(etype, 0)
        right_lines.append(f"  {etype.replace('_',' '):<22}: {b} -> {h}")

    card(ax_r, "FAILURE ANALYSIS", RED, right_lines)

    fig.suptitle("Hybrid Router  -  Executive Summary", fontsize=15,
                 fontweight="bold", y=1.01)
    save(fig, "08_summary_card.png")


# ---------------------------------------------------------------------------
# Run all plots
# ---------------------------------------------------------------------------
print("\nGenerating graphs...")
plot_routing_overview()
plot_accuracy_comparison()
plot_error_type_breakdown()
plot_confidence_matrix()
plot_method_accuracy()
plot_error_by_method()
plot_text_length_vs_accuracy()
plot_summary_card()

print(f"\nAll done. 8 graphs and report saved to '{OUT_DIR}/'.")