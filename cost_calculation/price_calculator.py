"""
price_calculator.py

Estimates AWS Bedrock token costs for the hybrid router across all available
Claude models. Accounts for the GREEN / RED / UNCLASSIFIED routing split
observed in your document (from the routing overview chart):
  GREEN        = 218 paragraphs  -> regex only, $0 LLM cost
  RED          = 328 paragraphs  -> routed to LLM
  UNCLASSIFIED = 395 paragraphs  -> routed to LLM

Supports on-demand and batch (50% off) pricing modes.
Supports single-run and scaled (monthly / annual) projections.

Usage:
    python price_calculator.py
    python price_calculator.py --docs 10000 --mode batch
    python price_calculator.py --avg-input 600 --avg-output 150 --mode both
"""

import argparse
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Claude model catalogue on AWS Bedrock — on-demand pricing (us-east-1)
# Prices in USD per 1,000 tokens.  Source: aws.amazon.com/bedrock/pricing
# Last verified: March 2026
# ---------------------------------------------------------------------------
@dataclass
class ModelPricing:
    display_name:    str
    model_id:        str
    input_per_1k:    float   # USD per 1,000 input tokens
    output_per_1k:   float   # USD per 1,000 output tokens
    context_window:  str
    generation:      str     # "current" | "legacy"

CLAUDE_MODELS: list[ModelPricing] = [
    # --- Current generation ---
    ModelPricing("Claude Haiku 4.5",         "anthropic.claude-haiku-4-5-20251001",       0.001000, 0.005000, "200K", "current"),
    ModelPricing("Claude Sonnet 4.6",        "anthropic.claude-sonnet-4-6",               0.003000, 0.015000, "200K", "current"),
    ModelPricing("Claude Opus 4.6",          "anthropic.claude-opus-4-6",                 0.005000, 0.025000, "200K", "current"),

    # --- Previous generation (still available on Bedrock) ---
    ModelPricing("Claude 3.7 Sonnet",        "anthropic.claude-3-7-sonnet-20250219-v1:0", 0.003000, 0.015000, "200K", "legacy"),
    ModelPricing("Claude 3.5 Haiku",         "anthropic.claude-3-5-haiku-20241022-v1:0",  0.000800, 0.004000, "200K", "legacy"),
    ModelPricing("Claude 3.5 Sonnet v2",     "anthropic.claude-3-5-sonnet-20241022-v2:0", 0.003000, 0.015000, "200K", "legacy"),
    ModelPricing("Claude 3.5 Sonnet (orig)", "anthropic.claude-3-5-sonnet-20240620-v1:0", 0.006000, 0.030000, "200K", "legacy"),  # public extended access premium
    ModelPricing("Claude 3 Opus",            "anthropic.claude-3-opus-20240229-v1:0",      0.015000, 0.075000, "200K", "legacy"),
    ModelPricing("Claude 3 Sonnet",          "anthropic.claude-3-sonnet-20240229-v1:0",    0.003000, 0.015000, "200K", "legacy"),
    ModelPricing("Claude 3 Haiku",           "anthropic.claude-3-haiku-20240307-v1:0",     0.000250, 0.001250, "200K", "legacy"),  # your current model
]

BATCH_DISCOUNT = 0.50   # Bedrock batch inference = 50% off on-demand

# ---------------------------------------------------------------------------
# Routing split (from your Routing Decision Overview chart)
# ---------------------------------------------------------------------------
ROUTING = {
    "GREEN":        218,   # regex only — no LLM cost
    "RED":          328,   # routed to LLM
    "UNCLASSIFIED": 395,   # routed to LLM
}
TOTAL_PARAGRAPHS = sum(ROUTING.values())   # 941
LLM_PARAGRAPHS   = ROUTING["RED"] + ROUTING["UNCLASSIFIED"]

# ---------------------------------------------------------------------------
# Prompt overhead — tokens added by the prompt template itself (eval_prompt.txt)
# Adjust if your template grows significantly.
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE_OVERHEAD_TOKENS = 180   # conservative estimate

# ---------------------------------------------------------------------------
# Cost calculation
# ---------------------------------------------------------------------------
def estimate_cost(
    model: ModelPricing,
    avg_input_tokens: int,
    avg_output_tokens: int,
    n_llm_calls: int,
    batch: bool = False,
) -> dict:
    multiplier = BATCH_DISCOUNT if batch else 1.0

    total_input_tokens  = n_llm_calls * (avg_input_tokens + PROMPT_TEMPLATE_OVERHEAD_TOKENS)
    total_output_tokens = n_llm_calls * avg_output_tokens

    input_cost  = (total_input_tokens  / 1000) * model.input_per_1k  * multiplier
    output_cost = (total_output_tokens / 1000) * model.output_per_1k * multiplier
    total_cost  = input_cost + output_cost

    return {
        "total_input_tokens":  total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "input_cost":          input_cost,
        "output_cost":         output_cost,
        "total_cost":          total_cost,
    }

# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------
def print_report(
    avg_input: int,
    avg_output: int,
    n_docs: int,
    mode: str,
) -> None:
    # Scale the routing counts proportionally for n_docs
    scale            = n_docs / TOTAL_PARAGRAPHS
    llm_calls        = round(LLM_PARAGRAPHS * scale)
    green_calls      = round(ROUTING["GREEN"] * scale)

    modes = []
    if mode in ("ondemand", "both"):
        modes.append(("On-Demand", False))
    if mode in ("batch", "both"):
        modes.append(("Batch (50% off)", True))

    header = (
        f"\n{'=' * 76}\n"
        f"  HYBRID ROUTER — AWS BEDROCK COST ESTIMATE\n"
        f"{'=' * 76}\n"
        f"  Documents in run        : {n_docs:,}\n"
        f"  Total LLM calls         : {llm_calls:,}  "
        f"(RED {round(ROUTING['RED']*scale):,} + UNCLASSIFIED {round(ROUTING['UNCLASSIFIED']*scale):,})\n"
        f"  Regex-only paragraphs   : {green_calls:,}  (GREEN — $0 LLM cost)\n"
        f"  Avg input tokens / call : {avg_input:,}  "
        f"(+ {PROMPT_TEMPLATE_OVERHEAD_TOKENS} template overhead)\n"
        f"  Avg output tokens / call: {avg_output:,}\n"
    )
    print(header)

    for mode_label, batch in modes:
        print(f"  {'─' * 72}")
        print(f"  PRICING MODE: {mode_label}")
        print(f"  {'─' * 72}")
        print(f"  {'Model':<28} {'Input $/1K':>10} {'Out $/1K':>10} "
              f"{'Input $':>10} {'Output $':>10} {'TOTAL $':>11}  Gen")
        print(f"  {'-'*28} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*11}  ---")

        for m in CLAUDE_MODELS:
            c = estimate_cost(m, avg_input, avg_output, llm_calls, batch)
            current_marker = " ◀ you" if m.model_id == "anthropic.claude-3-haiku-20240307-v1:0" else ""
            in_rate  = m.input_per_1k  * (BATCH_DISCOUNT if batch else 1)
            out_rate = m.output_per_1k * (BATCH_DISCOUNT if batch else 1)
            print(
                f"  {m.display_name:<28} "
                f"${in_rate:>8.5f}  "
                f"${out_rate:>8.5f}  "
                f"${c['input_cost']:>8.4f}  "
                f"${c['output_cost']:>8.4f}  "
                f"${c['total_cost']:>9.4f}  "
                f"{m.generation}{current_marker}"
            )

        print()

    # Monthly / annual projections using on-demand rates
    print(f"  {'─' * 72}")
    print(f"  SCALE PROJECTIONS (on-demand, current run as one batch)")
    print(f"  {'─' * 72}")
    print(f"  {'Model':<28}  {'x1 run':>10}  {'x30 (mo)':>10}  {'x365 (yr)':>12}")
    print(f"  {'-'*28}  {'-'*10}  {'-'*10}  {'-'*12}")
    for m in CLAUDE_MODELS:
        c        = estimate_cost(m, avg_input, avg_output, llm_calls, False)
        monthly  = c["total_cost"] * 30
        annual   = c["total_cost"] * 365
        current_marker = " ◀ you" if m.model_id == "anthropic.claude-3-haiku-20240307-v1:0" else ""
        print(
            f"  {m.display_name:<28}  "
            f"${c['total_cost']:>9.4f}  "
            f"${monthly:>9.2f}  "
            f"${annual:>11.2f}{current_marker}"
        )

    print(f"\n  {'─' * 72}")
    print(f"  NOTE: Regex (GREEN) path has zero token cost.")
    print(f"  Batch inference saves 50% but results arrive within 24 hours.")
    print(f"  Prices sourced from aws.amazon.com/bedrock/pricing — March 2026.")
    print(f"  Always verify current rates before budgeting.")
    print(f"{'=' * 76}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Estimate AWS Bedrock costs for the hybrid router."
    )
    parser.add_argument(
        "--docs", type=int, default=TOTAL_PARAGRAPHS,
        help=f"Number of paragraphs to cost (default: {TOTAL_PARAGRAPHS}, one full document run).",
    )
    parser.add_argument(
        "--avg-input", type=int, default=400,
        help="Average input tokens per LLM call, excluding template overhead (default: 400).",
    )
    parser.add_argument(
        "--avg-output", type=int, default=80,
        help="Average output tokens per LLM call (default: 80 — short JSON arrays).",
    )
    parser.add_argument(
        "--mode", choices=["ondemand", "batch", "both"], default="both",
        help="Pricing mode to display (default: both).",
    )
    args = parser.parse_args()

    print_report(
        avg_input=args.avg_input,
        avg_output=args.avg_output,
        n_docs=args.docs,
        mode=args.mode,
    )
