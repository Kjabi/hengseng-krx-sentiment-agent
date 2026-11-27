"""Command-line interface for the HengSeng & KRX Sentiment Price Prediction Agent."""

from __future__ import annotations

import argparse
import logging
from typing import List

from rich.console import Console
from rich.table import Table

from hs_sentiment.models import AssetPredictionReport
from hs_sentiment.pipeline import run_pipeline


def _print_exchange_table(console: Console, exchange: str, rows: List[AssetPredictionReport]) -> None:
    table = Table(title=f"{exchange} — Ranked by 10d Social Mentions & Sentiment", show_lines=True)
    table.add_column("Rank", justify="right", style="bold")
    table.add_column("Ticker", style="cyan bold")
    table.add_column("Asset")
    table.add_column("Spot", justify="right")
    table.add_column("Pred n+1", justify="right")
    table.add_column("Δ%", justify="right")
    table.add_column("Mentions", justify="right")
    table.add_column("Sent", justify="right")
    table.add_column("Direction")
    table.add_column("Position")
    table.add_column("S1 / R1", justify="right")
    table.add_column("OOS DirAcc / MAPE", justify="right")

    sorted_rows = sorted(rows, key=lambda r: (r.social_mentions_10d, r.composite_sentiment), reverse=True)
    for idx, r in enumerate(sorted_rows, start=1):
        dir_color = "green" if r.direction == "BULLISH" else ("red" if r.direction == "BEARISH" else "white")
        table.add_row(
            str(idx),
            r.ticker,
            r.asset_name,
            f"{r.current_price:.2f} {r.currency}",
            f"{r.predicted_next_price:.2f}",
            f"[{dir_color}]{r.predicted_return_pct:+.2f}%[/{dir_color}]",
            str(r.social_mentions_10d),
            f"{r.composite_sentiment:+.3f}",
            f"[{dir_color}]{r.direction}[/{dir_color}]",
            f"{r.position} ({r.position_size_pct:.1f}%)",
            f"{r.levels.support_1:.2f} / {r.levels.resistance_1:.2f}",
            f"{r.oos_metrics.directional_accuracy_pct:.1f}% / {r.oos_metrics.mape_pct:.2f}%",
        )
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="HengSeng (HKEX) & KRX Sentiment Price Prediction Agent")
    parser.add_argument("--mode", choices=["auto", "live", "hybrid"], default="auto")
    parser.add_argument("--lookback-days", type=int, default=10)
    parser.add_argument("--price-period", default="60d")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    console = Console()
    console.print("[bold cyan]Running HengSeng (HKEX) & KRX Sentiment Price Prediction Agent...[/bold cyan]")
    reports, outputs = run_pipeline(
        mode=args.mode,
        lookback_days=args.lookback_days,
        price_period=args.price_period,
        interval=args.interval,
        output_dir=args.output_dir,
    )

    for exch in ("HKEX", "KRX"):
        _print_exchange_table(console, exch, [r for r in reports if r.exchange == exch])

    console.print("\n[bold green]Generated Deliverables:[/bold green]")
    for k, p in outputs.items():
        console.print(f"  • {k}: [underline]{p}[/underline]")


if __name__ == "__main__":
    main()
