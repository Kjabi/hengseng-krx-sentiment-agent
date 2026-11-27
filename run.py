"""Entry point: python run.py [--demo] [--real] [--subset]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hs_sentiment.config import HKEX_ASSETS, KRX_ASSETS
from hs_sentiment.pipeline import run_pipeline


def main() -> int:
    ap = argparse.ArgumentParser(description="HengSeng sentiment price prediction pipeline")
    ap.add_argument("--demo", action="store_true", help="force synthetic demo mode")
    ap.add_argument("--real", action="store_true", help="force real API mode (needs tokens)")
    ap.add_argument("--subset", action="store_true", help="run only 1 HKEX + 1 KRX asset")
    ap.add_argument("--interval", default="1d", choices=["1h", "1d"])
    args = ap.parse_args()

    if args.demo:
        import os

        os.environ["DEMO_MODE"] = "1"
    if args.real:
        import os

        os.environ["DEMO_MODE"] = "0"

    assets = [HKEX_ASSETS[0], KRX_ASSETS[0]] if args.subset else HKEX_ASSETS + KRX_ASSETS
    reports, outputs = run_pipeline(
        mode="hybrid",
        lookback_days=10,
        price_period="30d",
        interval=args.interval,
        output_dir=Path("outputs"),
        assets=assets,
    )
    for r in reports:
        print(
            f"{r.exchange:<5} {r.ticker:<10} {r.direction:<8} pos={r.position:<5} "
            f"pred={r.predicted_next_price:.2f} mentions={r.social_mentions_10d}"
        )
    print(f"\nReport: {outputs['html']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())