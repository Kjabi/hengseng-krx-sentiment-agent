"""End-to-end sentiment ingestion, alignment, walk-forward prediction, and reporting pipeline."""

from __future__ import annotations

import logging
import os
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from hs_sentiment.config import ALL_ASSETS, AssetSpec
from hs_sentiment.features.feature_engineering import align_sentiment_to_bars
from hs_sentiment.features.sentiment_nlp import enrich_posts_and_news
from hs_sentiment.features.support_resistance import compute_support_resistance
from hs_sentiment.ingestion.apify_scrapers import ApifySocialScraper
from hs_sentiment.ingestion.benchmark_feed import fetch_hybrid_social_and_news
from hs_sentiment.ingestion.exa_news import ExaNewsIngestor
from hs_sentiment.ingestion.market_data import fetch_ohlcv_bars
from hs_sentiment.ingestion.tavily_news import TavilyNewsIngestor
from hs_sentiment.modeling.position_sizing import determine_signal_and_position
from hs_sentiment.modeling.walk_forward import run_walk_forward_prediction
from hs_sentiment.models import AssetPredictionReport, NewsArticle, SocialPost
from hs_sentiment.reporting.charts import generate_all_charts
from hs_sentiment.reporting.html_report import write_reports

logger = logging.getLogger(__name__)

RunMode = Literal["auto", "live", "hybrid"]


def _has_real_key(env_name: str) -> bool:
    val = os.getenv(env_name, "").strip()
    return bool(val) and ("xxxx" not in val)


def _resolve_mode(mode: RunMode) -> Literal["live", "hybrid"]:
    if mode == "live":
        return "live"
    if mode == "hybrid":
        return "hybrid"
    if (_has_real_key("APIFY_API_TOKEN") or _has_real_key("APIFY_TOKEN")) and _has_real_key("EXA_API_KEY"):
        return "live"
    return "hybrid"


def run_pipeline(
    mode: RunMode = "auto",
    lookback_days: int = 10,
    price_period: str = "60d",
    interval: str = "1h",
    output_dir: str | Path = "outputs",
    assets: Optional[List[AssetSpec]] = None,
) -> Tuple[List[AssetPredictionReport], Dict[str, Path]]:
    load_dotenv()
    resolved_mode = _resolve_mode(mode)
    target_assets = assets or ALL_ASSETS
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    apify_scraper: Optional[ApifySocialScraper] = None
    exa_ingestor: Optional[ExaNewsIngestor] = None
    tavily_ingestor: Optional[TavilyNewsIngestor] = None
    if _has_real_key("EXA_API_KEY"):
        exa_ingestor = ExaNewsIngestor()
    if _has_real_key("TAVILY_API_KEY"):
        tavily_ingestor = TavilyNewsIngestor()
    if resolved_mode == "live":
        apify_scraper = ApifySocialScraper()

    reports: List[AssetPredictionReport] = []
    oos_traces: Dict[str, pd.DataFrame] = {}
    agg_feature_weights: Dict[str, List[float]] = {}

    for asset in target_assets:
        logger.info("=== Processing %s (%s | %s) ===", asset.ticker, asset.name, asset.exchange)
        price_df, price_prov = fetch_ohlcv_bars(
            asset,
            period=price_period,
            interval=interval,
            synthetic_fallback=(resolved_mode != "live"),
        )

        posts: List[SocialPost]
        articles: List[NewsArticle]
        if resolved_mode == "live":
            assert apify_scraper is not None
            posts = apify_scraper.scrape_asset(asset, lookback_days=lookback_days)
            articles = []
            if exa_ingestor is not None:
                articles.extend(exa_ingestor.fetch_asset_news(asset, lookback_days=lookback_days))
            if tavily_ingestor is not None:
                try:
                    articles.extend(tavily_ingestor.fetch_asset_news(asset, lookback_days=lookback_days, max_results=6))
                except Exception as exc:
                    logger.warning("Tavily fetch failed for %s: %s", asset.ticker, exc)

            if mode == "auto" and len(posts) < 5:
                # Fallback if Apify actors require console permission approval or paid rental
                bench_posts, bench_articles, feed_prov = fetch_hybrid_social_and_news(
                    asset, price_df=price_df, lookback_days=lookback_days
                )
                posts = posts + bench_posts
                if not articles:
                    articles = bench_articles
                else:
                    articles = articles + [a for a in bench_articles if a.source != "benchmark_news"]
                provenance = f"live_exa{'_tavily' if tavily_ingestor else ''}+{price_prov}+{feed_prov}"
            else:
                provenance = f"live_apify_exa{'_tavily' if tavily_ingestor else ''}+{price_prov}"
        else:
            posts, articles, feed_prov = fetch_hybrid_social_and_news(
                asset, price_df=price_df, lookback_days=lookback_days
            )
            if exa_ingestor is not None:
                try:
                    articles = exa_ingestor.fetch_asset_news(asset, lookback_days=lookback_days) + articles
                except Exception as exc:
                    logger.warning("Exa fetch failed for %s: %s", asset.ticker, exc)
            if tavily_ingestor is not None:
                try:
                    articles = tavily_ingestor.fetch_asset_news(asset, lookback_days=lookback_days, max_results=6) + articles
                except Exception as exc:
                    logger.warning("Tavily fetch failed for %s: %s", asset.ticker, exc)
            provenance = f"{price_prov}{'+exa' if exa_ingestor else ''}{'+tavily' if tavily_ingestor else ''}+{feed_prov}"

        posts, articles = enrich_posts_and_news(posts, articles)
        aligned_df = align_sentiment_to_bars(price_df, posts, articles)
        sr_levels = compute_support_resistance(price_df)

        wf = run_walk_forward_prediction(aligned_df)
        oos_traces[asset.ticker] = wf.oos_df
        for fname, w in wf.feature_weights.items():
            agg_feature_weights.setdefault(fname, []).append(w)

        as_of_utc = price_df.index.max().to_pydatetime()
        cutoff_10d = as_of_utc - timedelta(days=lookback_days)
        posts_10d = [p for p in posts if p.published_at_utc >= cutoff_10d]
        articles_10d = [a for a in articles if a.published_at_utc >= cutoff_10d]
        source_counts = dict(Counter(p.source for p in posts_10d))

        if posts_10d:
            weights = np.array(
                [(p.engagement_weight or 1.0) * (p.credibility_weight or 1.0) for p in posts_10d],
                dtype=float,
            )
            sents = np.array([p.sentiment_raw or 0.0 for p in posts_10d], dtype=float)
            ages_hours = np.array(
                [max(0.0, (as_of_utc - p.published_at_utc).total_seconds() / 3600.0) for p in posts_10d],
                dtype=float,
            )
            recency = np.exp(-np.log(2.0) * ages_hours / 48.0)
            eff_w = weights * recency
            social_sentiment = float(np.sum(eff_w * sents) / np.sum(eff_w))
        else:
            social_sentiment = 0.0

        news_sentiment = float(np.mean([a.sentiment_raw or 0.0 for a in articles_10d])) if articles_10d else 0.0
        composite_sentiment = float(0.65 * social_sentiment + 0.35 * news_sentiment)
        crowd_news_div = float(social_sentiment - news_sentiment)

        last_row = aligned_df.iloc[-1]
        direction, position, conviction, size_pct = determine_signal_and_position(
            predicted_return_pct=wf.predicted_return_pct,
            composite_sentiment=composite_sentiment,
            crowd_news_divergence=crowd_news_div,
            atr_pct=float(last_row["atr_pct"]),
            levels=sr_levels,
            oos_directional_acc_pct=wf.metrics.directional_accuracy_pct,
        )

        reports.append(
            AssetPredictionReport(
                ticker=asset.ticker,
                exchange=asset.exchange,  # type: ignore[arg-type]
                asset_name=asset.name,
                sector=asset.sector,
                currency=asset.currency,
                as_of_utc=as_of_utc,
                current_price=round(float(last_row["close"]), 4),
                predicted_next_price=wf.predicted_next_price,
                predicted_return_pct=wf.predicted_return_pct,
                prediction_ci_low=wf.ci_low,
                prediction_ci_high=wf.ci_high,
                social_mentions_10d=len(posts_10d),
                news_mentions_10d=len(articles_10d),
                source_breakdown=source_counts,
                composite_sentiment=round(composite_sentiment, 4),
                social_sentiment=round(social_sentiment, 4),
                news_sentiment=round(news_sentiment, 4),
                crowd_news_divergence=round(crowd_news_div, 4),
                mention_zscore=round(float(last_row["mention_zscore"]), 3),
                direction=direction,
                position=position,
                position_size_pct=size_pct,
                conviction_score=conviction,
                rsi_14=round(float(last_row["rsi_14"]), 2),
                macd_hist=round(float(last_row["macd_hist_pct"]), 5),
                bb_pct_b=round(float(last_row["bb_pct_b"]), 3),
                atr_pct=round(float(last_row["atr_pct"]), 5),
                levels=sr_levels,
                oos_metrics=wf.metrics,
                top_headlines=[a.title for a in articles_10d[:3]],
                data_provenance=provenance,
            )
        )

    mean_feature_weights = {k: round(float(np.mean(v)), 4) for k, v in agg_feature_weights.items()}
    chart_paths = generate_all_charts(
        reports=reports,
        oos_traces=oos_traces,
        feature_importances=mean_feature_weights,
        charts_dir=out_path / "charts",
    )
    report_paths = write_reports(reports=reports, chart_paths=chart_paths, output_dir=out_path)
    return reports, {**report_paths, **{f"chart_{k}": v for k, v in chart_paths.items()}}
