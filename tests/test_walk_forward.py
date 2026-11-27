"""Tests for walk-forward out-of-sample validation and Apify/Exa parsing."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from hs_sentiment.config import HKEX_ASSETS
from hs_sentiment.features.feature_engineering import align_sentiment_to_bars
from hs_sentiment.features.sentiment_nlp import enrich_posts_and_news
from hs_sentiment.ingestion.apify_scrapers import _parse_utc_timestamp
from hs_sentiment.ingestion.benchmark_feed import fetch_hybrid_social_and_news
from hs_sentiment.ingestion.market_data import compute_technical_indicators
from hs_sentiment.modeling.walk_forward import run_walk_forward_prediction


def test_timestamp_parsing_variants():
    dt_sec = _parse_utc_timestamp(1730000000)
    dt_ms = _parse_utc_timestamp(1730000000000)
    dt_iso = _parse_utc_timestamp("2026-11-20T08:30:00+08:00")
    assert dt_sec.tzinfo == timezone.utc
    assert dt_ms.tzinfo == timezone.utc
    assert dt_iso.tzinfo == timezone.utc
    assert dt_iso.hour == 0 and dt_iso.minute == 30


def test_walk_forward_produces_valid_oos_and_forecast():
    rng = np.random.default_rng(42)
    idx = pd.date_range(datetime(2026, 10, 1, tzinfo=timezone.utc), periods=120, freq="1h", tz=timezone.utc)
    close = 380.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.006, size=120)))
    df = pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": rng.lognormal(12.0, 0.4, size=120),
        },
        index=idx,
    )
    df.index.name = "timestamp_utc"
    df = compute_technical_indicators(df)

    asset = HKEX_ASSETS[0]
    posts, articles, _ = fetch_hybrid_social_and_news(asset, df, lookback_days=10)
    posts, articles = enrich_posts_and_news(posts, articles)
    aligned = align_sentiment_to_bars(df, posts, articles)

    wf = run_walk_forward_prediction(aligned)
    assert wf.metrics.n_oos_samples >= 40
    assert 0.0 <= wf.metrics.directional_accuracy_pct <= 100.0
    assert wf.metrics.mape_pct > 0.0
    assert wf.ci_low < wf.predicted_next_price < wf.ci_high
    assert len(wf.feature_weights) >= 5
