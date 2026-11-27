"""Unit tests guaranteeing strict UTC causality and zero future leakage in alignment."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from hs_sentiment.features.feature_engineering import align_sentiment_to_bars
from hs_sentiment.features.sentiment_nlp import enrich_posts_and_news
from hs_sentiment.ingestion.market_data import compute_technical_indicators
from hs_sentiment.models import NewsArticle, SocialPost


def _make_sample_prices(n_bars: int = 30) -> pd.DataFrame:
    start = datetime(2026, 11, 10, 1, 0, tzinfo=timezone.utc)
    idx = pd.date_range(start=start, periods=n_bars, freq="1h", tz=timezone.utc)
    close = np.linspace(100.0, 110.0, n_bars)
    df = pd.DataFrame(
        {
            "open": close - 0.3,
            "high": close + 0.6,
            "low": close - 0.6,
            "close": close,
            "volume": np.full(n_bars, 10000.0),
        },
        index=idx,
    )
    df.index.name = "timestamp_utc"
    return compute_technical_indicators(df)


def test_no_future_post_leakage():
    price_df = _make_sample_prices(30)
    bar_10 = price_df.index[10].to_pydatetime()

    # Post arrives 5 minutes AFTER bar 10 -> MUST NOT appear in bar 10, MUST appear in bar 11
    future_post = SocialPost(
        post_id="p_future",
        ticker="0700.HK",
        exchange="HKEX",
        source="lihkg",
        actor_id="test",
        published_at_utc=bar_10 + timedelta(minutes=5),
        text="Tencent breakout surge upgrade 🚀",
        likes=50,
    )
    # Post arrives 5 minutes BEFORE bar 10 -> MUST appear in bar 10
    past_post = SocialPost(
        post_id="p_past",
        ticker="0700.HK",
        exchange="HKEX",
        source="aastocks",
        actor_id="test",
        published_at_utc=bar_10 - timedelta(minutes=5),
        text="Tencent selloff plunge bearish",
        likes=50,
    )
    articles = [
        NewsArticle(
            article_id="n1",
            ticker="0700.HK",
            exchange="HKEX",
            published_at_utc=bar_10 + timedelta(minutes=10),
            title="Tencent earnings beat",
            text="Strong upgrade",
            url="https://example.com/1",
        )
    ]

    posts, articles = enrich_posts_and_news([future_post, past_post], articles)
    aligned = align_sentiment_to_bars(price_df, posts, articles)

    # At bar 10, only past_post (bearish) is visible; future_post (bullish) & news are NOT yet visible
    assert aligned["post_count"].iloc[10] == 1.0
    assert aligned["social_sent_ew"].iloc[10] < 0.0
    assert aligned["news_sent_ew"].iloc[10] == 0.0

    # At bar 11, future_post (bullish) and news article become visible
    assert aligned["post_count"].iloc[11] == 1.0
    assert aligned["social_sent_ew"].iloc[11] > 0.0
    assert aligned["news_sent_ew"].iloc[11] > 0.0
