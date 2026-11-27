"""Leakage-free UTC alignment and alpha feature construction."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from hs_sentiment.models import NewsArticle, SocialPost

MODEL_FEATURE_COLUMNS: List[str] = [
    "log_ret_1",
    "log_ret_3",
    "log_ret_6",
    "realized_vol_14",
    "rsi_14",
    "macd_hist_pct",
    "bb_pct_b",
    "atr_pct",
    "volume_zscore",
    "obv_momentum",
    "close_location_value",
    "social_sent_ew",
    "social_sent_ema",
    "social_sentiment_mom",
    "social_dispersion",
    "mention_zscore",
    "news_sent_ew",
    "crowd_news_divergence",
    "source_consensus",
    "dist_to_s1_pct",
    "dist_to_r1_pct",
]


def align_sentiment_to_bars(
    price_df: pd.DataFrame,
    posts: List[SocialPost],
    articles: List[NewsArticle],
) -> pd.DataFrame:
    df = price_df.copy()
    bar_sec = np.array([ts.timestamp() for ts in df.index], dtype=float)
    n_bars = len(df)

    weighted_sum = np.zeros(n_bars, dtype=float)
    weight_total = np.zeros(n_bars, dtype=float)
    raw_lists: List[List[float]] = [[] for _ in range(n_bars)]
    source_sent_lists: List[Dict[str, List[float]]] = [{} for _ in range(n_bars)]
    post_counts = np.zeros(n_bars, dtype=float)

    for p in posts:
        ts_p = pd.Timestamp(p.published_at_utc)
        pub_sec = (ts_p.tz_convert("UTC") if ts_p.tzinfo else ts_p.tz_localize("UTC")).timestamp()
        idx = int(np.searchsorted(bar_sec, pub_sec, side="left"))
        if idx >= n_bars:
            if pub_sec - bar_sec[-1] <= 2 * 3600.0:
                idx = n_bars - 1
            else:
                continue
        sent = float(p.sentiment_raw or 0.0)
        w = float((p.engagement_weight or 1.0) * (p.credibility_weight or 1.0))
        weighted_sum[idx] += sent * w
        weight_total[idx] += w
        raw_lists[idx].append(sent)
        source_sent_lists[idx].setdefault(p.source, []).append(sent)
        post_counts[idx] += 1.0

    social_sent_bar = np.zeros(n_bars, dtype=float)
    social_disp = np.zeros(n_bars, dtype=float)
    source_consensus = np.ones(n_bars, dtype=float)

    for i in range(n_bars):
        if weight_total[i] > 0:
            social_sent_bar[i] = weighted_sum[i] / weight_total[i]
        if len(raw_lists[i]) >= 2:
            social_disp[i] = float(np.std(raw_lists[i]))
        if len(source_sent_lists[i]) >= 2:
            src_means = [float(np.mean(v)) for v in source_sent_lists[i].values()]
            source_consensus[i] = float(max(0.0, 1.0 - np.std(src_means)))

    news_sum = np.zeros(n_bars, dtype=float)
    news_cnt = np.zeros(n_bars, dtype=float)
    for a in articles:
        ts_a = pd.Timestamp(a.published_at_utc)
        pub_sec = (ts_a.tz_convert("UTC") if ts_a.tzinfo else ts_a.tz_localize("UTC")).timestamp()
        idx = int(np.searchsorted(bar_sec, pub_sec, side="left"))
        if idx >= n_bars:
            if pub_sec - bar_sec[-1] <= 24 * 3600.0:
                idx = n_bars - 1
            else:
                continue
        news_sum[idx] += float(a.sentiment_raw or 0.0)
        news_cnt[idx] += 1.0

    news_bar = np.where(news_cnt > 0, news_sum / np.maximum(news_cnt, 1.0), np.nan)

    df["post_count"] = post_counts
    df["social_sent_ew"] = pd.Series(social_sent_bar, index=df.index)
    df["social_sent_ema"] = df["social_sent_ew"].ewm(span=6, adjust=False).mean()
    df["social_sentiment_mom"] = df["social_sent_ema"] - df["social_sent_ema"].shift(3).fillna(0.0)
    df["social_dispersion"] = pd.Series(social_disp, index=df.index)
    df["source_consensus"] = pd.Series(source_consensus, index=df.index)

    m_mean = df["post_count"].rolling(24, min_periods=4).mean()
    m_std = df["post_count"].rolling(24, min_periods=4).std().replace(0.0, np.nan)
    df["mention_zscore"] = ((df["post_count"] - m_mean) / m_std).fillna(0.0).clip(-4.0, 5.0)

    news_series = pd.Series(news_bar, index=df.index).ffill().fillna(0.0)
    df["news_sent_ew"] = news_series.ewm(span=12, adjust=False).mean()
    df["crowd_news_divergence"] = df["social_sent_ema"] - df["news_sent_ew"]

    roll_low = df["low"].rolling(48, min_periods=5).min()
    roll_high = df["high"].rolling(48, min_periods=5).max()
    df["dist_to_s1_pct"] = ((df["close"] - roll_low) / df["close"] * 100.0).fillna(1.0)
    df["dist_to_r1_pct"] = ((roll_high - df["close"]) / df["close"] * 100.0).fillna(1.0)

    return df
