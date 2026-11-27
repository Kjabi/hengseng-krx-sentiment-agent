"""Pydantic data contracts for social posts, news articles, price bars, and predictions."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

Direction = Literal["BULLISH", "BEARISH", "NEUTRAL"]
PositionSide = Literal["LONG", "SHORT", "FLAT"]


class SocialPost(BaseModel):
    """Normalized social media post aligned to UTC."""

    post_id: str
    ticker: str
    exchange: Literal["HKEX", "KRX"]
    source: str
    actor_id: str
    published_at_utc: datetime
    text: str
    author: str = "anonymous"
    author_followers: int = Field(default=0, ge=0)
    likes: int = Field(default=0, ge=0)
    reposts: int = Field(default=0, ge=0)
    views: int = Field(default=0, ge=0)
    url: Optional[str] = None
    language_hint: str = "auto"

    sentiment_raw: Optional[float] = None
    engagement_weight: Optional[float] = None
    credibility_weight: Optional[float] = None


class NewsArticle(BaseModel):
    """Normalized financial news item from Exa.com aligned to UTC."""

    article_id: str
    ticker: str
    exchange: Literal["HKEX", "KRX"]
    source: str = "exa"
    published_at_utc: datetime
    title: str
    text: str
    highlights: List[str] = Field(default_factory=list)
    url: str
    author: Optional[str] = None
    sentiment_raw: Optional[float] = None


class SupportResistanceLevels(BaseModel):
    """Multi-method support and resistance price levels."""

    support_1: float
    support_2: float
    resistance_1: float
    resistance_2: float
    pivot_point: float
    vwap: float
    distance_to_s1_pct: float
    distance_to_r1_pct: float
    method_notes: str = "Swing Fractals + Classic Pivot + Volume-Weighted Cluster"


class ValidationMetrics(BaseModel):
    """Out-of-sample walk-forward validation metrics."""

    n_oos_samples: int
    mae_price: float
    rmse_price: float
    mape_pct: float
    rw_rmse_price: float
    rmse_skill_vs_rw: float
    directional_accuracy_pct: float
    strategy_sharpe: float
    strategy_total_return_pct: float
    buy_hold_return_pct: float
    max_drawdown_pct: float


class AssetPredictionReport(BaseModel):
    """Complete extracted snapshot, signals, S/R levels, and n+1 prediction per ticker."""

    ticker: str
    exchange: Literal["HKEX", "KRX"]
    asset_name: str
    sector: str
    currency: str
    as_of_utc: datetime
    current_price: float
    predicted_next_price: float
    predicted_return_pct: float
    prediction_ci_low: float
    prediction_ci_high: float

    social_mentions_10d: int
    news_mentions_10d: int
    source_breakdown: Dict[str, int]
    composite_sentiment: float
    social_sentiment: float
    news_sentiment: float
    crowd_news_divergence: float
    mention_zscore: float
    direction: Direction

    position: PositionSide
    position_size_pct: float
    conviction_score: float

    rsi_14: float
    macd_hist: float
    bb_pct_b: float
    atr_pct: float
    levels: SupportResistanceLevels

    oos_metrics: ValidationMetrics
    top_headlines: List[str] = Field(default_factory=list)
    data_provenance: str = "live_yfinance_plus_benchmark"
