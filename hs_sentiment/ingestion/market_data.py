"""Market data ingestion (yfinance OHLCV), UTC alignment, and technical indicators."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from hs_sentiment.config import AssetSpec

logger = logging.getLogger(__name__)


def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    out = df[required].copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize(timezone.utc)
    else:
        out.index = out.index.tz_convert(timezone.utc)
    out.index.name = "timestamp_utc"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.dropna(subset=["open", "high", "low", "close"])
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    return out


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)

    out["log_ret_1"] = np.log(close / close.shift(1))
    out["log_ret_3"] = np.log(close / close.shift(3))
    out["log_ret_6"] = np.log(close / close.shift(6))
    out["realized_vol_14"] = out["log_ret_1"].rolling(14, min_periods=5).std()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=5, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=5, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    out["macd_hist_pct"] = ((macd_line - signal_line) / close.replace(0.0, np.nan)).fillna(0.0)

    sma_20 = close.rolling(20, min_periods=5).mean()
    std_20 = close.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    upper_bb = sma_20 + 2.0 * std_20
    lower_bb = sma_20 - 2.0 * std_20
    out["bb_pct_b"] = ((close - lower_bb) / (upper_bb - lower_bb)).fillna(0.5).clip(-0.5, 1.5)

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["atr_pct"] = (tr.rolling(14, min_periods=5).mean() / close.replace(0.0, np.nan)).fillna(0.01)

    vol_mean = volume.rolling(20, min_periods=5).mean()
    vol_std = volume.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    out["volume_zscore"] = ((volume - vol_mean) / vol_std).fillna(0.0).clip(-5.0, 5.0)

    obv_dir = np.sign(close.diff()).fillna(0.0)
    obv = (obv_dir * volume).cumsum()
    obv_ema = obv.ewm(span=10, adjust=False).mean()
    out["obv_momentum"] = ((obv - obv_ema) / (volume.rolling(20, min_periods=5).sum() + 1e-6)).fillna(0.0).clip(-2.0, 2.0)

    bar_range = (high - low).replace(0.0, np.nan)
    out["close_location_value"] = (((close - low) - (high - close)) / bar_range).fillna(0.0)

    out["target_next_log_ret"] = np.log(close.shift(-1) / close)
    out["target_next_close"] = close.shift(-1)
    return out


def fetch_ohlcv_bars(
    asset: AssetSpec,
    period: str = "60d",
    interval: str = "1h",
    synthetic_fallback: bool = True,
    seed: Optional[int] = None,
) -> tuple[pd.DataFrame, str]:
    try:
        ticker_obj = yf.Ticker(asset.ticker)
        raw = ticker_obj.history(period=period, interval=interval, auto_adjust=True)
        if raw is not None and len(raw) >= 30:
            df = _normalize_ohlcv_columns(raw)
            df = compute_technical_indicators(df)
            logger.info("Fetched %d live %s bars for %s", len(df), interval, asset.ticker)
            return df, "live_yfinance"
        logger.warning("yfinance returned insufficient rows (%s) for %s", 0 if raw is None else len(raw), asset.ticker)
    except Exception as exc:
        logger.warning("yfinance fetch failed for %s: %s", asset.ticker, exc)

    if not synthetic_fallback:
        raise RuntimeError(f"Failed to fetch live OHLCV data for {asset.ticker}")

    rng = np.random.default_rng(seed if seed is not None else abs(hash(asset.ticker)) % (2**32))
    n_bars = 240
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    idx = pd.date_range(end=end_dt, periods=n_bars, freq="1h", tz=timezone.utc)
    base_price = 380.0 if asset.currency == "HKD" else 68000.0
    rets = rng.normal(loc=0.0002, scale=0.008, size=n_bars)
    closes = base_price * np.exp(np.cumsum(rets))
    opens = np.roll(closes, 1)
    opens[0] = base_price
    spread = np.abs(rng.normal(0.004, 0.002, size=n_bars)) * closes
    highs = np.maximum(opens, closes) + spread
    lows = np.minimum(opens, closes) - spread
    volumes = rng.lognormal(mean=14.0, sigma=0.5, size=n_bars)

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=idx,
    )
    df.index.name = "timestamp_utc"
    df = compute_technical_indicators(df)
    return df, "synthetic_ohlcv_fallback"
