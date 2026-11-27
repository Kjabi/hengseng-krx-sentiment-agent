"""Tests for multi-method support and resistance level extraction."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from hs_sentiment.features.support_resistance import compute_support_resistance


def test_support_resistance_strict_ordering():
    rng = np.random.default_rng(7)
    idx = pd.date_range(datetime(2026, 11, 1, tzinfo=timezone.utc), periods=100, freq="1h", tz=timezone.utc)
    close = 400.0 + np.cumsum(rng.normal(0.0, 2.0, size=100))
    df = pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + rng.uniform(1.0, 4.0, size=100),
            "low": close - rng.uniform(1.0, 4.0, size=100),
            "close": close,
            "volume": rng.uniform(1e5, 5e5, size=100),
        },
        index=idx,
    )
    levels = compute_support_resistance(df)
    spot = float(df["close"].iloc[-1])
    assert levels.support_2 < levels.support_1 < spot < levels.resistance_1 < levels.resistance_2
    assert levels.distance_to_s1_pct > 0
    assert levels.distance_to_r1_pct > 0
    assert levels.vwap > 0
