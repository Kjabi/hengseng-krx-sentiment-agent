"""Multi-method support & resistance level detection (Swing Fractals + Pivots + VWAP)."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from hs_sentiment.models import SupportResistanceLevels


def _cluster_levels(levels: List[float], tolerance_pct: float = 0.008) -> List[float]:
    if not levels:
        return []
    sorted_lvls = sorted(levels)
    clusters: List[List[float]] = [[sorted_lvls[0]]]
    for lvl in sorted_lvls[1:]:
        if abs(lvl - clusters[-1][-1]) / max(clusters[-1][-1], 1e-8) <= tolerance_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])
    return [float(np.mean(c)) for c in clusters]


def compute_support_resistance(price_df: pd.DataFrame, lookback_bars: int = 120) -> SupportResistanceLevels:
    window = price_df.tail(lookback_bars).copy()
    if len(window) < 10:
        cur = float(price_df["close"].iloc[-1])
        return SupportResistanceLevels(
            support_1=round(cur * 0.98, 4),
            support_2=round(cur * 0.96, 4),
            resistance_1=round(cur * 1.02, 4),
            resistance_2=round(cur * 1.04, 4),
            pivot_point=round(cur, 4),
            vwap=round(cur, 4),
            distance_to_s1_pct=2.0,
            distance_to_r1_pct=2.0,
        )

    highs = window["high"].to_numpy(dtype=float)
    lows = window["low"].to_numpy(dtype=float)
    closes = window["close"].to_numpy(dtype=float)
    volumes = window["volume"].to_numpy(dtype=float)
    current_price = float(closes[-1])

    swing_highs: List[float] = []
    swing_lows: List[float] = []
    for i in range(2, len(window) - 2):
        if highs[i] >= max(highs[i - 2 : i + 3]):
            swing_highs.append(float(highs[i]))
        if lows[i] <= min(lows[i - 2 : i + 3]):
            swing_lows.append(float(lows[i]))

    session = window.tail(min(24, len(window)))
    sess_h = float(session["high"].max())
    sess_l = float(session["low"].min())
    sess_c = float(session["close"].iloc[-1])
    pivot = (sess_h + sess_l + sess_c) / 3.0
    piv_r1 = 2.0 * pivot - sess_l
    piv_s1 = 2.0 * pivot - sess_h
    piv_r2 = pivot + (sess_h - sess_l)
    piv_s2 = pivot - (sess_h - sess_l)

    typical = (highs + lows + closes) / 3.0
    vol_sum = float(np.sum(volumes))
    vwap = float(np.sum(typical * volumes) / vol_sum) if vol_sum > 0 else float(np.mean(typical))

    atr_approx = float(np.mean(highs[-14:] - lows[-14:]))
    min_gap = max(atr_approx * 0.25, current_price * 0.002)

    sup_candidates = _cluster_levels([x for x in (swing_lows + [piv_s1, piv_s2, vwap]) if x < current_price - min_gap])
    res_candidates = _cluster_levels([x for x in (swing_highs + [piv_r1, piv_r2, vwap]) if x > current_price + min_gap])

    sup_candidates = sorted(sup_candidates, reverse=True)
    res_candidates = sorted(res_candidates)

    s1 = sup_candidates[0] if len(sup_candidates) >= 1 else min(piv_s1, current_price - max(atr_approx, current_price * 0.015))
    s2 = sup_candidates[1] if len(sup_candidates) >= 2 else min(piv_s2, s1 - max(atr_approx, current_price * 0.015))
    r1 = res_candidates[0] if len(res_candidates) >= 1 else max(piv_r1, current_price + max(atr_approx, current_price * 0.015))
    r2 = res_candidates[1] if len(res_candidates) >= 2 else max(piv_r2, r1 + max(atr_approx, current_price * 0.015))

    if s2 >= s1:
        s2 = s1 * 0.98
    if r2 <= r1:
        r2 = r1 * 1.02

    dist_s1 = (current_price - s1) / current_price * 100.0
    dist_r1 = (r1 - current_price) / current_price * 100.0

    return SupportResistanceLevels(
        support_1=round(float(s1), 4),
        support_2=round(float(s2), 4),
        resistance_1=round(float(r1), 4),
        resistance_2=round(float(r2), 4),
        pivot_point=round(float(pivot), 4),
        vwap=round(float(vwap), 4),
        distance_to_s1_pct=round(float(dist_s1), 3),
        distance_to_r1_pct=round(float(dist_r1), 3),
    )
