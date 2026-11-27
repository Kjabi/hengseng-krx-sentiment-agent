"""Position sizing, directional consensus, and risk-adjusted conviction."""

from __future__ import annotations

from typing import Tuple

from hs_sentiment.models import Direction, PositionSide, SupportResistanceLevels


def determine_signal_and_position(
    predicted_return_pct: float,
    composite_sentiment: float,
    crowd_news_divergence: float,
    atr_pct: float,
    levels: SupportResistanceLevels,
    oos_directional_acc_pct: float,
) -> Tuple[Direction, PositionSide, float, float]:
    atr_pct_safe = max(atr_pct * 100.0, 0.25)
    ret_z = predicted_return_pct / atr_pct_safe

    blended_score = 0.60 * ret_z + 0.40 * composite_sentiment - 0.10 * max(0.0, abs(crowd_news_divergence) - 0.5) * (1 if crowd_news_divergence > 0 else -1)

    if blended_score >= 0.06 and predicted_return_pct >= 0.03:
        direction: Direction = "BULLISH"
    elif blended_score <= -0.06 and predicted_return_pct <= -0.03:
        direction = "BEARISH"
    else:
        direction = "NEUTRAL"

    if direction == "BULLISH" and levels.distance_to_r1_pct > 0.25:
        position: PositionSide = "LONG"
    elif direction == "BEARISH" and levels.distance_to_s1_pct > 0.25:
        direction = "BEARISH"
        position = "SHORT"
    else:
        position = "FLAT"

    oos_edge = max(0.0, (oos_directional_acc_pct - 48.0) / 20.0)
    raw_conv = min(1.0, 0.45 * abs(blended_score) + 0.35 * abs(composite_sentiment) + 0.20 * oos_edge)
    conviction = round(float(max(0.05, raw_conv)), 3)

    if position == "FLAT":
        size_pct = 0.0
    else:
        vol_scale = min(1.5, 1.0 / max(atr_pct_safe, 0.5))
        size_pct = round(float(min(25.0, max(2.5, conviction * 20.0 * vol_scale))), 2)

    return direction, position, conviction, size_pct
