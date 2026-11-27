"""High-resolution matplotlib/seaborn visual analytics charts for HKEX and KRX."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hs_sentiment.models import AssetPredictionReport

plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10,
    }
)

_DIR_COLORS = {
    "BULLISH": "#22c55e",
    "BEARISH": "#ef4444",
    "NEUTRAL": "#94a3b8",
}


def generate_all_charts(
    reports: List[AssetPredictionReport],
    oos_traces: Dict[str, pd.DataFrame],
    feature_importances: Dict[str, float],
    charts_dir: Path,
) -> Dict[str, Path]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    return {
        "leaderboard": _plot_exchange_leaderboard(reports, charts_dir / "exchange_leaderboard.png"),
        "divergence": _plot_sentiment_news_divergence(reports, charts_dir / "sentiment_news_divergence.png"),
        "oos_validation": _plot_oos_validation(reports, oos_traces, feature_importances, charts_dir / "oos_backtest_validation.png"),
        "levels_forecast": _plot_sr_and_n1_forecasts(reports, charts_dir / "support_resistance_n1.png"),
    }


def _plot_exchange_leaderboard(reports: List[AssetPredictionReport], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=160)
    for ax, exch in zip(axes, ["HKEX", "KRX"]):
        sub = sorted(
            [r for r in reports if r.exchange == exch],
            key=lambda x: (x.social_mentions_10d, x.composite_sentiment),
            reverse=False,
        )
        labels = [f"{r.ticker}\n({r.asset_name[:14]})" for r in sub]
        mentions = [r.social_mentions_10d for r in sub]
        colors = [_DIR_COLORS[r.direction] for r in sub]

        bars = ax.barh(labels, mentions, color=colors, edgecolor="#0f172a", height=0.62, alpha=0.92)
        ax.set_title(f"{exch} — Ranked by 10d Social Mentions & Sentiment", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Social Mentions (10d UTC Window)")
        ax.grid(axis="x", linestyle="--")
        max_m = max(mentions) if mentions else 10
        ax.set_xlim(0, max_m * 1.98)

        for bar, r in zip(bars, sub):
            sign = "+" if r.predicted_return_pct >= 0 else ""
            annot = f" Sent: {r.composite_sentiment:+.2f} | {r.direction} ({r.position}) | n+1: {sign}{r.predicted_return_pct:.2f}%"
            ax.text(
                bar.get_width() + max_m * 0.02,
                bar.get_y() + bar.get_height() / 2,
                annot,
                va="center",
                ha="left",
                fontsize=8.3,
                color="#f1f5f9",
            )

    fig.suptitle("Exchange Social Mention Velocity, Sentiment Direction & n+1 Forecast", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _plot_sentiment_news_divergence(reports: List[AssetPredictionReport], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 6.5), dpi=160)
    ax.axhline(0, color="#64748b", linestyle="--", linewidth=1)
    ax.axvline(0, color="#64748b", linestyle="--", linewidth=1)

    for idx_r, r in enumerate(sorted(reports, key=lambda x: x.news_sentiment)):
        color = _DIR_COLORS[r.direction]
        marker = "o" if r.exchange == "HKEX" else "^"
        size = max(120, min(900, r.social_mentions_10d * 4.2))
        ax.scatter(
            r.social_sentiment,
            r.news_sentiment,
            s=size,
            c=color,
            marker=marker,
            alpha=0.82,
            edgecolors="#f8fafc",
            linewidth=1.2,
        )
        dx = 12 if idx_r % 2 == 0 else -12
        ha = "left" if idx_r % 2 == 0 else "right"
        dy = 7 if idx_r % 3 != 0 else -11
        ax.annotate(
            f"{r.ticker} ({r.position})",
            (r.social_sentiment, r.news_sentiment),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.5,
            color="#e2e8f0",
        )

    max_abs_x = max([abs(r.social_sentiment) for r in reports] + [0.25]) * 1.45
    max_abs_y = max([abs(r.news_sentiment) for r in reports] + [0.55]) * 1.25
    xlim = min(1.05, max(0.35, max_abs_x))
    ylim = min(1.05, max(0.65, max_abs_y))
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.text(xlim * 0.42, ylim * 0.88, "Consensus Bullish", color="#4ade80", fontsize=9, fontweight="bold")
    ax.text(-xlim * 0.94, ylim * 0.88, "Institutional Bull / Retail Fear", color="#38bdf8", fontsize=9, fontweight="bold")
    ax.text(xlim * 0.30, -ylim * 0.92, "Retail Euphoria / News Caution", color="#fbbf24", fontsize=9, fontweight="bold")
    ax.text(-xlim * 0.94, -ylim * 0.92, "Consensus Bearish", color="#f87171", fontsize=9, fontweight="bold")

    ax.set_title("Recency-Weighted Social Sentiment vs. Exa News Sentiment (Bubble = 10d Mentions)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Engagement & Recency-Weighted Social Sentiment [-1, +1]")
    ax.set_ylabel("Exa / Financial News Sentiment [-1, +1]")
    ax.grid(True, linestyle=":")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _plot_oos_validation(
    reports: List[AssetPredictionReport],
    oos_traces: Dict[str, pd.DataFrame],
    feature_importances: Dict[str, float],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)

    hk_top = max([r for r in reports if r.exchange == "HKEX"], key=lambda x: x.social_mentions_10d)
    kr_top = max([r for r in reports if r.exchange == "KRX"], key=lambda x: x.social_mentions_10d)

    for ax, rep in zip([axes[0, 0], axes[0, 1]], [hk_top, kr_top]):
        trace = oos_traces[rep.ticker]
        ax.plot(trace.index, trace["actual_next_close"], label="Actual Price (n+1)", color="#38bdf8", linewidth=1.8)
        ax.plot(trace.index, trace["pred_next_close"], label="Predicted Price (n+1)", color="#f59e0b", linestyle="--", linewidth=1.6)
        ax.set_title(
            f"{rep.ticker} ({rep.asset_name}) OOS Walk-Forward\nDir Acc: {rep.oos_metrics.directional_accuracy_pct:.1f}% | MAPE: {rep.oos_metrics.mape_pct:.2f}% | Skill vs RW: {rep.oos_metrics.rmse_skill_vs_rw:+.3f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_ylabel(f"Price ({rep.currency})")
        ax.legend(loc="best", fontsize=8.5)
        ax.grid(True, linestyle=":")
        ax.tick_params(axis="x", rotation=25)

    ax_eq = axes[1, 0]
    aligned_strats = [tr["strat_ret"].reset_index(drop=True) for tr in oos_traces.values()]
    aligned_bhs = [tr["bh_ret"].reset_index(drop=True) for tr in oos_traces.values()]
    min_len = min(len(s) for s in aligned_strats)
    port_strat = np.mean([s.iloc[-min_len:].to_numpy() for s in aligned_strats], axis=0)
    port_bh = np.mean([b.iloc[-min_len:].to_numpy() for b in aligned_bhs], axis=0)
    eq_strat = np.exp(np.cumsum(port_strat))
    eq_bh = np.exp(np.cumsum(port_bh))
    ax_eq.plot(eq_strat, label="Sentiment+Tech Walk-Forward Portfolio (Net 10bps)", color="#22c55e", linewidth=2.0)
    ax_eq.plot(eq_bh, label="Equal-Weight Buy & Hold Benchmark", color="#94a3b8", linestyle="--", linewidth=1.6)
    ax_eq.set_title("10-Asset Out-of-Sample Walk-Forward Equity Curve", fontsize=11, fontweight="bold")
    ax_eq.set_xlabel("Out-of-Sample Bar Step")
    ax_eq.set_ylabel("Cumulative Growth (1.0 = Start)")
    ax_eq.legend(loc="best", fontsize=8.5)
    ax_eq.grid(True, linestyle=":")

    ax_fi = axes[1, 1]
    top_feats = sorted(feature_importances.items(), key=lambda kv: kv[1], reverse=True)[:10][::-1]
    names = [k for k, _ in top_feats]
    vals = [v * 100.0 for _, v in top_feats]
    bar_colors = ["#f59e0b" if any(s in n for s in ("sent", "news", "mention", "crowd", "source")) else "#38bdf8" for n in names]
    ax_fi.barh(names, vals, color=bar_colors, height=0.65)
    ax_fi.set_title("Top Predictive Feature Contributions (Orange = Sentiment/Alt-Data)", fontsize=11, fontweight="bold")
    ax_fi.set_xlabel("Relative Standardized Weight (%)")
    ax_fi.grid(axis="x", linestyle=":")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _plot_sr_and_n1_forecasts(reports: List[AssetPredictionReport], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=160)
    for ax, exch in zip(axes, ["HKEX", "KRX"]):
        sub = sorted([r for r in reports if r.exchange == exch], key=lambda x: x.predicted_return_pct)
        y_pos = np.arange(len(sub))
        s1_pct = [(r.levels.support_1 / r.current_price - 1) * 100 for r in sub]
        r1_pct = [(r.levels.resistance_1 / r.current_price - 1) * 100 for r in sub]
        pred_pct = [r.predicted_return_pct for r in sub]
        ci_lo_pct = [(r.prediction_ci_low / r.current_price - 1) * 100 for r in sub]
        ci_hi_pct = [(r.prediction_ci_high / r.current_price - 1) * 100 for r in sub]

        for i, r in enumerate(sub):
            ax.plot([s1_pct[i], r1_pct[i]], [i, i], color="#475569", linewidth=4, alpha=0.6, zorder=1)
            ax.scatter([s1_pct[i]], [i], color="#22d3ee", marker="|", s=180, linewidth=2.5, label="Support S1" if i == 0 else "")
            ax.scatter([r1_pct[i]], [i], color="#f472b6", marker="|", s=180, linewidth=2.5, label="Resistance R1" if i == 0 else "")
            ax.plot([ci_lo_pct[i], ci_hi_pct[i]], [i, i], color="#f59e0b", linewidth=2, alpha=0.85, zorder=2)
            ax.scatter([pred_pct[i]], [i], color=_DIR_COLORS[r.direction], s=95, edgecolors="#ffffff", zorder=3, label="n+1 Forecast" if i == 0 else "")

        ax.axvline(0, color="#e2e8f0", linestyle=":", linewidth=1.2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r.ticker} ({r.current_price:.2f})" for r in sub])
        ax.set_xlabel("% Distance from Current Spot Price (0% = Current)")
        ax.set_title(f"{exch} — Support S1 / Resistance R1 & n+1 Forecast + 80% CI", fontsize=11.5, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", linestyle=":")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
