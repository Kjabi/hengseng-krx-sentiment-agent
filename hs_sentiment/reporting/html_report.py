"""Self-contained HTML visual report and JSON/CSV export generator."""

from __future__ import annotations

import base64
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from jinja2 import Template

from hs_sentiment.config import APIFY_ACTORS
from hs_sentiment.models import AssetPredictionReport

_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HengSeng (HKEX) &amp; KRX Sentiment Price Prediction Report</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #111827;
      --card-border: #1f2937;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --bull: #22c55e;
      --bear: #ef4444;
      --neut: #94a3b8;
      --accent: #38bdf8;
      --gold: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 28px;
      background: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }
    .container { max-width: 1440px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      border-bottom: 1px solid var(--card-border); padding-bottom: 18px; margin-bottom: 24px;
    }
    h1 { margin: 0; font-size: 1.75rem; color: #ffffff; }
    .subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 6px; }
    .pill {
      display: inline-block; padding: 4px 10px; border-radius: 999px;
      font-size: 0.78rem; font-weight: 600; background: #1e293b; color: var(--accent);
      border: 1px solid #334155;
    }
    .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px; margin-bottom: 26px;
    }
    .kpi-card {
      background: var(--card); border: 1px solid var(--card-border);
      border-radius: 10px; padding: 16px;
    }
    .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-val { font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: #ffffff; }
    .section-title {
      font-size: 1.2rem; font-weight: 700; margin: 28px 0 12px;
      display: flex; align-items: center; gap: 10px;
    }
    .table-wrap {
      overflow-x: auto; background: var(--card);
      border: 1px solid var(--card-border); border-radius: 10px; margin-bottom: 24px;
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    th, td { padding: 11px 12px; text-align: left; border-bottom: 1px solid #1f2937; white-space: nowrap; }
    th { background: #0f172a; color: #cbd5e1; font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }
    tr:hover { background: rgba(56, 189, 248, 0.05); }
    .badge {
      padding: 3px 8px; border-radius: 6px; font-weight: 700; font-size: 0.75rem; display: inline-block;
    }
    .BULLISH, .LONG { background: rgba(34, 197, 94, 0.16); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.35); }
    .BEARISH, .SHORT { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .NEUTRAL, .FLAT { background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.35); }
    .charts-grid { display: grid; grid-template-columns: 1fr; gap: 22px; margin-top: 16px; }
    .chart-card {
      background: var(--card); border: 1px solid var(--card-border);
      border-radius: 10px; padding: 16px;
    }
    .chart-card img { width: 100%; height: auto; border-radius: 6px; display: block; }
    .meta-box {
      background: var(--card); border: 1px solid var(--card-border);
      border-radius: 10px; padding: 18px; margin-top: 24px; font-size: 0.86rem; color: var(--muted);
    }
    code { background: #1e293b; padding: 2px 6px; border-radius: 4px; color: #e2e8f0; }
  </style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>HengSeng (HKEX) &amp; KRX Multi-Source Sentiment Price Prediction Report</h1>
      <div class="subtitle">
        Generated UTC: {{ generated_utc }} &nbsp;|&nbsp; Lookback: 10d Social &amp; News + Walk-Forward OOS Validation &nbsp;|&nbsp; Provenance: <code>{{ provenance }}</code>
      </div>
    </div>
    <span class="pill">n+1 Price Prediction Agent</span>
  </header>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Tracked Universe</div>
      <div class="kpi-val">{{ reports|length }} Tickers (2 Exchanges)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Total 10d Social Mentions</div>
      <div class="kpi-val">{{ total_social_mentions }}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Avg OOS Directional Accuracy</div>
      <div class="kpi-val">{{ "%.2f"|format(avg_dir_acc) }}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Avg OOS Strategy Sharpe</div>
      <div class="kpi-val">{{ "%.2f"|format(avg_sharpe) }}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Mean MAPE (n+1)</div>
      <div class="kpi-val">{{ "%.3f"|format(avg_mape) }}%</div>
    </div>
  </div>

  {% for exch, rows in grouped.items() %}
  <div class="section-title">
    <span>{{ exch }} Leaderboard — Sorted by Social Mentions &amp; Composite Sentiment</span>
    <span class="pill">{{ "LIHKG + AAStocks + Telegram + Exa" if exch == "HKEX" else "Naver 종목토론실 + Daum + Telegram + Exa" }}</span>
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Rank</th>
          <th>Ticker</th>
          <th>Asset Name</th>
          <th>Spot Price</th>
          <th>Pred n+1 Price (80% CI)</th>
          <th>Pred Δ%</th>
          <th>10d Social Mentions (Sources)</th>
          <th>Exa News</th>
          <th>Composite Sent</th>
          <th>Crowd-News Div</th>
          <th>Direction</th>
          <th>Position (Size)</th>
          <th>Support S1 / S2</th>
          <th>Resistance R1 / R2</th>
          <th>RSI / VWAP</th>
          <th>OOS Dir Acc / MAPE / Sharpe</th>
        </tr>
      </thead>
      <tbody>
        {% for r in rows %}
        <tr>
          <td><strong>#{{ loop.index }}</strong></td>
          <td><strong>{{ r.ticker }}</strong></td>
          <td>{{ r.asset_name }}</td>
          <td>{{ "%.2f"|format(r.current_price) }} {{ r.currency }}</td>
          <td>
            <strong>{{ "%.2f"|format(r.predicted_next_price) }}</strong>
            <br><span style="color:var(--muted);font-size:0.75rem;">[{{ "%.2f"|format(r.prediction_ci_low) }} – {{ "%.2f"|format(r.prediction_ci_high) }}]</span>
          </td>
          <td style="color: {{ '#4ade80' if r.predicted_return_pct >= 0 else '#f87171' }}; font-weight:700;">
            {{ "%+.2f"|format(r.predicted_return_pct) }}%
          </td>
          <td>
            <strong>{{ r.social_mentions_10d }}</strong> (z={{ "%+.2f"|format(r.mention_zscore) }})
            <br><span style="color:var(--muted);font-size:0.75rem;">
              {% for src, cnt in r.source_breakdown.items() %}{{ src }}:{{ cnt }}{% if not loop.last %}, {% endif %}{% endfor %}
            </span>
          </td>
          <td>{{ r.news_mentions_10d }} ({{ "%+.2f"|format(r.news_sentiment) }})</td>
          <td><strong>{{ "%+.3f"|format(r.composite_sentiment) }}</strong></td>
          <td>{{ "%+.3f"|format(r.crowd_news_divergence) }}</td>
          <td><span class="badge {{ r.direction }}">{{ r.direction }}</span></td>
          <td><span class="badge {{ r.position }}">{{ r.position }} {{ "%.1f"|format(r.position_size_pct) }}%</span></td>
          <td>{{ "%.2f"|format(r.levels.support_1) }} / {{ "%.2f"|format(r.levels.support_2) }}</td>
          <td>{{ "%.2f"|format(r.levels.resistance_1) }} / {{ "%.2f"|format(r.levels.resistance_2) }}</td>
          <td>{{ "%.1f"|format(r.rsi_14) }} / {{ "%.2f"|format(r.levels.vwap) }}</td>
          <td>{{ "%.1f"|format(r.oos_metrics.directional_accuracy_pct) }}% / {{ "%.2f"|format(r.oos_metrics.mape_pct) }}% / {{ "%+.2f"|format(r.oos_metrics.strategy_sharpe) }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
  {% endfor %}

  <div class="section-title">Visual Analytics &amp; Out-of-Sample Validation</div>
  <div class="charts-grid">
    {% for title, b64 in embedded_charts %}
    <div class="chart-card">
      <h3 style="margin-top:0;font-size:1rem;color:#e2e8f0;">{{ title }}</h3>
      <img src="data:image/png;base64,{{ b64 }}" alt="{{ title }}" />
    </div>
    {% endfor %}
  </div>

  <div class="meta-box">
    <strong>Reproducibility &amp; Apify Actor Registry:</strong><br/>
    HKEX Actors: <code>{{ actors['HKEX']['lihkg'] }}</code> (LIHKG), <code>{{ actors['HKEX']['aastocks'] }}</code> (AAStocks), <code>{{ actors['HKEX']['telegram'] }}</code> (Telegram), <code>{{ actors['HKEX']['cheerio_fallback'] }}</code> (Fallback)<br/>
    KRX Actors: <code>{{ actors['KRX']['naver_finance'] }}</code> (Naver 종목토론실), <code>{{ actors['KRX']['daum_finance'] }}</code> (Daum Finance), <code>{{ actors['KRX']['telegram'] }}</code> (Telegram), <code>{{ actors['KRX']['cheerio_fallback'] }}</code> (Fallback)<br/>
    News Sentiment: <code>Exa.com</code> (<code>exa-py</code> <code>search_and_contents</code>)
  </div>
</div>
</body>
</html>
"""
)


def _encode_png_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def write_reports(
    reports: List[AssetPredictionReport],
    chart_paths: Dict[str, Path],
    output_dir: Path,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    grouped: Dict[str, List[AssetPredictionReport]] = {}
    for exch in ("HKEX", "KRX"):
        grouped[exch] = sorted(
            [r for r in reports if r.exchange == exch],
            key=lambda r: (r.social_mentions_10d, r.composite_sentiment),
            reverse=True,
        )

    ordered_reports = grouped["HKEX"] + grouped["KRX"]

    json_path = output_dir / "report_summary.json"
    json_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in ordered_reports], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_path = output_dir / "predictions_ranked.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "exchange",
                "rank_in_exchange",
                "ticker",
                "asset_name",
                "currency",
                "current_price",
                "predicted_next_price",
                "predicted_return_pct",
                "ci_low",
                "ci_high",
                "social_mentions_10d",
                "news_mentions_10d",
                "composite_sentiment",
                "social_sentiment",
                "news_sentiment",
                "crowd_news_divergence",
                "direction",
                "position",
                "position_size_pct",
                "support_1",
                "support_2",
                "resistance_1",
                "resistance_2",
                "vwap",
                "rsi_14",
                "oos_samples",
                "oos_mae",
                "oos_rmse",
                "oos_mape_pct",
                "oos_dir_acc_pct",
                "oos_sharpe",
                "oos_rmse_skill_vs_rw",
            ]
        )
        for exch, rows in grouped.items():
            for idx, r in enumerate(rows, start=1):
                writer.writerow(
                    [
                        exch,
                        idx,
                        r.ticker,
                        r.asset_name,
                        r.currency,
                        r.current_price,
                        r.predicted_next_price,
                        r.predicted_return_pct,
                        r.prediction_ci_low,
                        r.prediction_ci_high,
                        r.social_mentions_10d,
                        r.news_mentions_10d,
                        r.composite_sentiment,
                        r.social_sentiment,
                        r.news_sentiment,
                        r.crowd_news_divergence,
                        r.direction,
                        r.position,
                        r.position_size_pct,
                        r.levels.support_1,
                        r.levels.support_2,
                        r.levels.resistance_1,
                        r.levels.resistance_2,
                        r.levels.vwap,
                        r.rsi_14,
                        r.oos_metrics.n_oos_samples,
                        r.oos_metrics.mae_price,
                        r.oos_metrics.rmse_price,
                        r.oos_metrics.mape_pct,
                        r.oos_metrics.directional_accuracy_pct,
                        r.oos_metrics.strategy_sharpe,
                        r.oos_metrics.rmse_skill_vs_rw,
                    ]
                )

    embedded_charts = [
        ("Exchange Leaderboard (Sorted by Social Mentions & Sentiment)", _encode_png_b64(chart_paths["leaderboard"])),
        ("Social Crowd vs. Exa News Divergence", _encode_png_b64(chart_paths["divergence"])),
        ("Out-of-Sample Walk-Forward Backtest & Feature Importance", _encode_png_b64(chart_paths["oos_validation"])),
        ("Support / Resistance Levels & n+1 Price Forecasts (80% CI)", _encode_png_b64(chart_paths["levels_forecast"])),
    ]

    provenances = sorted({r.data_provenance for r in ordered_reports})
    html_str = _HTML_TEMPLATE.render(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        provenance=", ".join(provenances),
        reports=ordered_reports,
        grouped=grouped,
        total_social_mentions=sum(r.social_mentions_10d for r in ordered_reports),
        avg_dir_acc=sum(r.oos_metrics.directional_accuracy_pct for r in ordered_reports) / max(1, len(ordered_reports)),
        avg_sharpe=sum(r.oos_metrics.strategy_sharpe for r in ordered_reports) / max(1, len(ordered_reports)),
        avg_mape=sum(r.oos_metrics.mape_pct for r in ordered_reports) / max(1, len(ordered_reports)),
        embedded_charts=embedded_charts,
        actors=APIFY_ACTORS,
    )
    html_path = output_dir / "sentiment_report.html"
    html_path.write_text(html_str, encoding="utf-8")
    return {"html": html_path, "json": json_path, "csv": csv_path}
