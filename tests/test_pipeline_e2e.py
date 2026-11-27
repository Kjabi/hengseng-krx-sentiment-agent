"""End-to-end smoke test running the pipeline on 1 HKEX + 1 KRX asset into a temp directory."""

from pathlib import Path

from hs_sentiment.config import HKEX_ASSETS, KRX_ASSETS
from hs_sentiment.pipeline import run_pipeline


def test_pipeline_e2e_subset(tmp_path: Path):
    subset = [HKEX_ASSETS[0], KRX_ASSETS[0]]
    reports, outputs = run_pipeline(
        mode="hybrid",
        lookback_days=10,
        price_period="30d",
        interval="1h",
        output_dir=tmp_path,
        assets=subset,
    )
    assert len(reports) == 2
    assert {r.exchange for r in reports} == {"HKEX", "KRX"}
    for r in reports:
        assert r.social_mentions_10d > 0
        assert len(r.source_breakdown) >= 2
        assert r.levels.support_1 < r.current_price < r.levels.resistance_1
        assert r.oos_metrics.n_oos_samples > 10

    assert outputs["html"].exists() and outputs["html"].stat().st_size > 10_000
    assert outputs["json"].exists()
    assert outputs["csv"].exists()
    assert outputs["chart_leaderboard"].exists()
    assert outputs["chart_oos_validation"].exists()
