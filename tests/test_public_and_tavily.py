"""Tests for Tavily integration and free/no-key public internet feeds."""

from hs_sentiment.config import HKEX_ASSETS, KRX_ASSETS
from hs_sentiment.ingestion.public_feeds import fetch_aastocks_public_news, fetch_google_news_rss
from hs_sentiment.ingestion.tavily_news import TavilyNewsIngestor


def test_tavily_parses_mock_response(monkeypatch):
    class _MockResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [
                    {
                        "title": "Tencent Q3 beat",
                        "url": "https://example.com/tencent",
                        "content": "Strong gaming growth and margin expansion",
                        "published_date": "2026-11-25T08:00:00Z",
                    }
                ]
            }

    monkeypatch.setattr("requests.post", lambda *args, **kwargs: _MockResp())
    ingestor = TavilyNewsIngestor(api_key="tvly-test")
    articles = ingestor.fetch_asset_news(HKEX_ASSETS[0], lookback_days=10)
    assert len(articles) == 1
    assert articles[0].source == "tavily"
    assert articles[0].published_at_utc.year == 2026


def test_live_public_feeds_fetch_articles():
    hk_news = fetch_google_news_rss(HKEX_ASSETS[0], lookback_days=30, limit=5)
    kr_news = fetch_google_news_rss(KRX_ASSETS[0], lookback_days=30, limit=5)
    aa_news = fetch_aastocks_public_news(HKEX_ASSETS[0], limit=5)
    assert len(hk_news) >= 1
    assert len(kr_news) >= 1
    assert len(aa_news) >= 1
