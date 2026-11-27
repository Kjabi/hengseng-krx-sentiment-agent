"""Tavily Search API news ingestion (optional complement to Exa.com)."""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timezone
from typing import List, Optional

import requests
from dateutil import parser as dt_parser

from hs_sentiment.config import AssetSpec
from hs_sentiment.models import NewsArticle

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def _parse_utc(raw_date: Optional[str]) -> datetime:
    if not raw_date:
        return datetime.now(timezone.utc)
    try:
        dt = dt_parser.parse(raw_date)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


class TavilyNewsIngestor:
    """Ingests recent financial news via Tavily POST https://api.tavily.com/search."""

    def __init__(self, api_key: Optional[str] = None, timeout: int = 20):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        if not self.api_key:
            raise ValueError("TAVILY_API_KEY is required for Tavily news ingestion.")
        self.timeout = timeout

    def fetch_asset_news(
        self, asset: AssetSpec, lookback_days: int = 10, max_results: int = 10
    ) -> List[NewsArticle]:
        exchange_label = "Hong Kong HKEX" if asset.exchange == "HKEX" else "Korea KRX KOSPI"
        query = f"{asset.name} {asset.ticker} stock news earnings sentiment {exchange_label}"
        resp = requests.post(
            TAVILY_SEARCH_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            json={
                "query": query,
                "topic": "news",
                "days": lookback_days,
                "max_results": max_results,
                "include_raw_content": False,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()

        articles: List[NewsArticle] = []
        for item in payload.get("results", []):
            title = item.get("title") or f"{asset.name} News"
            url = item.get("url") or ""
            content = item.get("content") or title
            pub_dt = _parse_utc(item.get("published_date"))
            aid = hashlib.sha1(f"tavily:{asset.ticker}:{url}:{title}".encode("utf-8")).hexdigest()[:12]
            articles.append(
                NewsArticle(
                    article_id=f"tavily_{asset.ticker}_{aid}",
                    ticker=asset.ticker,
                    exchange=asset.exchange,  # type: ignore[arg-type]
                    source="tavily",
                    published_at_utc=pub_dt,
                    title=title,
                    text=content,
                    highlights=[content[:280]],
                    url=url,
                )
            )
        logger.info("Tavily returned %d articles for %s", len(articles), asset.ticker)
        return articles
