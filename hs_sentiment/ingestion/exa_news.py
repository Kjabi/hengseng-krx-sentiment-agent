"""Exa.com neural news ingestion aligned to UTC."""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from dateutil import parser as dt_parser
from exa_py import Exa

from hs_sentiment.config import AssetSpec
from hs_sentiment.models import NewsArticle

logger = logging.getLogger(__name__)


def _parse_exa_date(raw_date: Optional[str]) -> datetime:
    if not raw_date:
        return datetime.now(timezone.utc)
    try:
        dt = dt_parser.parse(raw_date)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


class ExaNewsIngestor:
    """Ingests recent financial news & analyst commentary via Exa.com search_and_contents."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("EXA_API_KEY")
        if not self.api_key:
            raise ValueError("EXA_API_KEY is required for live Exa news ingestion.")
        self.client = Exa(api_key=self.api_key)

    def fetch_asset_news(
        self, asset: AssetSpec, lookback_days: int = 10, num_results: int = 15
    ) -> List[NewsArticle]:
        now_utc = datetime.now(timezone.utc)
        start_utc = now_utc - timedelta(days=lookback_days)
        exchange_label = "Hong Kong HKEX" if asset.exchange == "HKEX" else "Korea KRX KOSPI"
        query = f"{asset.name} {asset.ticker} {asset.keywords[1]} stock price earnings outlook {exchange_label}"

        logger.info("Querying Exa.com for %s (%s)", asset.ticker, query)
        response = self.client.search(
            query=query,
            type="auto",
            num_results=num_results,
            start_published_date=start_utc.strftime("%Y-%m-%d"),
            end_published_date=now_utc.strftime("%Y-%m-%d"),
            contents={"text": {"max_characters": 1500}, "highlights": True},
        )

        articles: List[NewsArticle] = []
        for res in getattr(response, "results", []):
            title = getattr(res, "title", None) or f"{asset.name} Market Update"
            url = getattr(res, "url", "") or ""
            text = getattr(res, "text", None) or ""
            highlights = list(getattr(res, "highlights", None) or [])
            pub_dt = _parse_exa_date(getattr(res, "published_date", None))
            aid = hashlib.sha1(f"{asset.ticker}:{url}:{title}".encode("utf-8")).hexdigest()[:12]
            articles.append(
                NewsArticle(
                    article_id=f"exa_{asset.ticker}_{aid}",
                    ticker=asset.ticker,
                    exchange=asset.exchange,  # type: ignore[arg-type]
                    source="exa",
                    published_at_utc=pub_dt,
                    title=title,
                    text=text or " ".join(highlights),
                    highlights=highlights,
                    url=url,
                    author=getattr(res, "author", None),
                )
            )
        logger.info("Exa.com returned %d articles for %s", len(articles), asset.ticker)
        return articles
