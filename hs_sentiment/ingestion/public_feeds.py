"""Free/no-key public internet data collectors (Google News RSS, AAStocks News, Yahoo Search News)."""

from __future__ import annotations

import hashlib
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import List
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup
from dateutil import parser as dt_parser

from hs_sentiment.config import AssetSpec
from hs_sentiment.models import NewsArticle

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)"
}


def fetch_google_news_rss(asset: AssetSpec, lookback_days: int = 10, limit: int = 12) -> List[NewsArticle]:
    """Fetch live multilingual Google News RSS articles aligned to UTC."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    if asset.exchange == "HKEX":
        query = quote_plus(f"{asset.name} OR {asset.local_code}.HK")
        url = f"https://news.google.com/rss/search?q={query}&hl=en-HK&gl=HK&ceid=HK:en"
    else:
        kw_ko = asset.keywords[1] if len(asset.keywords) > 1 else asset.name
        query = quote_plus(f"{kw_ko} 주가")
        url = f"https://news.google.com/rss/search?q={query}&hl=ko&gl=KR&ceid=KR:ko"

    articles: List[NewsArticle] = []
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=8)
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = item.findtext("pubDate")
            if not title:
                continue
            try:
                pub_dt = dt_parser.parse(pub_raw) if pub_raw else datetime.now(timezone.utc)
                pub_dt = pub_dt.astimezone(timezone.utc) if pub_dt.tzinfo else pub_dt.replace(tzinfo=timezone.utc)
            except Exception:
                pub_dt = datetime.now(timezone.utc)
            if pub_dt < cutoff:
                continue
            aid = hashlib.sha1(f"gnews:{asset.ticker}:{link}:{title}".encode("utf-8")).hexdigest()[:12]
            articles.append(
                NewsArticle(
                    article_id=f"gnews_{asset.ticker}_{aid}",
                    ticker=asset.ticker,
                    exchange=asset.exchange,  # type: ignore[arg-type]
                    source="google_news_rss",
                    published_at_utc=pub_dt,
                    title=title,
                    text=title,
                    highlights=[title],
                    url=link,
                )
            )
    except Exception as exc:
        logger.debug("Google News RSS failed for %s: %s", asset.ticker, exc)
    return articles


def fetch_aastocks_public_news(asset: AssetSpec, limit: int = 10) -> List[NewsArticle]:
    """Fetch public AAStocks headlines for HKEX tickers without an API key."""
    if asset.exchange != "HKEX":
        return []
    url = f"https://www.aastocks.com/en/stocks/analysis/stock-aafn/{asset.local_code}/0/all/1"
    articles: List[NewsArticle] = []
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=8)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        now_utc = datetime.now(timezone.utc)
        seen = set()
        for a in soup.select('.newshead4 a, .newshead5 a, a[href*="aafn-con"]'):
            title = a.get_text(strip=True)
            href = a.get("href", "")
            if len(title) < 12 or title in seen:
                continue
            seen.add(title)
            full_url = href if href.startswith("http") else f"https://www.aastocks.com{href}"
            aid = hashlib.sha1(f"aastocks_pub:{asset.ticker}:{title}".encode("utf-8")).hexdigest()[:12]
            articles.append(
                NewsArticle(
                    article_id=f"aa_pub_{asset.ticker}_{aid}",
                    ticker=asset.ticker,
                    exchange="HKEX",
                    source="aastocks_public",
                    published_at_utc=now_utc,
                    title=title,
                    text=title,
                    highlights=[title],
                    url=full_url,
                )
            )
            if len(articles) >= limit:
                break
    except Exception as exc:
        logger.debug("AAStocks public feed failed for %s: %s", asset.ticker, exc)
    return articles
