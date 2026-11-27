"""Apify-based multi-source social sentiment scrapers for HKEX and KRX."""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from apify_client import ApifyClient
from dateutil import parser as dt_parser

from hs_sentiment.config import APIFY_ACTORS, AssetSpec
from hs_sentiment.models import SocialPost

logger = logging.getLogger(__name__)


def _parse_utc_timestamp(raw_ts: Any, fallback_dt: Optional[datetime] = None) -> datetime:
    if raw_ts is None:
        return fallback_dt or datetime.now(timezone.utc)
    if isinstance(raw_ts, (int, float)):
        epoch = raw_ts / 1000.0 if raw_ts > 1e12 else float(raw_ts)
        return datetime.fromtimestamp(epoch, tz=timezone.utc)
    if isinstance(raw_ts, datetime):
        return raw_ts.astimezone(timezone.utc) if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
    try:
        parsed = dt_parser.parse(str(raw_ts))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except Exception:
        return fallback_dt or datetime.now(timezone.utc)


def _make_post_id(source: str, ticker: str, ts: datetime, text: str) -> str:
    digest = hashlib.sha1(f"{source}:{ticker}:{ts.isoformat()}:{text[:80]}".encode("utf-8")).hexdigest()[:12]
    return f"{source}_{ticker}_{digest}"


def _matches_asset(text: str, asset: AssetSpec) -> bool:
    lower = text.lower()
    terms = [asset.ticker.lower(), asset.local_code.lower()] + [c.lower() for c in asset.cashtags] + [k.lower() for k in asset.keywords]
    return any(term in lower for term in terms)


class ApifySocialScraper:
    """
    Production Apify scraper client covering 2+ social sources per exchange:
      - HKEX: LIHKG (`claude_code_reviewer/lihkg-scraper`), AAStocks (`claude_code_reviewer/aastocks-scraper-en`),
              Telegram (`tri_angle/telegram-scraper`), plus `apify/cheerio-scraper` fallback.
      - KRX:  Naver Finance 종목토론실 (`parseforge/naver-finance-scraper`),
              Daum Finance (`rainminer/daum-search-scraper`),
              Telegram (`tri_angle/telegram-scraper`), plus `apify/cheerio-scraper` fallback.
    """

    def __init__(self, api_token: Optional[str] = None, timeout_secs: int = 120):
        self.api_token = api_token or os.getenv("APIFY_API_TOKEN") or os.getenv("APIFY_TOKEN")
        if not self.api_token:
            raise ValueError("APIFY_API_TOKEN is required for live Apify scraping.")
        self.client = ApifyClient(self.api_token)
        self.timeout_secs = timeout_secs

    def _run_actor(self, actor_id: str, run_input: Dict[str, Any], limit: int = 60) -> List[Dict[str, Any]]:
        logger.info("Running Apify actor %s", actor_id)
        call_kwargs: Dict[str, Any] = {
            "run_input": run_input,
            "run_timeout": timedelta(seconds=self.timeout_secs),
        }
        if limit >= 25:
            call_kwargs["max_items"] = limit
        run = self.client.actor(actor_id).call(**call_kwargs)
        if run is None:
            return []
        dataset_id = getattr(run, "default_dataset_id", None)
        if dataset_id is None and isinstance(run, dict):
            dataset_id = run.get("defaultDatasetId")
        if not dataset_id:
            return []
        items = list(self.client.dataset(dataset_id).iterate_items(limit=limit))
        logger.info("Actor %s returned %d items", actor_id, len(items))
        return items

    def scrape_hkex_asset(self, asset: AssetSpec, lookback_days: int = 10) -> List[SocialPost]:
        cutoff_utc = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        posts: List[SocialPost] = []

        lihkg_actor = APIFY_ACTORS["HKEX"]["lihkg"]
        try:
            items = self._run_actor(
                lihkg_actor,
                {
                    "mode": "thread-list",
                    "catIds": ["15"],
                    "searchQueries": [asset.local_code, asset.keywords[0], asset.keywords[1]],
                    "maxItems": 40,
                    "sort": "desc",
                },
            )
            for item in items:
                text = (item.get("title", "") + "\n" + item.get("text", item.get("content", ""))).strip()
                if not text:
                    continue
                ts = _parse_utc_timestamp(item.get("create_time") or item.get("publishedAt") or item.get("createdAt"))
                if ts < cutoff_utc:
                    continue
                posts.append(
                    SocialPost(
                        post_id=_make_post_id("lihkg", asset.ticker, ts, text),
                        ticker=asset.ticker,
                        exchange="HKEX",
                        source="lihkg",
                        actor_id=lihkg_actor,
                        published_at_utc=ts,
                        text=text,
                        author=str(item.get("user_nickname") or item.get("author") or "lihkg_user"),
                        author_followers=int(item.get("authorFollowers", 0) or 0),
                        likes=int(item.get("like_count", item.get("likes", 0)) or 0),
                        reposts=int(item.get("no_of_reply", item.get("replies", 0)) or 0),
                        views=int(item.get("views", 0) or 0),
                        url=item.get("url"),
                        language_hint="zh-HK",
                    )
                )
        except Exception as exc:
            logger.warning("LIHKG actor failed for %s (%s), trying Cheerio fallback.", asset.ticker, exc)
            posts.extend(self._cheerio_fallback_scrape(asset, "lihkg", "https://lihkg.com/category/15", cutoff_utc))

        aa_actor = APIFY_ACTORS["HKEX"]["aastocks"]
        try:
            items = self._run_actor(
                aa_actor,
                {"tickers": [asset.local_code], "maxNewsItems": 30, "includeComments": True},
            )
            for item in items:
                text = (item.get("headline", item.get("title", "")) + "\n" + item.get("summary", item.get("comment", ""))).strip()
                if not text:
                    continue
                ts = _parse_utc_timestamp(item.get("publishedAt") or item.get("date") or item.get("timestamp"))
                if ts < cutoff_utc:
                    continue
                posts.append(
                    SocialPost(
                        post_id=_make_post_id("aastocks", asset.ticker, ts, text),
                        ticker=asset.ticker,
                        exchange="HKEX",
                        source="aastocks",
                        actor_id=aa_actor,
                        published_at_utc=ts,
                        text=text,
                        author=str(item.get("author") or "aastocks_member"),
                        author_followers=int(item.get("authorFollowers", 50) or 50),
                        likes=int(item.get("likes", item.get("recommends", 0)) or 0),
                        reposts=int(item.get("shares", 0) or 0),
                        views=int(item.get("views", 0) or 0),
                        url=item.get("url"),
                        language_hint="zh-HK",
                    )
                )
        except Exception as exc:
            logger.warning("AAStocks actor failed for %s (%s).", asset.ticker, exc)

        posts.extend(self._scrape_telegram(asset, cutoff_utc))
        return posts

    def scrape_krx_asset(self, asset: AssetSpec, lookback_days: int = 10) -> List[SocialPost]:
        cutoff_utc = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        posts: List[SocialPost] = []

        naver_actor = APIFY_ACTORS["KRX"]["naver_finance"]
        try:
            items = self._run_actor(
                naver_actor,
                {"stockCodes": [asset.local_code], "includeDiscussionBoard": True, "maxPosts": 50},
            )
            for item in items:
                text = (item.get("title", "") + "\n" + item.get("body", item.get("content", ""))).strip()
                if not text:
                    continue
                ts = _parse_utc_timestamp(item.get("date") or item.get("createdAt") or item.get("timestamp"))
                if ts < cutoff_utc:
                    continue
                posts.append(
                    SocialPost(
                        post_id=_make_post_id("naver_finance", asset.ticker, ts, text),
                        ticker=asset.ticker,
                        exchange="KRX",
                        source="naver_finance",
                        actor_id=naver_actor,
                        published_at_utc=ts,
                        text=text,
                        author=str(item.get("author") or "naver_trader"),
                        author_followers=int(item.get("authorFollowers", 0) or 0),
                        likes=int(item.get("agree", item.get("likes", 0)) or 0),
                        reposts=int(item.get("comments", 0) or 0),
                        views=int(item.get("views", item.get("readCount", 0)) or 0),
                        url=item.get("url") or f"https://finance.naver.com/item/board.naver?code={asset.local_code}",
                        language_hint="ko",
                    )
                )
        except Exception as exc:
            logger.warning("Naver Finance actor failed for %s (%s), trying Cheerio fallback.", asset.ticker, exc)
            posts.extend(
                self._cheerio_fallback_scrape(
                    asset,
                    "naver_finance",
                    f"https://finance.naver.com/item/board.naver?code={asset.local_code}",
                    cutoff_utc,
                )
            )

        daum_actor = APIFY_ACTORS["KRX"]["daum_finance"]
        try:
            items = self._run_actor(
                daum_actor,
                {
                    "startUrls": [
                        {"url": f"https://search.daum.net/search?w=tot&q={asset.local_code}+주가"},
                        {"url": f"https://finance.daum.net/quotes/A{asset.local_code}"},
                    ],
                    "maxResults": 30,
                },
            )
            for item in items:
                text = (item.get("title", "") + "\n" + item.get("snippet", item.get("description", ""))).strip()
                if not text:
                    continue
                ts = _parse_utc_timestamp(item.get("publishedAt") or item.get("date"))
                if ts < cutoff_utc:
                    continue
                posts.append(
                    SocialPost(
                        post_id=_make_post_id("daum_finance", asset.ticker, ts, text),
                        ticker=asset.ticker,
                        exchange="KRX",
                        source="daum_finance",
                        actor_id=daum_actor,
                        published_at_utc=ts,
                        text=text,
                        author=str(item.get("author") or "daum_user"),
                        author_followers=int(item.get("authorFollowers", 0) or 0),
                        likes=int(item.get("likes", 0) or 0),
                        reposts=int(item.get("comments", 0) or 0),
                        views=int(item.get("views", 0) or 0),
                        url=item.get("url"),
                        language_hint="ko",
                    )
                )
        except Exception as exc:
            logger.warning("Daum Finance actor failed for %s (%s).", asset.ticker, exc)

        posts.extend(self._scrape_telegram(asset, cutoff_utc))
        return posts

    def _scrape_telegram(self, asset: AssetSpec, cutoff_utc: datetime) -> List[SocialPost]:
        tg_actor = APIFY_ACTORS[asset.exchange]["telegram"]
        posts: List[SocialPost] = []
        if not asset.telegram_channels:
            return posts
        try:
            items = self._run_actor(
                tg_actor,
                {"profiles": asset.telegram_channels, "postsLimit": 50},
            )
            for item in items:
                text = str(item.get("text") or item.get("message") or "").strip()
                if not text or not _matches_asset(text, asset):
                    continue
                ts = _parse_utc_timestamp(item.get("date") or item.get("publishedAt"))
                if ts < cutoff_utc:
                    continue
                posts.append(
                    SocialPost(
                        post_id=_make_post_id("telegram", asset.ticker, ts, text),
                        ticker=asset.ticker,
                        exchange=asset.exchange,  # type: ignore[arg-type]
                        source="telegram",
                        actor_id=tg_actor,
                        published_at_utc=ts,
                        text=text,
                        author=str(item.get("channel") or item.get("author") or "tg_channel"),
                        author_followers=int(item.get("subscribers", item.get("channelMembers", 1200)) or 1200),
                        likes=int(item.get("reactions", item.get("likes", 0)) or 0),
                        reposts=int(item.get("forwards", item.get("reposts", 0)) or 0),
                        views=int(item.get("views", 0) or 0),
                        url=item.get("url"),
                        language_hint="auto",
                    )
                )
        except Exception as exc:
            logger.warning("Telegram actor failed for %s: %s", asset.ticker, exc)
        return posts

    def _cheerio_fallback_scrape(
        self, asset: AssetSpec, source: str, start_url: str, cutoff_utc: datetime
    ) -> List[SocialPost]:
        cheerio_actor = APIFY_ACTORS[asset.exchange]["cheerio_fallback"]
        posts: List[SocialPost] = []
        try:
            items = self._run_actor(
                cheerio_actor,
                {
                    "startUrls": [{"url": start_url}],
                    "maxRequestsPerCrawl": 5,
                    "pageFunction": """async function pageFunction(context) {
                        const { $, request } = context;
                        const rows = [];
                        $('a, tr, article, .title').each((_, el) => {
                            const txt = $(el).text().trim();
                            if (txt.length > 10 && txt.length < 300) rows.push({ text: txt, url: request.url });
                        });
                        return rows.slice(0, 30);
                    }""",
                },
                limit=30,
            )
            now_utc = datetime.now(timezone.utc)
            for item in items:
                text = str(item.get("text", "")).strip()
                if not text or not _matches_asset(text, asset):
                    continue
                if now_utc >= cutoff_utc:
                    posts.append(
                        SocialPost(
                            post_id=_make_post_id(source, asset.ticker, now_utc, text),
                            ticker=asset.ticker,
                            exchange=asset.exchange,  # type: ignore[arg-type]
                            source=source,
                            actor_id=cheerio_actor,
                            published_at_utc=now_utc,
                            text=text,
                            url=item.get("url") or start_url,
                        )
                    )
        except Exception as exc:
            logger.warning("Cheerio fallback failed for %s (%s): %s", asset.ticker, source, exc)
        return posts

    def scrape_asset(self, asset: AssetSpec, lookback_days: int = 10) -> List[SocialPost]:
        if asset.exchange == "HKEX":
            return self.scrape_hkex_asset(asset, lookback_days=lookback_days)
        return self.scrape_krx_asset(asset, lookback_days=lookback_days)
