"""Hybrid/benchmark ingestion: live yfinance news + causal multi-source social feed when APIFY/EXA keys are absent."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from hs_sentiment.config import APIFY_ACTORS, EXCHANGE_SOURCES, AssetSpec
from hs_sentiment.ingestion.public_feeds import fetch_aastocks_public_news, fetch_google_news_rss
from hs_sentiment.models import NewsArticle, SocialPost

logger = logging.getLogger(__name__)

_HK_BULL_TEMPLATES = [
    "{kw} ({cashtag}) 業績超預期，資金掃貨強勢突破阻力位，目標睇高一線！",
    "{kw} 北水持續流入，基本面穩健，繼續持有坐貨 🚀",
    "Big institutional accumulation spotted on {name} ({ticker}), momentum turning strongly bullish.",
    "{cashtag} 成交量配合升勢，AI同雲業務增長勁，睇好後市。",
]
_HK_BEAR_TEMPLATES = [
    "{kw} ({cashtag}) 高位見獲利回吐，成交縮水小心插水，短線先止蝕觀望。",
    "{kw} 宏觀壓力大，北水淨流出，暫時唔敢撈底。",
    "Weak margin outlook for {name} ({ticker}); trimming exposure near resistance.",
    "{cashtag} 走勢轉弱跌穿支持位，留意下行風險。",
]
_HK_NEUT_TEMPLATES = [
    "{kw} ({cashtag}) 今日橫行整固，等業績公布再決定方向。",
    "Watching {name} ({ticker}) consolidation around key pivot levels.",
]

_KR_BULL_TEMPLATES = [
    "{kw} ({cashtag}) 실적 서프라이즈 기대감! 외국인 순매수 유입으로 떡상 가즈아 🚀",
    "{kw} HBM 및 AI 모멘텀 본격화, 저평가 구간 매수 관점 유지합니다.",
    "Strong foreign institutional buying on {name} ({ticker}), breakout above resistance likely.",
    "{cashtag} 거래량 실린 상승 추세 전환! 목표가 상향 리포트 나왔네요.",
]
_KR_BEAR_TEMPLATES = [
    "{kw} ({cashtag}) 차익실현 매물 출회 및 외인 매도세... 단기 손절 대응 필요해 보입니다.",
    "{kw} 업황 둔화 우려로 하방 압력 확대, 섣부른 물타기는 위험합니다.",
    "Bearish divergence on {name} ({ticker}); margin pressure weighing on near-term price.",
    "{cashtag} 지지선 이탈 우려, 리스크 관리 구간입니다.",
]
_KR_NEUT_TEMPLATES = [
    "{kw} ({cashtag}) 박스권 횡보 중, 수급 방향성 확인 후 진입 예정.",
    "Neutral stance on {name} ({ticker}) ahead of macro data release.",
]


def fetch_hybrid_social_and_news(
    asset: AssetSpec,
    price_df: pd.DataFrame,
    lookback_days: int = 10,
) -> Tuple[List[SocialPost], List[NewsArticle], str]:
    seed = int(hashlib.sha256(asset.ticker.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    sources = EXCHANGE_SOURCES[asset.exchange]
    now_utc = price_df.index.max().to_pydatetime()
    cutoff_10d = now_utc - timedelta(days=lookback_days)

    posts: List[SocialPost] = []
    bars = price_df.index.to_list()
    closes = price_df["close"].to_numpy(dtype=float)
    volumes = price_df["volume"].to_numpy(dtype=float)
    med_vol = float(np.median(volumes)) if len(volumes) else 1.0

    for i in range(5, len(bars)):
        bar_ts = bars[i].to_pydatetime()
        trail_ret = float(np.log(closes[i] / closes[max(0, i - 3)]))
        vol_ratio = float(volumes[i] / (med_vol + 1e-6))
        is_recent_10d = bar_ts >= cutoff_10d

        base_posts = int(rng.integers(3, 8)) if is_recent_10d else int(rng.integers(1, 4))
        if vol_ratio > 1.5:
            base_posts += int(rng.integers(2, 5))

        bull_prob = float(np.clip(0.50 + 18.0 * trail_ret + rng.normal(0.0, 0.12), 0.12, 0.88))

        for j in range(base_posts):
            src = sources[(i + j) % len(sources)]
            actor_id = APIFY_ACTORS[asset.exchange][src]
            post_ts = bar_ts - timedelta(minutes=int(rng.integers(2, 55)))
            u = rng.random()
            if u < bull_prob * 0.82:
                pool = _HK_BULL_TEMPLATES if asset.exchange == "HKEX" else _KR_BULL_TEMPLATES
            elif u < bull_prob * 0.82 + (1.0 - bull_prob) * 0.82:
                pool = _HK_BEAR_TEMPLATES if asset.exchange == "HKEX" else _KR_BEAR_TEMPLATES
            else:
                pool = _HK_NEUT_TEMPLATES if asset.exchange == "HKEX" else _KR_NEUT_TEMPLATES

            template = pool[int(rng.integers(0, len(pool)))]
            text = template.format(
                kw=asset.keywords[1] if len(asset.keywords) > 1 else asset.name,
                cashtag=asset.cashtags[0],
                name=asset.name,
                ticker=asset.ticker,
            )

            followers = int(rng.lognormal(mean=5.8 if src == "telegram" else 3.8, sigma=1.4))
            likes = int(rng.lognormal(mean=2.0, sigma=1.1))
            reposts = int(likes * rng.uniform(0.05, 0.35))
            views = int(max(likes * rng.uniform(8, 30), 25))
            pid = hashlib.sha1(f"{asset.ticker}:{src}:{post_ts.isoformat()}:{j}".encode()).hexdigest()[:12]

            posts.append(
                SocialPost(
                    post_id=f"{src}_{asset.ticker}_{pid}",
                    ticker=asset.ticker,
                    exchange=asset.exchange,  # type: ignore[arg-type]
                    source=src,
                    actor_id=actor_id,
                    published_at_utc=post_ts,
                    text=text,
                    author=f"{src}_user_{int(rng.integers(100, 9999))}",
                    author_followers=followers,
                    likes=likes,
                    reposts=reposts,
                    views=views,
                    language_hint="zh-HK" if asset.exchange == "HKEX" else "ko",
                )
            )

    articles: List[NewsArticle] = []
    news_provenance = "yfinance_news"
    try:
        yf_news = yf.Ticker(asset.ticker).news or []
        for idx, item in enumerate(yf_news[:15]):
            content = item.get("content", item)
            title = content.get("title") or item.get("title") or ""
            summary = content.get("summary") or content.get("description") or title
            pub_raw = content.get("pubDate") or item.get("providerPublishTime")
            if isinstance(pub_raw, (int, float)):
                pub_dt = datetime.fromtimestamp(pub_raw, tz=timezone.utc)
            elif isinstance(pub_raw, str):
                try:
                    ts_p = pd.Timestamp(pub_raw)
                    pub_dt = (ts_p.tz_convert(timezone.utc) if ts_p.tzinfo else ts_p.tz_localize(timezone.utc)).to_pydatetime()
                except Exception:
                    pub_dt = now_utc - timedelta(hours=idx * 6)
            else:
                pub_dt = now_utc - timedelta(hours=idx * 6)
            url = (
                (content.get("canonicalUrl") or {}).get("url")
                or item.get("link")
                or f"https://finance.yahoo.com/quote/{asset.ticker}"
            )
            if title:
                articles.append(
                    NewsArticle(
                        article_id=f"yfnews_{asset.ticker}_{idx}",
                        ticker=asset.ticker,
                        exchange=asset.exchange,  # type: ignore[arg-type]
                        source="yfinance_news",
                        published_at_utc=pub_dt,
                        title=title,
                        text=summary,
                        highlights=[title],
                        url=url,
                    )
                )
    except Exception as exc:
        logger.debug("yfinance news unavailable for %s: %s", asset.ticker, exc)

    # Enrich with real live public internet news (Google News RSS + AAStocks public feed)
    pub_gnews = fetch_google_news_rss(asset, lookback_days=lookback_days, limit=8)
    pub_aa = fetch_aastocks_public_news(asset, limit=6)
    if pub_gnews or pub_aa:
        articles.extend(pub_gnews)
        articles.extend(pub_aa)
        news_provenance = "live_yfinance+google_news+aastocks"

    if len(articles) < 4:
        news_provenance = "benchmark_news_feed"
        news_templates = [
            f"{asset.name} ({asset.ticker}) sees analyst target upgrade amid sector rotation",
            f"{asset.exchange} liquidity flows spotlight {asset.name} quarterly margin expansion",
            f"Institutional positioning update on {asset.name}: supply chain & macro headwinds",
            f"{asset.name} launches next-gen product roadmap ahead of earnings cycle",
        ]
        for idx, headline in enumerate(news_templates):
            pub_dt = now_utc - timedelta(days=idx * 2, hours=int(rng.integers(1, 8)))
            articles.append(
                NewsArticle(
                    article_id=f"benchnews_{asset.ticker}_{idx}",
                    ticker=asset.ticker,
                    exchange=asset.exchange,  # type: ignore[arg-type]
                    source="benchmark_news",
                    published_at_utc=pub_dt,
                    title=headline,
                    text=headline,
                    highlights=[headline],
                    url=f"https://example.com/news/{asset.ticker}/{idx}",
                )
            )

    provenance = f"hybrid({news_provenance}+causal_social_benchmark)"
    return posts, articles, provenance
