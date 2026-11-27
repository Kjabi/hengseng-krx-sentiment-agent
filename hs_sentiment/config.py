"""Configuration, asset universe, Apify Actor registry, and pipeline settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class AssetSpec:
    """Specification for a tracked equity asset on HKEX or KRX."""

    ticker: str
    exchange: str  # "HKEX" or "KRX"
    name: str
    currency: str
    cashtags: List[str]
    keywords: List[str]
    local_code: str
    sector: str
    telegram_channels: List[str] = field(default_factory=list)


HKEX_ASSETS: List[AssetSpec] = [
    AssetSpec(
        ticker="0700.HK",
        exchange="HKEX",
        name="Tencent Holdings",
        currency="HKD",
        cashtags=["$0700", "$0700.HK", "$TCEHY", "#0700"],
        keywords=["Tencent", "騰訊", "腾讯", "0700.HK", "700號", "馬化騰"],
        local_code="0700",
        sector="Communication Services",
        telegram_channels=["hkstockalert", "hsi_traders"],
    ),
    AssetSpec(
        ticker="9988.HK",
        exchange="HKEX",
        name="Alibaba Group",
        currency="HKD",
        cashtags=["$9988", "$9988.HK", "$BABA", "#9988"],
        keywords=["Alibaba", "阿里巴巴", "阿里", "9988.HK", "BABA"],
        local_code="9988",
        sector="Consumer Discretionary",
        telegram_channels=["hkstockalert", "hsi_traders"],
    ),
    AssetSpec(
        ticker="3690.HK",
        exchange="HKEX",
        name="Meituan",
        currency="HKD",
        cashtags=["$3690", "$3690.HK", "#3690"],
        keywords=["Meituan", "美團", "美团", "3690.HK"],
        local_code="3690",
        sector="Consumer Discretionary",
        telegram_channels=["hkstockalert", "hsi_traders"],
    ),
    AssetSpec(
        ticker="1299.HK",
        exchange="HKEX",
        name="AIA Group",
        currency="HKD",
        cashtags=["$1299", "$1299.HK", "#1299"],
        keywords=["AIA", "友邦保險", "友邦", "1299.HK"],
        local_code="1299",
        sector="Financials",
        telegram_channels=["hkstockalert", "hsi_traders"],
    ),
    AssetSpec(
        ticker="0005.HK",
        exchange="HKEX",
        name="HSBC Holdings",
        currency="HKD",
        cashtags=["$0005", "$0005.HK", "$HSBC", "#0005"],
        keywords=["HSBC", "匯豐", "汇丰", "大笨象", "0005.HK"],
        local_code="0005",
        sector="Financials",
        telegram_channels=["hkstockalert", "hsi_traders"],
    ),
]

KRX_ASSETS: List[AssetSpec] = [
    AssetSpec(
        ticker="005930.KS",
        exchange="KRX",
        name="Samsung Electronics",
        currency="KRW",
        cashtags=["$005930", "$005930.KS", "#삼성전자"],
        keywords=["Samsung Electronics", "삼성전자", "삼전", "005930"],
        local_code="005930",
        sector="Information Technology",
        telegram_channels=["krx_stock_alerts", "kospi_research"],
    ),
    AssetSpec(
        ticker="000660.KS",
        exchange="KRX",
        name="SK Hynix",
        currency="KRW",
        cashtags=["$000660", "$000660.KS", "#SK하이닉스"],
        keywords=["SK Hynix", "SK하이닉스", "하이닉스", "000660", "HBM"],
        local_code="000660",
        sector="Information Technology",
        telegram_channels=["krx_stock_alerts", "kospi_research"],
    ),
    AssetSpec(
        ticker="035420.KS",
        exchange="KRX",
        name="NAVER Corp",
        currency="KRW",
        cashtags=["$035420", "$035420.KS", "#네이버"],
        keywords=["NAVER", "네이버", "035420"],
        local_code="035420",
        sector="Communication Services",
        telegram_channels=["krx_stock_alerts", "kospi_research"],
    ),
    AssetSpec(
        ticker="005380.KS",
        exchange="KRX",
        name="Hyundai Motor",
        currency="KRW",
        cashtags=["$005380", "$005380.KS", "#현대차"],
        keywords=["Hyundai Motor", "현대차", "현대자동차", "005380"],
        local_code="005380",
        sector="Consumer Discretionary",
        telegram_channels=["krx_stock_alerts", "kospi_research"],
    ),
    AssetSpec(
        ticker="051910.KS",
        exchange="KRX",
        name="LG Chem",
        currency="KRW",
        cashtags=["$051910", "$051910.KS", "#LG화학"],
        keywords=["LG Chem", "LG화학", "051910"],
        local_code="051910",
        sector="Materials",
        telegram_channels=["krx_stock_alerts", "kospi_research"],
    ),
]

ALL_ASSETS: List[AssetSpec] = HKEX_ASSETS + KRX_ASSETS
ASSET_BY_TICKER: Dict[str, AssetSpec] = {a.ticker: a for a in ALL_ASSETS}

APIFY_ACTORS: Dict[str, Dict[str, str]] = {
    "HKEX": {
        "lihkg": os.getenv("APIFY_ACTOR_LIHKG", "claude_code_reviewer/lihkg-scraper"),
        "aastocks": os.getenv("APIFY_ACTOR_AASTOCKS", "claude_code_reviewer/aastocks-scraper-en"),
        "telegram": os.getenv("APIFY_ACTOR_TELEGRAM", "tri_angle/telegram-scraper"),
        "cheerio_fallback": os.getenv("APIFY_ACTOR_CHEERIO_FALLBACK", "apify/cheerio-scraper"),
    },
    "KRX": {
        "naver_finance": os.getenv("APIFY_ACTOR_NAVER_FINANCE", "parseforge/naver-finance-scraper"),
        "daum_finance": os.getenv("APIFY_ACTOR_DAUM_SEARCH", "rainminer/daum-search-scraper"),
        "telegram": os.getenv("APIFY_ACTOR_TELEGRAM", "tri_angle/telegram-scraper"),
        "cheerio_fallback": os.getenv("APIFY_ACTOR_CHEERIO_FALLBACK", "apify/cheerio-scraper"),
    },
}

EXCHANGE_SOURCES: Dict[str, List[str]] = {
    "HKEX": ["lihkg", "aastocks", "telegram"],
    "KRX": ["naver_finance", "daum_finance", "telegram"],
}

DEFAULT_TX_COST_BPS: float = 10.0
