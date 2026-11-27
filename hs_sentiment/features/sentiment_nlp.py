"""Multilingual financial sentiment NLP engine for HKEX (EN/ZH-HK) and KRX (EN/KO)."""

from __future__ import annotations

import math
import re
from typing import Dict, Tuple

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from hs_sentiment.models import NewsArticle, SocialPost

_VADER = SentimentIntensityAnalyzer()
_VADER.lexicon.update(
    {
        "bullish": 2.4,
        "breakout": 2.1,
        "accumulation": 1.8,
        "upgrade": 2.0,
        "outperform": 1.9,
        "beat": 1.6,
        "surge": 2.2,
        "rally": 2.0,
        "upside": 1.5,
        "undervalued": 1.7,
        "bearish": -2.4,
        "selloff": -2.2,
        "downgrade": -2.1,
        "underperform": -1.9,
        "miss": -1.7,
        "plunge": -2.4,
        "headwind": -1.6,
        "headwinds": -1.6,
        "overvalued": -1.6,
        "trimming": -1.1,
        "breakdown": -2.0,
        "dilution": -1.9,
    }
)

_ZH_LEXICON: Dict[str, float] = {
    "爆升": 0.90,
    "大升": 0.80,
    "超預期": 0.80,
    "強勢突破": 0.85,
    "突破阻力": 0.80,
    "掃貨": 0.75,
    "北水流入": 0.75,
    "北水持續流入": 0.85,
    "睇好": 0.65,
    "目標睇高": 0.70,
    "強勢": 0.55,
    "買入": 0.60,
    "加倉": 0.60,
    "利好": 0.65,
    "創新高": 0.80,
    "反彈": 0.50,
    "坐貨": 0.45,
    "穩健": 0.40,
    "增長勁": 0.75,
    "升勢": 0.55,
    "突破": 0.55,
    "插水": -0.85,
    "大跌": -0.80,
    "止蝕": -0.65,
    "獲利回吐": -0.55,
    "跌穿": -0.75,
    "下行風險": -0.70,
    "淨流出": -0.70,
    "流出": -0.45,
    "轉弱": -0.65,
    "看淡": -0.65,
    "沽空": -0.65,
    "出貨": -0.65,
    "縮水": -0.55,
    "虧損": -0.75,
    "壓力大": -0.55,
    "唔敢撈底": -0.65,
    "橫行整固": 0.0,
}

_KO_LEXICON: Dict[str, float] = {
    "떡상": 0.90,
    "급등": 0.85,
    "서프라이즈": 0.80,
    "순매수": 0.75,
    "목표가 상향": 0.80,
    "상향": 0.55,
    "호재": 0.75,
    "돌파": 0.65,
    "저평가": 0.65,
    "매수": 0.60,
    "상승 추세": 0.75,
    "상승": 0.55,
    "강세": 0.65,
    "모멘텀": 0.50,
    "신고가": 0.80,
    "반등": 0.55,
    "가즈아": 0.65,
    "유입": 0.50,
    "떡락": -0.90,
    "급락": -0.85,
    "폭락": -0.90,
    "어닝쇼크": -0.85,
    "순매도": -0.75,
    "매도세": -0.70,
    "손절": -0.70,
    "악재": -0.75,
    "이탈": -0.65,
    "하방 압력": -0.75,
    "차익실현": -0.50,
    "둔화": -0.60,
    "리스크": -0.50,
    "위험": -0.55,
    "약세": -0.65,
    "물타기": -0.35,
    "하락": -0.55,
    "횡보": 0.0,
}

_NEGATORS = ("唔", "不", "無", "未", "not ", "no ", "never ", "안 ", "못 ")
_BULL_EMOJI_RE = re.compile(r"[🚀📈💎🔥💪]")
_BEAR_EMOJI_RE = re.compile(r"[📉🩸💀🔻]")


def _score_lexicon(text: str, lexicon: Dict[str, float]) -> Tuple[float, int]:
    score = 0.0
    hits = 0
    for phrase in sorted(lexicon.keys(), key=len, reverse=True):
        idx = text.find(phrase)
        if idx != -1:
            val = lexicon[phrase]
            prefix = text[max(0, idx - 4) : idx]
            if any(neg in prefix for neg in _NEGATORS):
                val = -0.75 * val
            score += val
            hits += 1
    return score, hits


def score_financial_text(text: str) -> float:
    if not text or not text.strip():
        return 0.0

    vader_comp = float(_VADER.polarity_scores(text)["compound"])
    zh_score, zh_hits = _score_lexicon(text, _ZH_LEXICON)
    ko_score, ko_hits = _score_lexicon(text, _KO_LEXICON)
    lex_hits = zh_hits + ko_hits
    lex_score = math.tanh((zh_score + ko_score) / max(1.0, math.sqrt(max(1, lex_hits))))

    bull_emojis = len(_BULL_EMOJI_RE.findall(text))
    bear_emojis = len(_BEAR_EMOJI_RE.findall(text))
    emoji_bias = math.tanh(0.35 * (bull_emojis - bear_emojis))

    if lex_hits > 0 and abs(vader_comp) > 0.05:
        combined = 0.65 * lex_score + 0.30 * vader_comp + 0.05 * emoji_bias
    elif lex_hits > 0:
        combined = 0.90 * lex_score + 0.10 * emoji_bias
    else:
        combined = 0.90 * vader_comp + 0.10 * emoji_bias

    return float(max(-1.0, min(1.0, combined)))


def compute_post_weights(post: SocialPost) -> Tuple[float, float]:
    engagement_raw = post.likes + 2.0 * post.reposts + 0.05 * post.views
    engagement_weight = 1.0 + math.log1p(max(0.0, engagement_raw))
    credibility_weight = 1.0 + 0.35 * math.log1p(max(0, post.author_followers))
    return float(engagement_weight), float(credibility_weight)


def enrich_posts_and_news(
    posts: list[SocialPost], articles: list[NewsArticle]
) -> Tuple[list[SocialPost], list[NewsArticle]]:
    for p in posts:
        p.sentiment_raw = score_financial_text(p.text)
        ew, cw = compute_post_weights(p)
        p.engagement_weight = ew
        p.credibility_weight = cw

    for a in articles:
        combined_text = f"{a.title}. {' '.join(a.highlights[:2])} {a.text[:500]}"
        a.sentiment_raw = score_financial_text(combined_text)

    return posts, articles
