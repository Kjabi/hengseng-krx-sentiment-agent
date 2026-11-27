"""Unit tests for multilingual financial sentiment NLP and engagement weighting."""

from datetime import datetime, timezone

from hs_sentiment.features.sentiment_nlp import compute_post_weights, score_financial_text
from hs_sentiment.models import SocialPost


def test_multilingual_sentiment_polarity():
    assert score_financial_text("Tencent breakout and institutional accumulation, strong upgrade!") > 0.3
    assert score_financial_text("騰訊 業績超預期，北水持續流入掃貨 🚀") > 0.3
    assert score_financial_text("美團 高位獲利回吐小心插水，跌穿支持位先止蝕") < -0.3
    assert score_financial_text("삼성전자 실적 서프라이즈 외국인 순매수 떡상 가즈아 🚀") > 0.3
    assert score_financial_text("SK하이닉스 어닝쇼크 급락 손절 리스크") < -0.3


def test_negation_flips_polarity():
    pos = score_financial_text("騰訊 買入 利好")
    neg = score_financial_text("騰訊 唔買入 唔利好")
    assert pos > 0
    assert neg < pos


def test_engagement_and_credibility_weights_monotonic():
    low = SocialPost(
        post_id="1",
        ticker="0700.HK",
        exchange="HKEX",
        source="lihkg",
        actor_id="a",
        published_at_utc=datetime.now(timezone.utc),
        text="test",
        author_followers=5,
        likes=1,
        reposts=0,
        views=10,
    )
    high = SocialPost(
        post_id="2",
        ticker="0700.HK",
        exchange="HKEX",
        source="telegram",
        actor_id="a",
        published_at_utc=datetime.now(timezone.utc),
        text="test",
        author_followers=25000,
        likes=120,
        reposts=40,
        views=8000,
    )
    ew_lo, cw_lo = compute_post_weights(low)
    ew_hi, cw_hi = compute_post_weights(high)
    assert ew_hi > ew_lo
    assert cw_hi > cw_lo
