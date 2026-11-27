# HengSeng (HKEX) & KRX Multi-Source Social & News Sentiment Price Prediction Agent

A Python sentiment-driven quantitative prediction pipeline that ingests multi-source social sentiment via **Apify**, financial news via **Exa.com**, and market OHLCV data via **yfinance**, aligns all signals strictly in **UTC** without future leakage, extracts creative alpha & technical indicators, and predicts `n+1` asset prices using **rigorous expanding-window walk-forward out-of-sample validation**.

---

## Tracked Universe & Multi-Source Coverage (Min. 2 Social Sources / Exchange)

### HKEX (Hang Seng Index Blue Chips)
- **Tickers**: `0700.HK` (Tencent), `9988.HK` (Alibaba), `3690.HK` (Meituan), `1299.HK` (AIA Group), `0005.HK` (HSBC)
- **Social Sources (Apify)**:
  1. **LIHKG (連登財經台)**: `claude_code_reviewer/lihkg-scraper` (with `apify/cheerio-scraper` fallback)
  2. **AAStocks / ETNet**: `claude_code_reviewer/aastocks-scraper-en`
  3. **Telegram HK Equity Channels**: `tri_angle/telegram-scraper`
- **News Source**: **Exa.com** (`exa-py` `search_and_contents`)

### KRX (Korea Exchange KOSPI Leaders)
- **Tickers**: `005930.KS` (Samsung Electronics), `000660.KS` (SK Hynix), `035420.KS` (NAVER), `005380.KS` (Hyundai Motor), `051910.KS` (LG Chem)
- **Social Sources (Apify)**:
  1. **Naver Finance Stock Discussion Boards (종목토론실)**: `parseforge/naver-finance-scraper` (with `apify/cheerio-scraper` fallback)
  2. **Daum Finance Forums**: `rainminer/daum-search-scraper`
  3. **Telegram KRX Channels**: `tri_angle/telegram-scraper`
- **News Source**: **Exa.com** (`exa-py` `search_and_contents`)

---

## Creative Alpha Signals & Architecture

1. **Multilingual Financial NLP (`src/hs_sentiment/features/sentiment_nlp.py`)**:
   - Combines extended **VADER** (English financial lexicon) with curated **HK Cantonese / Traditional Chinese** (`爆升`, `掃貨`, `北水流入`, `插水`, `止蝕`, `跌穿`) and **Korean Hangul** (`떡상`, `순매수`, `호재`, `떡락`, `손절`, `어닝쇼크`) lexicons, including local negation flipping and emoji polarity.
2. **Engagement & Author Credibility Weighting (`EW_Sentiment`)**:
   - Weights each post by $(1 + \ln(1 + \text{likes} + 2\cdot\text{reposts} + 0.05\cdot\text{views})) \times (1 + 0.35\ln(1 + \text{followers}))$.
3. **Crowd-News Divergence (`crowd_news_divergence`)**:
   - Measures the spread between retail social sentiment (LIHKG / Naver) and institutional Exa news sentiment to capture contrarian euphoria or capitulation regimes.
4. **Cross-Source Consensus & Mention Surge Z-Score**:
   - Tracks cross-platform agreement and abnormal 24-bar post volume spikes.
5. **Multi-Method Support & Resistance (`src/hs_sentiment/features/support_resistance.py`)**:
   - Synthesizes 5-bar Swing Fractals, Classic Floor Pivots, and Rolling VWAP into `S2 < S1 < Spot < R1 < R2`.
6. **Leakage-Free UTC Alignment & Walk-Forward Validation (`src/hs_sentiment/modeling/walk_forward.py`)**:
   - Aligns every post/article timestamp to the earliest bar $\ge t_{\text{pub}}$ (`searchsorted(..., side="left")`).
   - Evaluates an ensemble of **RobustScaler + Ridge Regression** and **HistGradientBoostingRegressor** via expanding-window walk-forward validation against a Random Walk baseline (`MAE`, `RMSE`, `MAPE`, `RMSE Skill`, `Directional Accuracy`, and net-of-10bps `Sharpe Ratio`).
7. **Volatility-Targeted Fractional Kelly Sizing (`src/hs_sentiment/modeling/position_sizing.py`)**:
   - Outputs `LONG` / `SHORT` / `FLAT` positions gated by proximity to Support/Resistance and scaled by ATR volatility.

---

## Quickstart

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Configure API Tokens (for Live Apify + Exa Mode)
```bash
cp .env.example .env
# Edit .env with your APIFY_API_TOKEN and EXA_API_KEY
```

### 3. Run Pipeline
```bash
# Auto mode: uses live Apify + Exa if tokens are set in .env, otherwise runs hybrid (live yfinance OHLCV + news + causal benchmark social feed)
python -m hs_sentiment.cli --mode auto --lookback-days 10 --price-period 60d --interval 1h --output-dir outputs

# Force strict live Apify + Exa scraping:
python -m hs_sentiment.cli --mode live --lookback-days 10
```

### 4. Run Tests
```bash
pytest -v
```

---

## Generated Outputs
- `outputs/sentiment_report.html` — Self-contained dark-mode visual HTML dashboard (sorted by 10d social mentions & sentiment per exchange, with embedded charts & OOS validation metrics).
- `outputs/report_summary.json` — Structured JSON of all 10 ticker reports.
- `outputs/predictions_ranked.csv` — Ranked CSV table for HKEX and KRX.
- `outputs/charts/*.png` — Standalone high-resolution analytics figures (`exchange_leaderboard.png`, `sentiment_news_divergence.png`, `oos_backtest_validation.png`, `support_resistance_n1.png`).
