# Submission Email Draft

**To:** gilad@crowdwisdomtrading.com  
**Subject:** Intern Assessment Submission — HengSeng (HKEX) & KRX Sentiment Price Prediction Agent

Hi Gilad,

Please find my submission for the AI Agents Developer Intern assessment (**HengSeng & KRX Multi-Source Social & News Sentiment `n+1` Price Prediction Agent**).

### 1. Repository Link
- **GitHub / GitLab Repository:** https://github.com/Kjabi/hengseng-krx-sentiment-agent
- **Technical & Evaluation Report:** https://github.com/Kjabi/hengseng-krx-sentiment-agent/blob/main/PROJECT_REPORT.md

### 2. API Tokens & Apify Actor IDs for Reproduction
*(Replace placeholders with your active tokens before sending, or attach via secure `.env`)*
- **Apify API Token (`APIFY_API_TOKEN`):** `<INSERT_YOUR_APIFY_TOKEN>`
- **Exa.com API Key (`EXA_API_KEY`):** `<INSERT_YOUR_EXA_KEY>`

#### Apify Actor IDs Used
- **HKEX (Hang Seng):**
  - **LIHKG Finance Forum:** `claude_code_reviewer/lihkg-scraper`
  - **AAStocks News & Comments:** `claude_code_reviewer/aastocks-scraper-en`
  - **Telegram HK Trading Channels:** `tri_angle/telegram-scraper`
  - **HTML Fallback:** `apify/cheerio-scraper`
- **KRX (Korea Exchange):**
  - **Naver Finance Discussion Boards (종목토론실):** `parseforge/naver-finance-scraper`
  - **Daum Finance Forums / Search:** `rainminer/daum-search-scraper`
  - **Telegram KRX Channels:** `tri_angle/telegram-scraper`
  - **HTML Fallback:** `apify/cheerio-scraper`
- **News Sentiment:**
  - **Exa.com:** `exa-py` (`exa.search_and_contents` over 10-day UTC window)

### 3. Highlights of What Was Built
- **10 Assets across 2 Exchanges:** `0700.HK`, `9988.HK`, `3690.HK`, `1299.HK`, `0005.HK` (HKEX) and `005930.KS`, `000660.KS`, `035420.KS`, `005380.KS`, `051910.KS` (KRX).
- **Multilingual Financial NLP:** Extended VADER + Hong Kong Traditional Chinese/Cantonese lexicon + Korean Hangul lexicon with engagement & author credibility weighting.
- **Creative Alpha Features:** Crowd-vs-News Divergence, Cross-Source Consensus, Abnormal Mention Velocity Z-Score, and multi-method Support/Resistance (`S1/S2`, `R1/R2`, `Pivot`, `VWAP`).
- **Rigorous Out-of-Sample Validation:** Strictly causal UTC bar alignment (`searchsorted`) + expanding-window walk-forward ensemble (`Ridge` + `HistGradientBoostingRegressor`) benchmarked against Random Walk and net-of-10bps strategy Sharpe.
- **Visual Report:** Self-contained HTML report (`outputs/sentiment_report.html`) ranking tickers per exchange by 10-day social mentions and sentiment score.

Best regards,  
`<YOUR_NAME>`
