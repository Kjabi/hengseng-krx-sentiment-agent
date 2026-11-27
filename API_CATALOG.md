# Collected API Catalog — HengSeng (HKEX) & KRX Sentiment Agent

This catalog documents every API, endpoint, authentication mechanism, token portal, and Apify Actor ID collected from official documentation and verified against live endpoints.

---

## 1. Token-Gated APIs (Core Stack)

| Service | Env Var | Token Portal | Endpoint & Auth Header | Python SDK / Client |
|---|---|---|---|---|
| **Apify** | `APIFY_API_TOKEN` | https://console.apify.com/account/integrations | `POST https://api.apify.com/v2/actors/{actorId}/run-sync-get-dataset-items?token=...` | `apify-client` (`ApifyClient`) |
| **Exa.com** | `EXA_API_KEY` | https://dashboard.exa.ai/api-keys | `POST https://api.exa.ai/search` (`x-api-key: <EXA_API_KEY>`) | `exa-py` (`Exa.search_and_contents`) |
| **Tavily** | `TAVILY_API_KEY` | https://app.tavily.com/home | `POST https://api.tavily.com/search` (`Authorization: Bearer tvly-...`) | `requests` (`TavilyNewsIngestor`) |

---

## 2. Verified Apify Store Actor IDs

### HKEX (Hang Seng)
| Source | Actor ID | Store URL | Notes |
|---|---|---|---|
| **LIHKG** | `claude_code_reviewer/lihkg-scraper` | https://apify.com/claude_code_reviewer/lihkg-scraper | Category 15 (Finance), thread search + replies + reactions |
| **AAStocks** | `claude_code_reviewer/aastocks-scraper-en` | https://apify.com/claude_code_reviewer/aastocks-scraper-en | HK quotes, financial news, and commentary |
| **Telegram** | `tri_angle/telegram-scraper` | https://apify.com/tri_angle/telegram-scraper | Public channel posts, views, forwards, subscriber counts |
| **Fallback** | `apify/cheerio-scraper` / `apify/web-scraper` | https://apify.com/apify/cheerio-scraper | Custom HTML / JS extraction for ETNet, Futu/Moomoo |

### KRX (Korea Exchange)
| Source | Actor ID | Store URL | Notes |
|---|---|---|---|
| **Naver Finance (종목토론실)** | `parseforge/naver-finance-scraper` | https://apify.com/parseforge/naver-finance-scraper | KOSPI/KOSDAQ discussion boards, price, analyst targets |
| **Daum Search / Forums** | `rainminer/daum-search-scraper` | https://apify.com/rainminer/daum-search-scraper | Daum web, blog, and discussion snippets |
| **Daum News** | `autoflowlab/daum-news-scraper` | https://apify.com/autoflowlab/daum-news-scraper | Full-body Korean financial news from `news.daum.net` |
| **Telegram** | `tri_angle/telegram-scraper` | https://apify.com/tri_angle/telegram-scraper | Korean equity Telegram channels |

---

## 3. Free / No-Key Public Internet Endpoints (Live Verified HTTP 200)

Tested directly in Python from this workspace without API tokens:

| Source | Endpoint | Format | Verified Status | Purpose |
|---|---|---|---|---|
| **Yahoo Finance Chart** | `https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=60d&interval=1h` | JSON | `200 OK` | Hourly & daily OHLCV bars for `.HK` & `.KS` |
| **Yahoo Finance Search News** | `https://query1.finance.yahoo.com/v1/finance/search?q={ticker}&newsCount=15` | JSON | `200 OK` | Live ticker-linked financial news |
| **Google News RSS (HK & KR)** | `https://news.google.com/rss/search?q={query}&hl={hl}&gl={gl}&ceid={ceid}` | RSS XML | `200 OK` | Live English, Traditional Chinese, and Korean news (`21` HKEX / `100` KRX items observed) |
| **AAStocks Stock News** | `https://www.aastocks.com/en/stocks/analysis/stock-aafn/{local_code}/0/all/1` | HTML | `200 OK` | Live HKEX stock headlines (`30` headlines observed) |
| **ETNet Quote** | `https://www.etnet.com.hk/www/tc/stocks/realtime/quote.php?code={local_code}` | HTML | `200 OK` | Live HKEX quote page |
| **Telegram Public Web** | `https://t.me/s/{channel}` | HTML | `200 OK` | Public Telegram channel web mirror |

> **Note on Gated Endpoints:** Direct unauthenticated requests to `lihkg.com/api_v2/...` and `finance.daum.net/api/...` return `403` (anti-bot/access restriction) and therefore require Apify (`APIFY_API_TOKEN`) rather than direct HTTP calls.
