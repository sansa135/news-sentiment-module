# Financial News NLP / Sentiment Analysis — Member 3 module
*AI Financial Risk & Investment Copilot — "News Room"*

**Question this module answers:** *"What is recent financial news saying about this company?"*

Input: financial news headlines/articles → Output (per company): sentiment label + score, news-risk score,
event types/severity, top impactful headlines, daily trend. Served as JSON over a small FastAPI service so
Member 5 (backend/dashboard) and Member 4 (LLM explanations) can consume it.

## What's inside

| Piece | File | Notes |
|---|---|---|
| Cleaning + company matching | `src/news_nlp/preprocessing.py` | HTML/URL strip, dedupe, ticker detection from headline |
| Sentiment (FinBERT) | `src/news_nlp/sentiment.py` | `ProsusAI/finbert`, pre-trained, no training needed |
| Offline baseline | same file, `LexiconAnalyzer` | Fallback when FinBERT can't load; also the baseline to compare against |
| Event classification | `src/news_nlp/events.py` | Rule-based: earnings, guidance, M&A, legal, fraud, debt, dividend… + severity 1–5 |
| Company aggregation | `src/news_nlp/aggregate.py` | Recency (7-day half-life) + confidence weighted → `sentiment_score`, `news_risk_score` (0–100) |
| Evaluation | `src/news_nlp/evaluate.py` | Accuracy, macro P/R/F1, confusion matrix (as the brief requires) |
| REST API | `src/news_nlp/api.py` | `/company/{ticker}/sentiment`, `/analyze`, `/sentiment/text`, `/health` |
| Tests | `tests/test_module.py` | 10 tests, run offline |

## Run it in IntelliJ

1. **Prerequisite:** Python 3.10+ and the **Python plugin** (IntelliJ IDEA: *Settings → Plugins → Python*; on IntelliJ IDEA Community the plugin is "Python Community Edition"). PyCharm works identically.
2. Unzip, then **File → Open →** the `news-sentiment-module` folder.
3. **File → Project Structure → SDKs / Project → Add Python SDK → Virtualenv Environment → New**, base interpreter Python 3.10+.
4. Mark `src` as *Sources Root* (right-click `src` → *Mark Directory as → Sources Root*). Mark `tests` as *Test Sources Root*.
5. Open the IntelliJ **Terminal** (venv is auto-activated) and install:
   ```bash
   pip install -r requirements.txt            # enough for offline lexicon mode
   pip install -r requirements-finbert.txt    # adds transformers + torch for FinBERT (needed for real results)
   ```
6. Run (green ▶ next to the run configurations **1 Run Pipeline / 2 Run Evaluation / 3 Start API** at top-right — they're in `.run/`; if IntelliJ doesn't pick them up, just right-click the script in `scripts/` → *Run*):
   - `scripts/run_pipeline.py` — scores `data/sample_news.csv`, prints a company table, writes `outputs/company_sentiment.json` + `outputs/article_sentiment.csv`
   - `scripts/run_evaluation.py` — metrics for lexicon vs FinBERT
   - `scripts/run_api.py` — then open <http://127.0.0.1:8001/docs> (interactive Swagger UI)
   - Tests: right-click `tests` → *Run pytest* (or `python -m pytest` in the terminal)

First FinBERT run downloads the model (~440 MB) from Hugging Face, so it needs internet once; afterwards it is cached.
Backend selection: `--backend auto|finbert|lexicon` for scripts, or env var `NEWS_BACKEND` for the API
(`auto` = FinBERT if it loads, otherwise the lexicon fallback with a printed notice).
Check which one ran: the `model` field in the output / `/health`.

## Proper evaluation (do this before Review 1 numbers go on a slide)

`data/sample_labeled.csv` is a **36-sentence smoke-test set written for this project** — don't report its scores.
Download **Financial PhraseBank** (Kaggle: "Sentiment Analysis for Financial News", file `all-data.csv`, ~4,800 sentences) into `data/`, then:
```bash
python scripts/run_evaluation.py --labeled data/all-data.csv --backends lexicon finbert
```
Report FinBERT vs the baseline in your table. (Note Financial PhraseBank is Finnish-company news; mention domain shift to Indian companies as a limitation.)

## Using your own / real news

`data/sample_news.csv` contains **45 illustrative headlines I wrote** for 10 Indian companies, to demo the pipeline. They are
**not real news**. Replace with real data:
- CSV with columns `headline` (required), `date`, `company` (ticker), `summary` — `python scripts/run_pipeline.py --csv my_news.csv`
- Live: `python scripts/fetch_news.py` (writes `data/real_news.csv`), or call `data_sources.fetch_yfinance_news("TCS.NS", "TCS")` / `fetch_newsapi(...)` directly (free NewsAPI key in env `NEWSAPI_KEY`). Check each source's licence/terms for the report.
- Edit the company list in `src/news_nlp/config.py` to match the team's final 10–15 companies.

## Output contract (hand this to Members 4 & 5)

`GET /company/TCS/sentiment`
```json
{
  "module": "financial_news_sentiment",
  "ticker": "TCS", "company_name": "Tata Consultancy Services", "sector": "IT",
  "model": "finbert",
  "article_count": 6,
  "sentiment_score": 0.139,        // -1 (very negative) .. +1 (very positive)
  "sentiment_label": "neutral",    // positive | neutral | negative
  "positive_share": 0.0, "neutral_share": 0.0, "negative_share": 0.0,
  "news_risk_score": 35.0,         // 0..100, higher = riskier news flow
  "news_risk_category": "Medium",  // Low <33 | Medium <60 | High
  "data_confidence": 0.6,          // grows with number of articles
  "event_counts": {"earnings": 1, "...": 0},
  "top_events": [{"date": "...", "headline": "...", "label": "...", "score": 0.0, "event_type": "...", "severity": 3}],
  "daily_trend": [{"date": "2026-10-01", "sentiment": 0.4, "articles": 2}],
  "window_start": "...", "window_end": "...", "generated_at": "..."
}
```
(Values above are placeholders — see `outputs/company_sentiment.json` after a run for real ones.)
Per Design Principle 10 in the brief: the LLM only *explains* these numbers (e.g. cite `top_events`); it never computes them.
`news_risk_score` can also be offered to Member 2 as an extra feature for the risk model.

## How `news_risk_score` is computed
`100 × (0.40·negative_share + 0.35·severity-weighted negative share + 0.25·(0.5 − sentiment_score/2))`, with weights
= recency decay × model confidence. The weights are a transparent heuristic — justify/tune them in the report
(e.g. correlate with subsequent volatility from Member 1's data) rather than presenting them as learned.

## Limitations to mention
- Headline-level sentiment ≠ price impact; FinBERT is trained on English financial text (Financial PhraseBank), not Indian-market news specifically.
- Event classifier is keyword-based (high precision on obvious cases, misses subtle ones); fine-tuning FinBERT / a dedicated event classifier is the optional extension.
- Ticker matching by alias can mis-assign headlines mentioning several companies; supply `company` explicitly when your source provides it.
- Few articles ⇒ low `data_confidence`; treat the score accordingly.

## Optional next steps (advanced version in the brief)
Fine-tune FinBERT on labeled Indian-market headlines; replace rule-based events with a trained classifier;
compare FinBERT vs a generic BERT/lexicon; add news-volume spikes as a risk feature.
