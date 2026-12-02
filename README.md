<div align="center">

# 📰 Financial News NLP & Sentiment Analysis

### The **News Room** module of the *AI Financial Risk & Investment Copilot*

*"What is recent financial news saying about this company?"*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FinBERT](https://img.shields.io/badge/Model-FinBERT-orange)
![Transformers](https://img.shields.io/badge/🤗-Transformers-FFD21E)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-10%20passing-brightgreen)
![Status](https://img.shields.io/badge/status-MVP-blue)

</div>

---

## 📌 Table of Contents
1. [Overview](#-overview)
2. [Features](#-features)
3. [How It Works](#-how-it-works)
4. [Project Structure](#-project-structure)
5. [Quick Start (IntelliJ / Windows)](#-quick-start-intellij--windows)
6. [Usage](#-usage)
7. [REST API](#-rest-api)
8. [Output Format (Integration Contract)](#-output-format-integration-contract)
9. [How the Scores Are Calculated](#-how-the-scores-are-calculated)
10. [Evaluation](#-evaluation)
11. [Using Your Own / Real News](#-using-your-own--real-news)
12. [Integration With Other Modules](#-integration-with-other-modules)
13. [Tech Stack](#-tech-stack)
14. [Limitations](#-limitations)
15. [Roadmap](#-roadmap)
16. [Troubleshooting](#-troubleshooting)
17. [References & Credits](#-references--credits)

---

## 🔎 Overview

Financial news moves markets, but nobody can read hundreds of headlines per company. This module reads
financial news, understands its tone with **FinBERT** (a BERT model pre-trained on financial text), detects
the type of event being reported, and condenses everything into **one company-level sentiment and news-risk
signal** that the rest of the Copilot can use.

It is **Module 3 of 5** in the *AI Financial Risk & Investment Copilot* capstone:

| # | Module | Role |
|---|--------|------|
| 1 | 📈 Stock Prediction | Time-series forecasting (LSTM/GRU) |
| 2 | ⚠️ Risk Prediction + XAI | Random Forest / XGBoost + SHAP |
| **3** | **📰 Financial News NLP** | **← this repository** |
| 4 | 📚 RAG + LLM Copilot | Document Q&A and explanations |
| 5 | 💻 Full Stack + Integration | Web app, database, portfolio |

> **Design principle:** the LLM never calculates risk. This module produces the numbers with a deterministic
> pipeline and a pre-trained model; the LLM layer only *explains* them.

---

## ✨ Features

| | Feature | Details |
|---|---|---|
| 🧹 | **Text cleaning** | Removes HTML, URLs and boilerplate, normalises whitespace, drops duplicates |
| 🏷️ | **Company matching** | Detects the company in a headline from aliases (or uses a supplied ticker) |
| 🤖 | **FinBERT sentiment** | `ProsusAI/finbert` → positive / neutral / negative + probabilities + signed score (−1…+1) |
| 🛟 | **Offline fallback** | Transparent lexicon baseline when FinBERT is unavailable; also used as the comparison baseline |
| 🗂️ | **Event classification** | 11 event types (earnings, M&A, legal, fraud, debt, dividend…) with severity 1–5 |
| 📊 | **Company aggregation** | Recency- and confidence-weighted sentiment + 0–100 **news-risk score** |
| 📈 | **Daily trend** | Daily average sentiment per company, ready for dashboard charts |
| 🌐 | **REST API** | FastAPI service with interactive Swagger docs |
| 🧪 | **Evaluation** | Accuracy, macro precision / recall / F1, confusion matrix, FinBERT vs baseline |
| ✅ | **Tests** | 10 automated tests that run fully offline |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A[📰 News<br/>CSV / yfinance / NewsAPI] --> B[🧹 Clean &<br/>match company]
    B --> C[🤖 FinBERT<br/>sentiment]
    B --> D[🗂️ Event<br/>classifier]
    C --> E[📊 Aggregate per company<br/>recency + confidence weighted]
    D --> E
    E --> F[(JSON output)]
    F --> G[🌐 FastAPI]
    G --> H[💻 Dashboard<br/>Member 5]
    G --> I[📚 LLM explanations<br/>Member 4]
    G --> J[⚠️ Risk model feature<br/>Member 2]
```

1. **Ingest** headlines (with optional date, summary, ticker).
2. **Clean** the text and match each article to a company.
3. **Score** each article with FinBERT → label, probabilities, signed score, confidence.
4. **Classify** the event type and severity with transparent rules.
5. **Aggregate** the articles of each company into a single signal with a time-decay weighting.
6. **Serve** the result as JSON through the API or save it to `outputs/`.

---

## 📁 Project Structure

```text
news-sentiment-module/
├── README.md
├── requirements.txt              # core dependencies (offline mode works with just this)
├── requirements-finbert.txt      # adds transformers + torch for FinBERT
├── pyproject.toml                # pytest configuration
├── .gitignore
├── .run/                         # IntelliJ run configurations
├── data/
│   ├── sample_news.csv           # 45 illustrative headlines, 10 companies (NOT real news)
│   └── sample_labeled.csv        # 36 labeled sentences – smoke test only
├── src/news_nlp/
│   ├── config.py                 # company list, model name, aggregation settings
│   ├── preprocessing.py          # cleaning + company matching
│   ├── sentiment.py              # FinBERTAnalyzer, LexiconAnalyzer, get_analyzer()
│   ├── events.py                 # rule-based event type + severity
│   ├── aggregate.py              # company-level sentiment & news-risk score
│   ├── pipeline.py               # end-to-end pipeline + output contract
│   ├── evaluate.py               # metrics
│   ├── data_sources.py          # CSV, Financial PhraseBank, yfinance, NewsAPI loaders
│   ├── schemas.py                # API request models
│   └── api.py                    # FastAPI application
├── scripts/
│   ├── run_pipeline.py           # score news → outputs/
│   ├── run_evaluation.py         # compare models on labeled data
│   └── run_api.py                # start the REST API
└── tests/
    └── test_module.py            # 10 tests
```

---

## 🚀 Quick Start (IntelliJ / Windows)

**Requirements:** Python 3.10+, ~2 GB free disk (PyTorch + model), internet for the first FinBERT download (~440 MB).
IntelliJ IDEA needs the **Python plugin** (PyCharm works the same).

**1. Get the code**
```bash
git clone https://github.com/sansa135/news-sentiment-module.git
cd news-sentiment-module
```

**2. Open in IntelliJ** → *File → Open* → select this folder → *Trust Project*.

**3. Create a virtual environment** → *File → Project Structure → Project → SDK → Add SDK → Python SDK → Virtualenv Environment → New*.

**4. Mark folders** → right-click `src` → *Mark Directory as → Sources Root*; `tests` → *Test Sources Root*.

**5. Install the packages** (IntelliJ Terminal, prompt should start with `(.venv)`):
```bash
python -m pip install -r requirements.txt            # core (enough for offline mode)
python -m pip install -r requirements-finbert.txt    # FinBERT (transformers + torch, large)
```

**6. Run it**
```bash
python scripts/run_pipeline.py --backend finbert
```
Expected first line: `Model: finbert | articles scored: 45 | companies: 10`, followed by a table of companies.

> The first FinBERT run downloads the model and may take several minutes. Later runs use the local cache.

---

## 🧭 Usage

| Task | Command | Result |
|---|---|---|
| Score the sample news | `python scripts/run_pipeline.py` | Table in the console + `outputs/company_sentiment.json` and `outputs/article_sentiment.csv` |
| Force a backend | `python scripts/run_pipeline.py --backend finbert` (or `lexicon`, `auto`) | `auto` = FinBERT if it loads, otherwise the lexicon fallback |
| Use your own news | `python scripts/run_pipeline.py --csv path/to/news.csv` | Same outputs for your data |
| Evaluate models | `python scripts/run_evaluation.py --backends lexicon finbert` | Metrics printed + `outputs/evaluation.json` |
| Start the API | `python scripts/run_api.py` | Swagger docs at http://127.0.0.1:8001/docs |
| Run the tests | `python -m pytest` | 10 tests |

In IntelliJ you can also right-click any script in `scripts/` → **Run**, or use the ready-made run configurations
(**1 Run Pipeline**, **2 Run Evaluation**, **3 Start API**).

**Use it from Python**
```python
from news_nlp.data_sources import load_csv
from news_nlp.pipeline import run_pipeline
from news_nlp.sentiment import get_analyzer

articles, companies = run_pipeline(load_csv(), get_analyzer("finbert"))
print(companies[0]["ticker"], companies[0]["sentiment_score"], companies[0]["news_risk_score"])
```

---

## 🌐 REST API

Start with `python scripts/run_api.py`, then open **http://127.0.0.1:8001/docs**.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, active model, number of articles loaded |
| `GET` | `/companies` | Configured company universe |
| `GET` | `/company/{ticker}/sentiment` | **Company-level sentiment & news-risk signal** |
| `GET` | `/company/{ticker}/articles?limit=20` | Latest scored articles for a company |
| `POST` | `/sentiment/text` | Score raw texts: `{"texts": ["..."]}` |
| `POST` | `/analyze` | Send your own articles, get article- and company-level results |

Environment variables: `NEWS_BACKEND` (`auto` \| `finbert` \| `lexicon`) and `NEWS_CSV` (path to a news CSV).

**Example**
```bash
curl http://127.0.0.1:8001/company/TCS/sentiment
```
```bash
curl -X POST http://127.0.0.1:8001/sentiment/text \
     -H "Content-Type: application/json" \
     -d '{"texts": ["Shares plunge after fraud probe"]}'
```

---

## 📦 Output Format (Integration Contract)

`GET /company/TCS/sentiment` returns (values are illustrative):

```jsonc
{
  "module": "financial_news_sentiment",
  "ticker": "TCS",
  "company_name": "Tata Consultancy Services",
  "sector": "IT",
  "model": "finbert",
  "article_count": 6,
  "sentiment_score": 0.139,          // -1 (very negative) … +1 (very positive)
  "sentiment_label": "neutral",      // positive | neutral | negative
  "positive_share": 0.42,
  "neutral_share": 0.31,
  "negative_share": 0.27,
  "news_risk_score": 35.0,           // 0–100, higher = riskier news flow
  "news_risk_category": "Medium",    // Low (<33) | Medium (<60) | High
  "data_confidence": 0.6,            // grows with the number of articles
  "event_counts": { "earnings": 2, "layoffs": 1 },
  "top_events": [
    { "date": "2026-10-03", "headline": "...", "label": "negative",
      "score": -0.81, "event_type": "operations_layoffs", "severity": 3 }
  ],
  "daily_trend": [ { "date": "2026-10-01", "sentiment": 0.4, "articles": 2 } ],
  "window_start": "2026-09-22",
  "window_end": "2026-10-03",
  "generated_at": "2026-12-02T11:30:00+00:00"
}
```

---

## 🧮 How the Scores Are Calculated

**Article sentiment score** = `P(positive) − P(negative)` from FinBERT, giving a value between −1 and +1.

**Weighting** – each article gets a weight of `0.5^(age_in_days / 7) × model_confidence`, so a week-old article counts half as much, and uncertain predictions count less.

**Company sentiment score** = weighted mean of the article scores. It is labelled *positive* above +0.15, *negative* below −0.15, otherwise *neutral*.

**News-risk score (0–100)**

```text
risk = 100 × ( 0.40 × negative_share
             + 0.35 × severity_weighted_negative_share
             + 0.25 × (0.5 − sentiment_score / 2) )
```

| Score | Category |
|---|---|
| < 33 | 🟢 Low |
| 33 – 60 | 🟡 Medium |
| ≥ 60 | 🔴 High |

**Event classification** – regular-expression rules map text to an event type with a base severity:

| Event type | Severity | Event type | Severity |
|---|---|---|---|
| fraud_governance | 5 | earnings | 3 |
| m&a | 4 | guidance | 3 |
| legal_regulatory | 4 | operations_layoffs | 3 |
| debt_credit | 4 | analyst_rating | 2 |
| dividend_buyback | 2 | product_contract | 2 |
| macro_sector | 2 | other | 1 |

> The weights above are a transparent heuristic, not learned parameters. Tune and justify them (for example, by
> correlating the score with later price volatility) before presenting them as validated.

---

## 📏 Evaluation

Metrics reported: **accuracy, macro precision, macro recall, macro F1, confusion matrix** – for FinBERT versus the lexicon baseline.

```bash
python scripts/run_evaluation.py --backends lexicon finbert
```

⚠️ `data/sample_labeled.csv` is a tiny smoke-test set written for this project. **Do not report its scores.**
For real results, download **Financial PhraseBank** (Kaggle: *Sentiment Analysis for Financial News*, file `all-data.csv`), put it in `data/`, and run:

```bash
python scripts/run_evaluation.py --labeled data/all-data.csv --backends lexicon finbert
```

| Model | Dataset | Accuracy | Macro-F1 |
|---|---|---|---|
| Lexicon baseline | Financial PhraseBank | _fill in after running_ | _fill in_ |
| FinBERT (pre-trained) | Financial PhraseBank | _fill in after running_ | _fill in_ |

---

## 📰 Using Your Own / Real News

`data/sample_news.csv` holds **45 illustrative headlines written for demonstration – they are not real news.**

**CSV format** (only `headline` is required):

| Column | Required | Example |
|---|---|---|
| `headline` | ✅ | `TCS wins multi-year deal from European bank` |
| `date` | optional | `2026-09-22` |
| `company` | optional | `TCS` (auto-detected from the text if missing) |
| `summary` | optional | Article summary or first paragraph |

**Live sources** (see `src/news_nlp/data_sources.py`):
```python
from news_nlp.data_sources import fetch_yfinance_news, fetch_newsapi
df = fetch_yfinance_news("TCS.NS", "TCS")         # pip install yfinance
df = fetch_newsapi("Tata Consultancy Services", "TCS")   # set NEWSAPI_KEY
```
Check each source's licence and terms of use for your report.

**Change the companies** – edit `COMPANIES` in `src/news_nlp/config.py` (ticker, name, sector, aliases).

---

## 🔗 Integration With Other Modules

| Module | What it uses from here |
|---|---|
| 💻 **Member 5 – Full stack** | Calls `/company/{ticker}/sentiment`; plots `daily_trend`; shows `top_events` and the risk badge |
| 📚 **Member 4 – RAG + LLM** | Feeds `sentiment_score`, `news_risk_category` and `top_events` into the explanation prompt (“Why is this stock risky?”) |
| ⚠️ **Member 2 – Risk model** | Can use `news_risk_score` or `sentiment_score` as an extra input feature |
| 📈 **Member 1 – Forecasting** | Can use daily sentiment as an additional time-series feature |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| NLP model | FinBERT (`ProsusAI/finbert`) via 🤗 Transformers + PyTorch |
| Data | pandas, NumPy |
| Metrics | scikit-learn |
| API | FastAPI, Uvicorn, Pydantic |
| Testing | pytest, httpx |
| IDE | IntelliJ IDEA / PyCharm |

---

## ⚠️ Limitations

- Headline sentiment is **not** a price prediction; this is an analysis aid, not financial advice.
- FinBERT was trained on English financial text (Financial PhraseBank), not specifically on Indian-market news – expect some domain shift.
- The event classifier is keyword-based: precise on obvious cases, but misses subtle or novel phrasing.
- Company matching by alias can be wrong when a headline mentions several companies; supply `company` when your source provides it.
- With few articles, `data_confidence` is low and the score should be read with caution.
- The risk-score weights are a heuristic, not learned.

---

## 🗺️ Roadmap

- [x] Cleaning, company matching, FinBERT sentiment, offline fallback
- [x] Rule-based event classification with severity
- [x] Company-level aggregation and news-risk score
- [x] REST API, evaluation scripts, tests
- [ ] Evaluate on the full Financial PhraseBank and report results
- [ ] Connect a real news source for the final company list
- [ ] Fine-tune FinBERT on labeled Indian-market headlines (optional)
- [ ] Replace rule-based events with a trained classifier (optional)
- [ ] Add news-volume spikes as a risk feature
- [ ] Docker image and deployment

---

## 🩺 Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open requirements file` | Your terminal is in the wrong folder. `cd` into the folder that contains `requirements.txt` |
| pip prints its help page | The command is malformed. Use exactly `python -m pip install -r requirements.txt` |
| Output says `Model: lexicon` | FinBERT did not load. Run `python -m pip install -r requirements-finbert.txt` and check the message printed above the table |
| Hugging Face symlink warning on Windows | Harmless. Hide it with the environment variable `HF_HUB_DISABLE_SYMLINKS_WARNING=1` |
| "Unauthenticated requests to the HF Hub" | Harmless; only affects download speed. Optionally set `HF_TOKEN` |
| `ModuleNotFoundError: news_nlp` | Mark `src` as *Sources Root* in IntelliJ, or run scripts from the `scripts/` folder |
| Slow first run | The ~440 MB model is downloading once; it is cached afterwards |

---

## 📚 References & Credits

- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* (Financial PhraseBank)
- Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.*
- Model: [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) on Hugging Face

**Project:** AI Financial Risk & Investment Copilot (Capstone) · **Module:** Financial News NLP / Sentiment Analysis
**Author:** Sanskruti Wasalwar · **Team / Supervisor:** _add names here_

> ⚖️ *Educational and research project. Not financial advice; no guarantee of predictive accuracy.*
