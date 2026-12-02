"""End-to-end pipeline: raw news -> clean -> sentiment -> events -> company-level signal (JSON-ready)."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from .aggregate import aggregate_company, daily_trend
from .config import COMPANIES
from .events import classify_event
from .preprocessing import prepare_news
from .sentiment import SentimentAnalyzer, get_analyzer


def score_articles(df: pd.DataFrame, analyzer: SentimentAnalyzer | None = None) -> pd.DataFrame:
    """Prepare + score raw news. Returns article-level dataframe."""
    analyzer = analyzer or get_analyzer("auto")
    df = prepare_news(df)
    if df.empty:
        return df.assign(label=[], score=[], confidence=[], event_type=[], severity=[])
    preds = analyzer.predict(df["text"].tolist())
    df["label"] = [p["label"] for p in preds]
    df["score"] = [p["score"] for p in preds]
    df["confidence"] = [p["confidence"] for p in preds]
    df["p_negative"] = [p["probs"]["negative"] for p in preds]
    df["p_neutral"] = [p["probs"]["neutral"] for p in preds]
    df["p_positive"] = [p["probs"]["positive"] for p in preds]
    ev = df["text"].map(classify_event)
    df["event_type"] = ev.map(lambda e: e["event_type"])
    df["severity"] = ev.map(lambda e: e["severity"])
    df["model"] = analyzer.name
    return df


def build_company_output(articles: pd.DataFrame, ticker: str, as_of: pd.Timestamp | None = None) -> dict:
    """The JSON contract consumed by the backend (Member 5) and the LLM layer (Member 4)."""
    ticker = ticker.upper()
    sub = articles[articles["company"] == ticker]
    meta = COMPANIES.get(ticker, {})
    out = {
        "module": "financial_news_sentiment",
        "ticker": ticker,
        "company_name": meta.get("name", ticker),
        "sector": meta.get("sector"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": sub["model"].iloc[0] if len(sub) else None,
    }
    out.update(aggregate_company(sub, as_of=as_of))
    out["daily_trend"] = daily_trend(sub) if len(sub) else []
    return out


def run_pipeline(df: pd.DataFrame, analyzer: SentimentAnalyzer | None = None,
                 as_of: pd.Timestamp | None = None) -> tuple[pd.DataFrame, list[dict]]:
    articles = score_articles(df, analyzer)
    outputs = [build_company_output(articles, t, as_of) for t in sorted(articles["company"].unique())]
    return articles, outputs
