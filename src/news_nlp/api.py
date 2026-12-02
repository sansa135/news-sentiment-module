
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from .config import COMPANIES
from .data_sources import load_csv
from .pipeline import build_company_output, run_pipeline, score_articles
from .preprocessing import clean_text
from .schemas import AnalyzeRequest, TextsRequest
from .sentiment import get_analyzer

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    analyzer = get_analyzer(os.environ.get("NEWS_BACKEND", "auto"))
    STATE["analyzer"] = analyzer
    STATE["articles"] = score_articles(load_csv(os.environ.get("NEWS_CSV")), analyzer)
    yield
    STATE.clear()


app = FastAPI(title="News Room - Financial News Sentiment", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": STATE["analyzer"].name, "articles_loaded": int(len(STATE["articles"]))}


@app.get("/companies")
def companies():
    return COMPANIES


@app.post("/sentiment/text")
def sentiment_text(req: TextsRequest):
    """Score raw texts (no company logic)."""
    preds = STATE["analyzer"].predict([clean_text(t) for t in req.texts])
    return [{"text": t, **p, "model": STATE["analyzer"].name} for t, p in zip(req.texts, preds)]


@app.get("/company/{ticker}/sentiment")
def company_sentiment(ticker: str):
    """Company-level sentiment / news-risk signal from the loaded news store."""
    ticker = ticker.upper()
    if ticker not in set(STATE["articles"]["company"]):
        raise HTTPException(404, f"No news loaded for {ticker}")
    return build_company_output(STATE["articles"], ticker)


@app.get("/company/{ticker}/articles")
def company_articles(ticker: str, limit: int = 20):
    sub = STATE["articles"]
    sub = sub[sub["company"] == ticker.upper()].sort_values("date", ascending=False).head(limit)
    cols = ["date", "text", "label", "score", "confidence", "event_type", "severity"]
    return [{**r, "date": r["date"].strftime("%Y-%m-%d")} for r in sub[cols].to_dict("records")]


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    """Send your own articles, get article-level results + company-level outputs."""
    df = pd.DataFrame([a.model_dump() for a in req.articles])
    if req.ticker:
        df["company"] = df["company"].fillna(req.ticker)
    articles, outputs = run_pipeline(df, STATE["analyzer"])
    if articles.empty:
        raise HTTPException(422, "No usable articles (empty text or no company matched)")
    rows = articles[["company", "date", "text", "label", "score", "confidence", "event_type", "severity"]].copy()
    rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
    return {"articles": rows.to_dict("records"), "companies": outputs}
