"""Where news comes from. CSV is the default; yfinance / NewsAPI are optional live sources."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .config import DATA_DIR


def load_csv(path: str | Path | None = None) -> pd.DataFrame:
    """CSV with columns: headline, [date], [company], [summary]."""
    return pd.read_csv(path or DATA_DIR / "sample_news.csv")


def load_financial_phrasebank(path: str | Path) -> pd.DataFrame:
    """Labeled sentences for evaluation.

    Supports the Kaggle 'Sentiment Analysis for Financial News' file (all-data.csv: no header,
    col0 = sentiment, col1 = text, latin-1 encoded) and any CSV that already has `text,label` columns.
    """
    path = Path(path)
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    if {"text", "label"} <= set(df.columns):
        return df[["text", "label"]]
    df = pd.read_csv(path, header=None, names=["label", "text"], encoding="latin-1")
    return df[["text", "label"]]


def fetch_yfinance_news(yahoo_symbol: str, ticker: str | None = None) -> pd.DataFrame:  # pragma: no cover
    """Recent headlines via yfinance (pip install yfinance). Indian stocks use suffix e.g. 'TCS.NS'."""
    import yfinance as yf

    rows = []
    for item in yf.Ticker(yahoo_symbol).news or []:
        c = item.get("content", item)
        rows.append({
            "headline": c.get("title"),
            "summary": c.get("summary") or c.get("description"),
            "date": c.get("pubDate") or c.get("providerPublishTime"),
            "company": ticker or yahoo_symbol.split(".")[0],
        })
    return pd.DataFrame(rows)


def fetch_newsapi(query: str, ticker: str, api_key: str | None = None, days: int = 14) -> pd.DataFrame:  # pragma: no cover
    """Headlines via NewsAPI.org (free key; set NEWSAPI_KEY)."""
    import httpx

    key = api_key or os.environ.get("NEWSAPI_KEY")
    if not key:
        raise RuntimeError("Set NEWSAPI_KEY or pass api_key")
    frm = (pd.Timestamp.now() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    r = httpx.get("https://newsapi.org/v2/everything",
                  params={"q": query, "from": frm, "language": "en", "sortBy": "publishedAt", "pageSize": 100, "apiKey": key},
                  timeout=30)
    r.raise_for_status()
    return pd.DataFrame([{"headline": a["title"], "summary": a.get("description"),
                          "date": a["publishedAt"], "company": ticker} for a in r.json().get("articles", [])])


def parse_google_news_rss(xml_text: str, ticker: str) -> pd.DataFrame:
    """Parse a Google News RSS feed into the standard news columns."""
    import xml.etree.ElementTree as ET
    from email.utils import parsedate_to_datetime

    rows = []
    for item in ET.fromstring(xml_text).iter("item"):
        title = (item.findtext("title") or "").strip()
        source = (item.findtext("source") or "").strip()
        if source and title.endswith(" - " + source):      # Google appends " - Publisher"
            title = title[: -len(source) - 3].strip()
        try:
            date = parsedate_to_datetime(item.findtext("pubDate")).strftime("%Y-%m-%d")
        except Exception:
            date = None
        if title:
            rows.append({"headline": title, "summary": None, "date": date, "company": ticker})
    return pd.DataFrame(rows, columns=["headline", "summary", "date", "company"])


def fetch_google_news(query: str, ticker: str, days: int = 30) -> pd.DataFrame:  # pragma: no cover
    """Headlines from Google News RSS (no API key). Check Google's terms before publishing data."""
    import httpx

    r = httpx.get("https://news.google.com/rss/search",
                  params={"q": f"{query} when:{days}d", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
                  headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True)
    r.raise_for_status()
    return parse_google_news_rss(r.text, ticker)
