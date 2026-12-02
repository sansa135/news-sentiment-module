"""Aggregate article-level results into one company-level sentiment / news-risk signal."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HALF_LIFE_DAYS, MIN_ARTICLES_FOR_CONFIDENCE, SENTIMENT_LABEL_BAND


def _label(score: float) -> str:
    if score > SENTIMENT_LABEL_BAND:
        return "positive"
    if score < -SENTIMENT_LABEL_BAND:
        return "negative"
    return "neutral"


def aggregate_company(df: pd.DataFrame, as_of: pd.Timestamp | None = None,
                      half_life_days: float = HALF_LIFE_DAYS) -> dict:
    """df: article-level rows for ONE company with columns date, score, confidence, label, severity, event_type, text.

    * sentiment_score  : recency- and confidence-weighted mean of article scores (-1..+1)
    * news_risk_score  : 0..100. Higher = riskier news flow. Driven by negative share, severity-weighted
                         negative news, and how negative the overall tone is.
    * data_confidence  : 0..1, grows with the number of articles (saturates at ~2x MIN_ARTICLES).
    """
    if df.empty:
        return {"article_count": 0, "sentiment_score": 0.0, "sentiment_label": "neutral",
                "news_risk_score": 50.0, "news_risk_category": "Unknown", "data_confidence": 0.0}
    as_of = pd.Timestamp(as_of) if as_of is not None else df["date"].max()
    age = (as_of - df["date"]).dt.total_seconds().div(86400).clip(lower=0)
    w = np.power(0.5, age / half_life_days) * df["confidence"].clip(lower=0.05)
    w = w / w.sum()

    score = float((w * df["score"]).sum())
    neg_mask = df["label"] == "negative"
    pos_mask = df["label"] == "positive"
    neg_share = float(w[neg_mask].sum())
    pos_share = float(w[pos_mask].sum())
    sev_neg = float((w * neg_mask * (df["severity"] / 5.0)).sum())  # severity-weighted negativity

    risk = 100 * (0.40 * neg_share + 0.35 * sev_neg + 0.25 * (0.5 - score / 2))
    risk = float(np.clip(risk, 0, 100))
    category = "Low" if risk < 33 else "Medium" if risk < 60 else "High"
    conf = float(min(1.0, len(df) / (2 * MIN_ARTICLES_FOR_CONFIDENCE)))

    ordered = df.assign(_impact=df["score"].abs() * df["severity"]).sort_values("_impact", ascending=False)
    top = ordered.head(3)
    events = df["event_type"].value_counts().to_dict()

    return {
        "article_count": int(len(df)),
        "sentiment_score": round(score, 4),
        "sentiment_label": _label(score),
        "positive_share": round(pos_share, 4),
        "neutral_share": round(float(w[df["label"] == "neutral"].sum()), 4),
        "negative_share": round(neg_share, 4),
        "news_risk_score": round(risk, 1),
        "news_risk_category": category,
        "data_confidence": round(conf, 2),
        "event_counts": {k: int(v) for k, v in events.items()},
        "top_events": [
            {"date": r.date.strftime("%Y-%m-%d"), "headline": r.text[:200], "label": r.label,
             "score": float(r.score), "event_type": r.event_type, "severity": int(r.severity)}
            for r in top.itertuples()
        ],
        "window_start": df["date"].min().strftime("%Y-%m-%d"),
        "window_end": df["date"].max().strftime("%Y-%m-%d"),
    }


def daily_trend(df: pd.DataFrame) -> list[dict]:
    """Daily mean sentiment for charts (Member 5's dashboard)."""
    g = df.groupby(df["date"].dt.strftime("%Y-%m-%d")).agg(sentiment=("score", "mean"), articles=("score", "size"))
    return [{"date": d, "sentiment": round(float(r.sentiment), 4), "articles": int(r.articles)} for d, r in g.iterrows()]
