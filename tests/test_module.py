import pandas as pd
import pytest
from fastapi.testclient import TestClient

from news_nlp.aggregate import aggregate_company
from news_nlp.data_sources import load_csv, load_financial_phrasebank
from news_nlp.config import DATA_DIR
from news_nlp.evaluate import evaluate
from news_nlp.events import classify_event
from news_nlp.pipeline import run_pipeline
from news_nlp.preprocessing import clean_text, match_company, prepare_news
from news_nlp.sentiment import LexiconAnalyzer


def test_clean_text():
    assert clean_text("<b>Profit</b> up! https://x.com/a  read more here") == "Profit up!"
    assert clean_text(None) == ""


def test_match_company():
    assert match_company("HDFC Bank posts record profit") == "HDFCBANK"
    assert match_company("Weather is nice today") is None


def test_prepare_drops_dupes_and_unmatched():
    df = pd.DataFrame({"headline": ["TCS wins deal", "TCS wins deal", "Random headline"], "date": ["2026-01-01"] * 3})
    out = prepare_news(df)
    assert len(out) == 1 and out.loc[0, "company"] == "TCS"


def test_lexicon_directions():
    a = LexiconAnalyzer()
    pos, neg, neu = a.predict(["Profit surges to record high", "Shares plunge on fraud probe", "Meeting is on Tuesday"])
    assert pos["label"] == "positive" and pos["score"] > 0
    assert neg["label"] == "negative" and neg["score"] < 0
    assert neu["label"] == "neutral"
    assert abs(sum(pos["probs"].values()) - 1) < 1e-2


def test_events():
    assert classify_event("SEBI probe into fraud at firm")["event_type"] == "fraud_governance"
    assert classify_event("Company announces dividend")["event_type"] == "dividend_buyback"
    assert classify_event("Nothing special")["event_type"] == "other"


def test_pipeline_and_contract():
    articles, outs = run_pipeline(load_csv(), LexiconAnalyzer())
    assert len(outs) == 10
    o = outs[0]
    for k in ["ticker", "sentiment_score", "sentiment_label", "news_risk_score", "news_risk_category",
              "article_count", "top_events", "daily_trend", "data_confidence"]:
        assert k in o
    assert -1 <= o["sentiment_score"] <= 1 and 0 <= o["news_risk_score"] <= 100


def test_aggregate_ordering_negative_is_riskier():
    a = LexiconAnalyzer()
    def make(texts):
        df = pd.DataFrame({"headline": [f"TCS {t}" for t in texts], "date": ["2026-10-01"] * len(texts)})
        return run_pipeline(df, a)[1][0]
    good = make(["profit surges to record", "wins big contract", "upgrade to buy"])
    bad = make(["plunges on fraud probe", "faces lawsuit and penalty", "downgrade amid default fears"])
    assert good["sentiment_score"] > bad["sentiment_score"]
    assert good["news_risk_score"] < bad["news_risk_score"]


def test_empty_aggregate():
    r = aggregate_company(pd.DataFrame())
    assert r["article_count"] == 0 and r["news_risk_category"] == "Unknown"


def test_evaluate_runs():
    res = evaluate(load_financial_phrasebank(DATA_DIR / "sample_labeled.csv"), LexiconAnalyzer())
    assert res["n"] == 36 and res["accuracy"] > 0.6


def test_api(monkeypatch):
    monkeypatch.setenv("NEWS_BACKEND", "lexicon")
    from news_nlp.api import app
    with TestClient(app) as c:
        assert c.get("/health").json()["model"] == "lexicon"
        r = c.get("/company/tcs/sentiment")
        assert r.status_code == 200 and r.json()["ticker"] == "TCS"
        assert c.get("/company/NOPE/sentiment").status_code == 404
        r = c.post("/sentiment/text", json={"texts": ["Shares plunge on fraud probe"]})
        assert r.json()[0]["label"] == "negative"
        r = c.post("/analyze", json={"ticker": "INFY", "articles": [{"headline": "Strong profit growth", "date": "2026-10-01"}]})
        assert r.status_code == 200 and r.json()["companies"][0]["ticker"] == "INFY"
        assert len(c.get("/company/TCS/articles?limit=2").json()) == 2
