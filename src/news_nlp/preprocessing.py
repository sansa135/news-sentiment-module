"""News text cleaning and company matching."""
from __future__ import annotations

import html
import re

import pandas as pd

from .config import COMPANIES

_URL = re.compile(r"https?://\S+|www\.\S+")
_TAGS = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_BOILERPLATE = re.compile(r"\b(read more|click here|subscribe now|advertisement)\b.*$", re.I)


# Headlines that carry no company-specific sentiment: stock-quote pages and index/market recaps.
_NOISE = re.compile(
    r"share price today|stock price,? (news|quote)|\bquote and history\b|live share price|"
    r"\b(sensex|nifty)\b.*\b(top (gainers|losers)|points? (lower|higher)|ends? (lower|higher)|opens? (lower|higher))\b|"
    r"\bstocks? to (watch|buy)\b.*\btoday\b",
    re.I,
)


def is_noise(text: str) -> bool:
    return bool(_NOISE.search(text or ""))


def clean_text(text: str) -> str:
    """Strip HTML, URLs and boilerplate; normalise whitespace. Keeps case & numbers (FinBERT is cased-aware)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = html.unescape(str(text))
    text = _TAGS.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _BOILERPLATE.sub("", text)
    return _WS.sub(" ", text).strip()


def match_company(text: str) -> str | None:
    """Return the ticker whose alias appears (as a whole word) in the text, else None."""
    low = text.lower()
    for ticker, meta in COMPANIES.items():
        for alias in meta["aliases"]:
            if re.search(rf"\b{re.escape(alias)}\b", low):
                return ticker
    return None


def prepare_news(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw news dataframe.

    Expected columns: headline (required); date, company, summary (optional).
    Produces: text, date (datetime), company (ticker), and drops empty / duplicate rows.
    """
    if "headline" not in df.columns:
        raise ValueError("Input must contain a 'headline' column")
    out = df.copy()
    summary = out["summary"] if "summary" in out.columns else ""
    out["text"] = (out["headline"].map(clean_text) + ". " + pd.Series(summary, index=out.index).map(clean_text)).str.strip(" .")
    out = out[out["text"].str.len() > 0]
    out = out[~out["headline"].map(lambda h: is_noise(str(h)))]

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
    else:
        out["date"] = pd.Timestamp.now().normalize()
    out["date"] = out["date"].fillna(pd.Timestamp.now().normalize())

    if "company" not in out.columns:
        out["company"] = None
    out["company"] = out["company"].where(out["company"].notna(), None)
    missing = out["company"].isna()
    out.loc[missing, "company"] = out.loc[missing, "text"].map(match_company)
    out["company"] = out["company"].astype("object")
    out = out[out["company"].notna()]
    out["company"] = out["company"].str.upper()

    out = out.drop_duplicates(subset=["company", "text"]).sort_values("date").reset_index(drop=True)
    return out
