"""Fetch REAL headlines for every company in config.COMPANIES and save to data/real_news.csv.

    pip install yfinance
    python scripts/fetch_news.py                      # Google News RSS + Yahoo Finance (no key needed)
    set NEWSAPI_KEY=xxxx & python scripts/fetch_news.py --newsapi   # also NewsAPI (free key, ~30 days history)

Then:  python scripts/run_pipeline.py --csv data/real_news.csv --backend finbert

Notes: yfinance only returns the ~10-20 most recent items per symbol (no history), so run this regularly
and append (the script merges with any existing real_news.csv and drops duplicates).
Check each source's terms of use before quoting data in the report.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from news_nlp.config import COMPANIES, DATA_DIR  # noqa: E402
from news_nlp.data_sources import fetch_google_news, fetch_newsapi, fetch_yfinance_news  # noqa: E402

# Yahoo symbols default to <TICKER>.NS (NSE). Override here if Yahoo uses a different symbol
# (e.g. Tata Motors changed after its 2025 demerger - verify on finance.yahoo.com).
YAHOO_OVERRIDE: dict[str, str] = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--newsapi", action="store_true", help="also query NewsAPI (needs NEWSAPI_KEY)")
    ap.add_argument("--out", default=str(DATA_DIR / "real_news.csv"))
    a = ap.parse_args()

    frames = []
    for ticker, meta in COMPANIES.items():
        try:
            df = fetch_google_news(f'"{meta["name"]}" stock OR shares', ticker)
            print(f"[google  ] {ticker:<11}{len(df):>3} items")
            frames.append(df)
        except Exception as e:
            print(f"[google  ] {ticker:<11}FAILED {type(e).__name__}: {str(e)[:100]}")
        try:
            df = fetch_yfinance_news(YAHOO_OVERRIDE.get(ticker, f"{ticker}.NS"), ticker)
            print(f"[yfinance] {ticker:<11}{len(df):>3} items")
            frames.append(df)
        except Exception as e:
            print(f"[yfinance] {ticker:<11}FAILED {type(e).__name__}: {str(e)[:100]}")
        if a.newsapi and os.environ.get("NEWSAPI_KEY"):
            try:
                df = fetch_newsapi(f'"{meta["name"]}"', ticker)
                print(f"[newsapi ] {ticker:<11}{len(df):>3} items")
                frames.append(df)
            except Exception as e:
                print(f"[newsapi ] {ticker:<11}FAILED {type(e).__name__}: {str(e)[:100]}")

    out = Path(a.out)
    frames = [f for f in frames if not f.empty]
    if out.exists():
        frames.append(pd.read_csv(out))
    if not frames:
        sys.exit("Nothing fetched from any source - check your internet connection / firewall / VPN.")
    all_df = pd.concat(frames, ignore_index=True).dropna(subset=["headline"])
    all_df["date"] = pd.to_datetime(all_df["date"], errors="coerce", utc=True).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
    all_df = all_df.drop_duplicates(subset=["company", "headline"]).sort_values(["company", "date"])
    all_df[["company", "date", "headline", "summary"]].to_csv(out, index=False)
    print(f"\nSaved {len(all_df)} headlines -> {out}")


if __name__ == "__main__":
    main()
