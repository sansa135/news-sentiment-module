"""Score news and write company-level JSON + article-level CSV to outputs/.

    python scripts/run_pipeline.py                       # sample data, auto backend
    python scripts/run_pipeline.py --backend lexicon     # force offline baseline
    python scripts/run_pipeline.py --csv my_news.csv --backend finbert
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from news_nlp.config import OUTPUT_DIR  # noqa: E402
from news_nlp.data_sources import load_csv  # noqa: E402
from news_nlp.pipeline import run_pipeline  # noqa: E402
from news_nlp.sentiment import get_analyzer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "finbert", "lexicon"])
    a = ap.parse_args()

    analyzer = get_analyzer(a.backend)
    articles, outputs = run_pipeline(load_csv(a.csv), analyzer)
    OUTPUT_DIR.mkdir(exist_ok=True)
    articles.to_csv(OUTPUT_DIR / "article_sentiment.csv", index=False)
    (OUTPUT_DIR / "company_sentiment.json").write_text(json.dumps(outputs, indent=2, default=str))

    print(f"Model: {analyzer.name} | articles scored: {len(articles)} | companies: {len(outputs)}\n")
    print(f"{'Ticker':<11}{'N':>4}  {'Sentiment':>9}  {'Label':<9}{'NewsRisk':>9}  Category")
    for o in sorted(outputs, key=lambda x: x["sentiment_score"]):
        print(f"{o['ticker']:<11}{o['article_count']:>4}  {o['sentiment_score']:>9.3f}  {o['sentiment_label']:<9}"
              f"{o['news_risk_score']:>9.1f}  {o['news_risk_category']}")
    print(f"\nWrote {OUTPUT_DIR / 'company_sentiment.json'} and article_sentiment.csv")


if __name__ == "__main__":
    main()
