"""Evaluate backends on labeled data and save metrics.

    python scripts/run_evaluation.py                                  # tiny built-in sample (smoke test only!)
    python scripts/run_evaluation.py --labeled data/all-data.csv      # Financial PhraseBank (Kaggle) - real evaluation
    python scripts/run_evaluation.py --labeled data/all-data.csv --backends lexicon finbert
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from news_nlp.config import DATA_DIR, OUTPUT_DIR  # noqa: E402
from news_nlp.data_sources import load_financial_phrasebank  # noqa: E402
from news_nlp.evaluate import evaluate  # noqa: E402
from news_nlp.sentiment import get_analyzer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default=str(DATA_DIR / "sample_labeled.csv"))
    ap.add_argument("--backends", nargs="+", default=["lexicon", "finbert"])
    a = ap.parse_args()

    df = load_financial_phrasebank(a.labeled)
    print(f"Labeled set: {a.labeled} ({len(df)} rows)\n")
    results = []
    for b in a.backends:
        try:
            res = evaluate(df, get_analyzer(b))
        except Exception as e:
            print(f"[skip] {b}: {type(e).__name__}: {str(e)[:150]}\n")
            continue
        results.append(res)
        print(f"=== {res['model']} (n={res['n']}) ===\naccuracy={res['accuracy']}  macro_P={res['macro_precision']}  "
              f"macro_R={res['macro_recall']}  macro_F1={res['macro_f1']}\n{res['report']}")
        print("confusion (rows=true, cols=pred, order neg/neu/pos):", res["confusion_matrix"]["matrix"], "\n")
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "evaluation.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
