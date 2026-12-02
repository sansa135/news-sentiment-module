from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

FINBERT_MODEL = "ProsusAI/finbert"
LABELS = ("negative", "neutral", "positive")

# Company-level aggregation
HALF_LIFE_DAYS = 7.0          # older news counts less (exponential decay)
SENTIMENT_LABEL_BAND = 0.15   # |score| below this => "neutral" at company level
MIN_ARTICLES_FOR_CONFIDENCE = 5

# Company universe (matches the "10-15 companies across sectors" scope in the brief).
# Aliases are used to match a headline to a company when no ticker column is given.
COMPANIES = {
    "TCS":        {"name": "Tata Consultancy Services", "sector": "IT",        "aliases": ["tcs", "tata consultancy"]},
    "INFY":       {"name": "Infosys",                   "sector": "IT",        "aliases": ["infosys", "infy"]},
    "HDFCBANK":   {"name": "HDFC Bank",                 "sector": "Banking",   "aliases": ["hdfc bank", "hdfcbank"]},
    "ICICIBANK":  {"name": "ICICI Bank",                "sector": "Banking",   "aliases": ["icici bank", "icicibank"]},
    "RELIANCE":   {"name": "Reliance Industries",       "sector": "Energy",    "aliases": ["reliance"]},
    "ONGC":       {"name": "ONGC",                      "sector": "Energy",    "aliases": ["ongc"]},
    "ITC":        {"name": "ITC",                       "sector": "FMCG",      "aliases": ["itc"]},
    "HINDUNILVR": {"name": "Hindustan Unilever",        "sector": "FMCG",      "aliases": ["hindustan unilever", "hul"]},
    "MARUTI":     {"name": "Maruti Suzuki",             "sector": "Auto",      "aliases": ["maruti"]},
    "TATAMOTORS": {"name": "Tata Motors",               "sector": "Auto",      "aliases": ["tata motors"]},
}
