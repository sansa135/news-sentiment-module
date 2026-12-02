"""Sentiment backends.

* FinBERTAnalyzer  - pre-trained ProsusAI/finbert (needs `transformers` + `torch`, downloads ~440 MB once).
* LexiconAnalyzer  - small rule/lexicon baseline. Works fully offline, used as a fallback and as a
                     baseline to compare FinBERT against in the evaluation.

Both return, per text: label, score (signed, -1..+1 = P(pos) - P(neg)), confidence, and the 3 probabilities.
"""
from __future__ import annotations

import re
from typing import Protocol

from .config import FINBERT_MODEL, LABELS


class SentimentAnalyzer(Protocol):
    name: str

    def predict(self, texts: list[str]) -> list[dict]: ...


def _result(probs: dict[str, float]) -> dict:
    label = max(probs, key=probs.get)
    return {
        "label": label,
        "score": round(probs["positive"] - probs["negative"], 4),
        "confidence": round(probs[label], 4),
        "probs": {k: round(v, 4) for k, v in probs.items()},
    }


class FinBERTAnalyzer:
    name = "finbert"

    def __init__(self, model_name: str = FINBERT_MODEL, batch_size: int = 16, device: int | None = None):
        try:
            from transformers import pipeline
            import torch
        except ImportError as e:  # pragma: no cover
            raise ImportError("FinBERT needs: pip install -r requirements-finbert.txt") from e
        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        self._pipe = pipeline("text-classification", model=model_name, tokenizer=model_name,
                              top_k=None, truncation=True, max_length=512, device=device)
        self.batch_size = batch_size

    def predict(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        raw = self._pipe(list(texts), batch_size=self.batch_size)
        out = []
        for scores in raw:
            probs = {s["label"].lower(): float(s["score"]) for s in scores}
            for lab in LABELS:
                probs.setdefault(lab, 0.0)
            out.append(_result(probs))
        return out


_POS = {
    "beat": 2, "beats": 2, "surge": 2, "surges": 2, "soar": 2, "soars": 2, "jump": 1.5, "jumps": 1.5,
    "rally": 1.5, "rallies": 1.5, "record": 1.5, "growth": 1, "grow": 1, "grows": 1, "rise": 1, "rises": 1,
    "gain": 1, "gains": 1, "profit": 1, "profits": 1, "upgrade": 2, "upgrades": 2, "outperform": 2,
    "wins": 1.5, "win": 1.5, "order": 0.5, "dividend": 1, "buyback": 1, "strong": 1.5, "robust": 1.5,
    "expansion": 1, "expands": 1, "approval": 1, "approved": 1, "raises": 1, "boost": 1.5, "boosts": 1.5,
    "recovery": 1, "improve": 1, "improves": 1, "improved": 1, "higher": 0.5, "optimistic": 1.5,
}
_NEG = {
    "miss": 2, "misses": 2, "missed": 2, "plunge": 2.5, "plunges": 2.5, "slump": 2, "slumps": 2, "fall": 1,
    "falls": 1, "drop": 1, "drops": 1, "decline": 1.5, "declines": 1.5, "loss": 1.5, "losses": 1.5,
    "downgrade": 2, "downgrades": 2, "fraud": 3, "probe": 2, "investigation": 2, "lawsuit": 2, "fine": 1.5,
    "fined": 1.5, "penalty": 1.5, "default": 3, "bankruptcy": 3, "layoffs": 2, "layoff": 2, "cuts": 1,
    "cut": 1, "weak": 1.5, "warning": 1.5, "warns": 1.5, "recall": 2, "halt": 1.5, "halts": 1.5,
    "concern": 1, "concerns": 1, "risk": 0.5, "pressure": 1, "lower": 0.5, "slowdown": 1.5, "crisis": 2.5,
    "scam": 3, "breach": 2, "tumble": 2, "tumbles": 2, "sinks": 2, "sink": 2, "shortfall": 1.5,
}
_NEGATORS = {"no", "not", "never", "without", "fails", "failed", "despite"}
_TOKEN = re.compile(r"[a-z']+")


class LexiconAnalyzer:
    """Transparent baseline: weighted word counts with simple negation handling."""

    name = "lexicon"

    def predict(self, texts: list[str]) -> list[dict]:
        out = []
        for text in texts:
            toks = _TOKEN.findall(text.lower())
            pos = neg = 0.0
            for i, t in enumerate(toks):
                w_pos, w_neg = _POS.get(t, 0.0), _NEG.get(t, 0.0)
                if (w_pos or w_neg) and i > 0 and toks[i - 1] in _NEGATORS:
                    w_pos, w_neg = w_neg * 0.7, w_pos * 0.7
                pos += w_pos
                neg += w_neg
            net = pos - neg
            total = pos + neg
            if total == 0 or abs(net) < 0.75:
                p_neu = 0.8 if total == 0 else 0.55
                rest = 1 - p_neu
                share = 0.5 if total == 0 else pos / total
                probs = {"positive": rest * share, "negative": rest * (1 - share), "neutral": p_neu}
            else:
                strength = min(abs(net) / (abs(net) + 2.0), 0.9)
                major, minor = strength, (1 - strength) * 0.3
                neu = 1 - major - minor
                probs = ({"positive": major, "negative": minor, "neutral": neu} if net > 0
                         else {"negative": major, "positive": minor, "neutral": neu})
            out.append(_result(probs))
        return out


def get_analyzer(backend: str = "auto") -> SentimentAnalyzer:
    """backend: 'finbert' | 'lexicon' | 'auto' (try FinBERT, fall back to lexicon if unavailable)."""
    backend = backend.lower()
    if backend == "lexicon":
        return LexiconAnalyzer()
    if backend == "finbert":
        return FinBERTAnalyzer()
    if backend == "auto":
        try:
            return FinBERTAnalyzer()
        except Exception as e:  # missing libs, no internet for first download, etc.
            print(f"[news_nlp] FinBERT unavailable ({type(e).__name__}: {str(e)[:120]}); using lexicon fallback.")
            return LexiconAnalyzer()
    raise ValueError(f"Unknown backend '{backend}'")
