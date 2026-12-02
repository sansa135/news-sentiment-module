"""Evaluate sentiment backends on labeled data (Accuracy, Precision, Recall, F1 - as required in the brief)."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from .config import LABELS
from .preprocessing import clean_text
from .sentiment import SentimentAnalyzer


def evaluate(labeled: pd.DataFrame, analyzer: SentimentAnalyzer) -> dict:
    labeled = labeled.dropna(subset=["text", "label"]).copy()
    labeled["label"] = labeled["label"].str.lower().str.strip()
    labeled = labeled[labeled["label"].isin(LABELS)]
    texts = labeled["text"].map(clean_text).tolist()
    y_true = labeled["label"].tolist()
    y_pred = [p["label"] for p in analyzer.predict(texts)]
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(LABELS), average="weighted", zero_division=0)
    return {
        "model": analyzer.name,
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_precision": round(p, 4), "macro_recall": round(r, 4), "macro_f1": round(f, 4),
        "weighted_f1": round(fw, 4),
        "confusion_matrix": {"labels": list(LABELS),
                             "matrix": confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist()},
        "report": classification_report(y_true, y_pred, labels=list(LABELS), zero_division=0),
    }
