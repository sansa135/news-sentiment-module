"""Rule-based financial event classification (optional feature in the brief).

Each event type has regex patterns, a base severity (1-5) and a direction
(-1 negative, 0 depends on sentiment, +1 positive). Transparent and easy to defend in review;
can later be replaced by a fine-tuned classifier.
"""
from __future__ import annotations

import re

EVENT_RULES: dict[str, dict] = {
    "earnings":            {"severity": 3, "patterns": [r"\bq[1-4]\b", r"\bearnings\b", r"\bquarterly (results|profit|net)\b", r"\bnet profit\b", r"\brevenue\b.*\b(rose|fell|up|down|grew|jump|decline)"]},
    "guidance":            {"severity": 3, "patterns": [r"\bguidance\b", r"\boutlook\b", r"\bforecast\b", r"\braises? (fy|full[- ]year)"]},
    "analyst_rating":      {"severity": 2, "patterns": [r"\bupgrade[sd]?\b", r"\bdowngrade[sd]?\b", r"\bprice target\b", r"\b(buy|sell|hold) rating\b", r"\boutperform\b|\bunderperform\b"]},
    "m&a":                 {"severity": 4, "patterns": [r"\bacquir\w+", r"\bacquisition\b", r"\bmerger\b", r"\bmerge[sd]?\b", r"\btakeover\b", r"\bstake (sale|buy)\b", r"\bdemerger?\b"]},
    "legal_regulatory":    {"severity": 4, "patterns": [r"\blawsuit\b", r"\bprobe\b", r"\binvestigation\b", r"\bsebi\b", r"\bpenalty\b", r"\bfined?\b", r"\bregulator\b", r"\bcourt\b", r"\bnotice\b", r"\bsanction"]},
    "fraud_governance":    {"severity": 5, "patterns": [r"\bfraud\b", r"\bscam\b", r"\bmisappropriat\w+", r"\bwhistleblower\b", r"\bresign\w*\b.*\b(cfo|ceo|auditor|director)", r"\bauditor\b.*\bresign"]},
    "debt_credit":         {"severity": 4, "patterns": [r"\bdefault\b", r"\bdebt\b", r"\bcredit rating\b", r"\brating (cut|downgrade)", r"\bbond\b", r"\bnpa\b", r"\bbankruptcy\b", r"\binsolvenc\w+"]},
    "dividend_buyback":    {"severity": 2, "patterns": [r"\bdividend\b", r"\bbuy-?back\b"]},
    "product_contract":    {"severity": 2, "patterns": [r"\bwins?\b.*\b(deal|contract|order)", r"\bdeal\b", r"\bcontract\b", r"\blaunch(es|ed)?\b", r"\bpartnership\b", r"\border (book|win)"]},
    "operations_layoffs":  {"severity": 3, "patterns": [r"\blayoffs?\b", r"\bjob cuts?\b", r"\bplant (shut|closure)", r"\brecall\b", r"\bstrike\b", r"\bshutdown\b", r"\bsupply (chain )?(disruption|issue)"]},
    "macro_sector":        {"severity": 2, "patterns": [r"\brbi\b", r"\binterest rates?\b", r"\binflation\b", r"\bcrude\b", r"\btariffs?\b", r"\bsector\b", r"\bfed\b"]},
}
_COMPILED = {k: [re.compile(p, re.I) for p in v["patterns"]] for k, v in EVENT_RULES.items()}


def classify_event(text: str) -> dict:
    """Return {event_type, severity, matched_types}. event_type 'other' (severity 1) if no rule fires.

    When several rules fire the highest-severity one wins (ties: more pattern hits wins).
    """
    hits = []
    for etype, pats in _COMPILED.items():
        n = sum(1 for p in pats if p.search(text))
        if n:
            hits.append((EVENT_RULES[etype]["severity"], n, etype))
    if not hits:
        return {"event_type": "other", "severity": 1, "matched_types": []}
    hits.sort(reverse=True)
    return {"event_type": hits[0][2], "severity": hits[0][0], "matched_types": [h[2] for h in hits]}
