"""Combining rules + automatic selection of the best (rule, threshold) from labelled scores."""
import statistics

RULES = ("max", "mean", "median")


def aggregate(scores: dict, rule: str) -> float:
    """scores: {model_id: ai_score}. rule: 'max' | 'mean' | 'median' | 'model:<id>'."""
    if rule.startswith("model:"):
        return scores[rule[6:]]
    vals = list(scores.values())
    return {"max": max, "mean": statistics.fmean, "median": statistics.median}[rule](vals)


def _metrics(preds, labels):
    tp = sum(p and l for p, l in zip(preds, labels))
    tn = sum((not p) and (not l) for p, l in zip(preds, labels))
    fp = sum(p and (not l) for p, l in zip(preds, labels))
    fn = sum((not p) and l for p, l in zip(preds, labels))
    tpr = tp / (tp + fn) if tp + fn else 0.0     # AI images caught
    tnr = tn / (tn + fp) if tn + fp else 0.0     # real images kept real
    return {"balanced_acc": (tpr + tnr) / 2, "ai_recall": tpr, "real_recall": tnr,
            "accuracy": (tp + tn) / len(labels), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def select_best(rows, labels, model_ids):
    """rows: list of {model_id: score} per image; labels: list of bool (True = AI).
    Returns (best, leaderboard). Ranked by balanced accuracy, then fewer false positives
    on real photos, then simpler rule / higher threshold."""
    rules = list(RULES) + [f"model:{m}" for m in model_ids]
    results = []
    for rule in rules:
        agg = [aggregate(r, rule) for r in rows]
        for t in [x / 100 for x in range(10, 91, 5)]:
            m = _metrics([a >= t for a in agg], labels)
            results.append({"rule": rule, "threshold": t, **m})
    results.sort(key=lambda r: (-r["balanced_acc"], r["fp"], rules.index(r["rule"]), -r["threshold"]))
    return results[0], results
