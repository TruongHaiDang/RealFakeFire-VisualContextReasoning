from collections import Counter, defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression

C = 0.1


def metrics(y, p, classes):
    if len(y) != len(p) or not len(y):
        raise ValueError("Empty or mismatched predictions")

    def ratio(a, b):
        return int(a) / int(b) if b else None

    cm = {
        c: dict(Counter(guess for truth, guess in zip(y, p) if truth == c))
        for c in classes
    }
    per = {}
    for c in classes:
        tp = cm[c].get(c, 0)
        n = sum(cm[c].values())
        m = sum(row.get(c, 0) for row in cm.values())
        per[c] = {
            "precision": ratio(tp, m),
            "recall": ratio(tp, n),
            "f1": ratio(2 * tp, m + n),
            "support": n,
        }
    f1 = [v["f1"] for v in per.values() if v["f1"] is not None]
    return {
        "accuracy": sum(a == b for a, b in zip(y, p)) / len(y),
        "macro_f1": sum(f1) / len(f1) if f1 else None,
        "per_class": per,
        "confusion": cm,
        "real_fpr": ratio(
            sum(row.get("REAL", 0) for c, row in cm.items() if c != "REAL"),
            sum(a != "REAL" for a in y),
        ),
        "out_of_scope": dict(Counter(c for c in p if c not in classes)),
    }


def conflicts(rows):
    groups = defaultdict(Counter)
    for r in rows:
        groups[r["caption"]][r["label"]] += 1
    bad = {k: v for k, v in groups.items() if len(v) > 1}
    return {
        "unique": len(groups),
        "conflicting": bad,
        "unique_rate": len(bad) / len(groups),
        "sample_rate": sum(sum(v.values()) for v in bad.values()) / len(rows),
    }


def targets(rows):
    return [r["label"] for r in rows]


def inputs(rows):
    return np.array([r["vector"] for r in rows], dtype=np.float32)


def predict(bundle, rows):
    model = bundle["model"]
    x = inputs(rows)
    labels = model.predict(x).tolist()
    scores = model.decision_function(x)
    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)
    return list(
        zip(labels, [dict(zip(bundle["classes"], map(float, v))) for v in scores])
    )


def fit(train):
    model = LogisticRegression(alpha=1 / C, max_iter=2000)
    weights = np.array([r.get("weight", 1.0) for r in train], dtype=np.float32)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Training weights must be positive and finite")
    model.fit(inputs(train), targets(train), sample_weight=weights)
    return {"name": f"LR-{C}", "model": model, "classes": model.classes_.tolist()}
