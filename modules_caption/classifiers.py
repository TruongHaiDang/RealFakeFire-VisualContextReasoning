import copy
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from torch import nn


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


def rank(scores):
    return scores["accuracy"], scores["macro_f1"], scores["per_class"]["REAL"]["recall"]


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


def inputs(rows, text=False):
    if text:
        return [r["caption"] for r in rows]
    return np.array([r["vector"] for r in rows], dtype=np.float32)


def predict(bundle, rows):
    model = bundle["model"]
    x = inputs(rows, bundle["text_only"])
    classes = bundle["classes"]
    if isinstance(model, nn.Module):
        with torch.inference_mode():
            scores = model(torch.from_numpy(x)).numpy()
        labels = [classes[i] for i in scores.argmax(axis=1)]
    else:
        labels = model.predict(x).tolist()
        scores = model.decision_function(x)
        if scores.ndim == 1:
            scores = np.stack([-scores, scores], axis=1)
    return list(zip(labels, [dict(zip(classes, map(float, v))) for v in scores]))


def train_mlp(train, val, classes, seed, batch):
    torch.manual_seed(seed)
    x = torch.from_numpy(inputs(train))
    y = torch.tensor([classes.index(c) for c in targets(train)])
    model = nn.Sequential(
        nn.Linear(x.shape[1], 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, len(classes)),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = -1
    for epoch in range(1, 51):
        model.train()
        for idx in torch.randperm(len(y)).split(batch):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            indices = model(torch.from_numpy(inputs(val))).argmax(1).tolist()
        acc = sum(classes[i] == c for i, c in zip(indices, targets(val))) / len(val)
        if acc > best:
            best, chosen, saved = acc, epoch, copy.deepcopy(model)
        if epoch - chosen >= 5:
            break
    return saved, chosen


def fit(train, val, seed, batch):
    y = targets(train)
    classes = sorted(set(y))
    results = {}
    predictions = {}
    winner = None

    def compare(name, model, text=False):
        nonlocal winner
        candidate = {
            "name": name,
            "model": model,
            "text_only": text,
            "classes": classes,
        }
        preds = [p for p, _ in predict(candidate, val)]
        predictions[name] = preds
        results[name] = metrics(targets(val), preds, classes)
        if winner is None or rank(results[name]) > rank(results[winner["name"]]):
            winner = candidate

    for c in (0.1, 1, 10):
        for name, model in [
            ("LR", LogisticRegression(alpha=1 / c, max_iter=2000)),
            ("linear", SVC(C=c, kernel="linear")),
            ("rbf", SVC(C=c, kernel="rbf")),
        ]:
            compare(f"{name}-{c}", model.fit(inputs(train), y))
        tfidf = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)),
            LogisticRegression(alpha=1 / c, max_iter=2000),
        )
        compare(f"tfidf-{c}", tfidf.fit(inputs(train, True), y), True)
    model, epochs = train_mlp(train, val, classes, seed, batch)
    compare(f"MLP-epoch-{epochs}", model)
    return winner, results, predictions
