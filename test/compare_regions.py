"""Compare two trusted regional checkpoints on the same caption embeddings."""

import argparse
import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.features import STORE, ROOT, save
from modules.classifiers import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="Earlier training run ID")
    args = parser.parse_args()
    latest = json.loads((STORE / "latest.json").read_text())["run"]
    models = [
        joblib.load(STORE / run / "pipeline.joblib") for run in (args.baseline, latest)
    ]
    data = json.loads((ROOT / "dataset/embeddings.json").read_text())
    if any(m["config"]["encoder"] != data["config"]["encoder"] for m in models):
        raise ValueError("Different embedding configurations")
    report = dict(baseline=args.baseline, current=latest, groups={})
    lost = []
    for split in ("val", "test"):
        rows = [r for r in data["rows"] if r["split"] == split]
        predictions = [predict(m, rows) for m in models]
        for r, (a, _), (b, _) in zip(rows, *predictions, strict=True):
            key = f"{split}/{r['template']}"
            group = report["groups"].setdefault(key, dict(n=0, before=0, after=0))
            group["n"] += 1
            group["before"] += int(a == r["label"])
            group["after"] += int(b == r["label"])
            if a == r["label"] and a != b:
                lost.append(r["sample_id"])
    report["previously_correct_now_wrong"] = lost
    save(
        ROOT
        / "reports/experiments/a_caption"
        / latest
        / f"compare_{args.baseline}.json",
        report,
    )
    print(json.dumps(report, indent=2))
    if lost:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
