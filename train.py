"""Train and evaluate a fire classifier on Qwen captions."""

import argparse
import csv
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from modules.data import CLIP, DATA, PILOT, audit, audit_rows, inventory
from modules.features import (
    DIRECT,
    QUESTION,
    ROOT,
    STORE,
    Features,
    digest,
    save,
)

MANIFEST = DATA / "frame_manifest.jsonl"
REPORTS = ROOT / "reports/experiments/a_caption"
DEVICE = "auto"
EMBEDDINGS = STORE / "embeddings.json"


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=["audit", "extract", "train", "evaluate", "predict", "diagnose"],
    )
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--embeddings", type=Path, help="Embedding file for extract or train"
    )
    p.add_argument("--device", default=DEVICE, choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument(
        "--limit", type=int, default=0, help="Maximum per class per split, 0 for all"
    )
    p.add_argument("--checkpoint", type=Path)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--image", type=Path)
    src.add_argument("--caption")
    a = p.parse_args()
    if a.command == "predict" and a.image is None and a.caption is None:
        p.error("predict needs --image or --caption")
    if a.limit < 0:
        p.error("Invalid limit")
    if a.command == "train" and a.manifest:
        p.error("Use --embeddings for train. Use --manifest with extract first.")
    if a.command != "train":
        a.manifest = a.manifest or MANIFEST
    if a.command in ("train", "extract") and not a.embeddings:
        if a.command == "train" and (DATA / "embeddings.json").exists():
            a.embeddings = DATA / "embeddings.json"
            return a
        a.embeddings = EMBEDDINGS
        if a.limit and (a.command == "extract" or not EMBEDDINGS.exists()):
            a.embeddings = STORE / f"embeddings-limit-{a.limit}.json"
    return a


def extract(f, rows):
    for i, r in enumerate(rows, 1):
        c = f.generate(DATA / r["path"])
        r.update(caption=c["value"], caption_seconds=c["seconds"])
        v = f.embed(r["caption"])
        r.update(vector=v["value"], embedding_seconds=v["seconds"])
        print(i, len(rows), r["sample_id"], r["caption"], flush=True)


def public(rows):
    return [{k: v for k, v in r.items() if k != "vector"} for r in rows]


def report(bundle, rows, out):
    from modules.classifiers import conflicts, metrics, predict, targets

    start = time.perf_counter()
    predictions = predict(bundle, rows)
    elapsed = time.perf_counter() - start
    for r, (label, scores) in zip(rows, predictions):
        r.update(prediction=label, scores=scores)
    result = {
        "classifier": metrics(
            targets(rows), [r["prediction"] for r in rows], bundle["classes"]
        ),
        "conflicts": conflicts(rows),
    }
    if "direct" in rows[0]:
        result["direct"] = metrics(
            targets(rows), [r["direct"] for r in rows], bundle["classes"]
        )
    if "caption_seconds" in rows[0]:
        result["mean_seconds_from_cache_misses"] = {
            "classifier_with_features": (
                elapsed
                + sum(
                    r["caption_seconds"] + r.get("embedding_seconds", 0) for r in rows
                )
            )
            / len(rows),
            "direct": sum(r["direct_seconds"] for r in rows) / len(rows),
        }
    errors = public([r for r in rows if r["prediction"] != r["label"]])
    for r in errors:
        s = r["caption"].lower()
        r["review_flags"] = [
            tag
            for tag, words in [
                ("negation", ["no ", "not ", "without "]),
                (
                    "depiction",
                    [
                        "screen",
                        "display",
                        "image",
                        "drawing",
                        "illustration",
                        "graphic",
                        "cartoon",
                    ],
                ),
            ]
            if any(w in s for w in words)
        ]
    result["by_scene"] = {}
    for scene in sorted({r.get("scene", "unknown") for r in rows}):
        part = [r for r in rows if r.get("scene", "unknown") == scene]
        result["by_scene"][scene] = metrics(
            targets(part), [r["prediction"] for r in part], bundle["classes"]
        )
    save(out / "errors.json", errors)
    save(out / "predictions.json", public(rows))
    save(out / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False))


def diagnostic(f, bundle, out):
    with (ROOT / "reports" / f"{CLIP}_comparison_review.csv").open(
        encoding="utf-8-sig"
    ) as stream:
        rows = [
            {
                "sample_id": r["frame"],
                "label": "FAKE" if r["visible"] == "1" else "NO_FIRE",
                "caption": r["caption"],
                "scene": "phone replay",
            }
            for r in csv.DictReader(stream)
            if r["mode"] == "E0"
        ]
    from tempfile import TemporaryDirectory

    import cv2

    cap = cv2.VideoCapture(str(DATA / f"{CLIP}.mp4"))
    try:
        with TemporaryDirectory() as tmp:
            image = Path(tmp) / "frame.png"
            wanted = {int(r["sample_id"]): r for r in rows}
            for i in range(max(wanted) + 1):
                if not cap.grab():
                    raise RuntimeError(f"Missing video frame {i}")
                if i not in wanted:
                    continue
                ok, frame = cap.retrieve()
                if not ok or not cv2.imwrite(str(image), frame):
                    raise RuntimeError(i)
                r = wanted[i]
                r["reference"] = r["caption"]
                r["caption"] = f.generate(image)["value"]
                r["matches_reference"] = r["caption"] == r["reference"]
                print(i, r["matches_reference"], flush=True)
    finally:
        cap.release()
    for r in rows:
        r["vector"] = f.embed(r["caption"])["value"]
    report(bundle, rows, out)


def train_regression(a, run, out, config):
    import joblib
    import sklearn
    from modules.classifiers import fit, metrics, predict, targets

    if not a.embeddings.is_file():
        raise SystemExit(
            f"Missing {a.embeddings}. Run python create_dataset.py for regions or supply --embeddings."
        )
    data = json.loads(a.embeddings.read_text())
    source = data["config"]
    if source["encoder"]["model"] != "all-MiniLM-L6-v2":
        raise ValueError("Expected MiniLM-L6-v2 embeddings")
    if source["limit"] and source["limit"] != a.limit:
        raise ValueError("Use the same --limit as the extracted subset")
    rows, stats = audit_rows(data["rows"], a.limit)
    selected = [r for r in rows if r["split"] != "test"]
    if any(len(r["vector"]) != 384 for r in selected):
        raise ValueError("Expected 384-dimensional embeddings")
    selection = digest(
        json.dumps(
            [
                {
                    k: v
                    for k, v in r.items()
                    if k
                    not in ("vector", "caption", "caption_seconds", "embedding_seconds")
                }
                for r in rows
            ],
            sort_keys=True,
        ).encode()
    )
    if a.limit == source["limit"] and selection != source["selection"]:
        raise ValueError("Embedding metadata changed since extraction")
    config.update(
        encoder=source["encoder"],
        visual=source["visual"],
        kind=source.get("kind", "frame"),
        selection=selection,
        splits=stats,
        sklearn=sklearn.__version__,
    )
    save(out / "config.json", config)
    train, val = ([r for r in selected if r["split"] == s] for s in ("train", "val"))
    bundle = fit(train)
    preds = [label for label, _ in predict(bundle, val)]
    bundle.update(config=config)
    checkpoint = STORE / run / "pipeline.joblib"
    checkpoint.parent.mkdir(parents=True)
    joblib.dump(bundle, checkpoint)
    if predict(joblib.load(checkpoint), val) != predict(bundle, val):
        raise RuntimeError("Checkpoint roundtrip mismatch")
    save(
        out / "validation.json",
        {
            "classifier": bundle["name"],
            "metrics": metrics(targets(val), preds, bundle["classes"]),
            "sample_ids": [r["sample_id"] for r in val],
            "predictions": preds,
        },
    )
    if config["kind"] == "synthetic_regions":
        test = [r for r in rows if r["split"] == "test"]
        labels = [p for p, _ in predict(bundle, test)]
        save(
            out / "synthetic_test.json",
            metrics(targets(test), labels, bundle["classes"]),
        )
    save(STORE / ("smoke.json" if a.limit else "latest.json"), {"run": run})
    print("Classifier:", bundle["name"], checkpoint)


def main():
    a = parse()
    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = REPORTS / run
    print("Report:", out, flush=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    if a.command == "train":
        return train_regression(a, run, out, config)
    if a.command not in ("predict", "diagnose"):
        if a.command == "audit" and a.manifest == MANIFEST and not MANIFEST.exists():
            audit(PILOT)
            shutil.copyfile(PILOT, MANIFEST)
            print("Created provisional pilot manifest")
        rows, stats = audit(a.manifest, a.limit)
        config.update(
            manifest_sha256=digest(a.manifest.read_bytes()),
            splits=stats,
            selection=digest(json.dumps(rows, sort_keys=True).encode()),
        )
        print(stats)
        save(out / "config.json", config)
        if a.command == "audit":
            counts = inventory(out, rows)
            save(out / "inventory.json", counts)
            print(counts)
            return
    import joblib
    import sklearn
    import torch

    from modules.classifiers import C, conflicts, predict

    if a.device == "auto":
        a.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    f = Features(a.device, visual=a.caption is None)
    config.update(visual=f.visual, question=QUESTION, sklearn=sklearn.__version__)
    if a.command == "extract":
        extract(f, rows)
        config.update(encoder=f.text)
        save(out / "features.json", public(rows))
        save(out / "conflicts.json", conflicts(rows))
        save(a.embeddings, {"config": config, "rows": rows})
        print("Embeddings:", a.embeddings)
    else:
        checkpoint = a.checkpoint
        if checkpoint is None:
            latest = STORE / ("smoke.json" if a.limit else "latest.json")
            if not latest.is_file():
                raise SystemExit("No checkpoint. Run python train.py train first.")
            checkpoint = (
                STORE / json.loads(latest.read_text())["run"] / "pipeline.joblib"
            )
        bundle = joblib.load(checkpoint)
        if bundle["name"] != f"LR-{C}":
            raise ValueError(f"Expected MiniLM + Logistic Regression with C={C}")
        trained = bundle["config"]
        config.update(
            checkpoint=str(checkpoint),
            classifier=bundle["name"],
            encoder=trained["encoder"],
        )
        if a.command == "evaluate" and config["selection"] != trained["selection"]:
            raise ValueError("Manifest, files or limit changed since training")
        regions = trained.get("kind") == "synthetic_regions"
        if regions and a.command != "predict":
            raise SystemExit(
                "Region classifiers use predict --image. See synthetic_test.json for caption metrics."
            )
        if (
            not regions
            and (a.command in ("evaluate", "diagnose") or a.image)
            and any(
                trained["visual"][k] != v for k, v in f.visual.items() if k != "device"
            )
        ):
            raise ValueError("Qwen configuration changed")
        f.encoder_config()
        if f.text != trained["encoder"]:
            raise ValueError("Encoder configuration changed")
        if a.command == "evaluate":
            test = [r for r in rows if r["split"] == "test"]
            extract(f, test)
            for r in test:
                d = f.generate(DATA / r["path"], direct=True)
                raw = d["value"]
                label = DIRECT.get(
                    raw.partition(":")[0].strip(" *.").upper(), "INVALID"
                )
                r.update(direct_raw=raw, direct=label, direct_seconds=d["seconds"])
            report(bundle, test, out)
        elif regions and a.image:
            from modules.regions import detect

            result = detect(a.image, f, bundle)
            save(out / "prediction.json", result)
            print(json.dumps(result))
        elif a.command == "diagnose":
            diagnostic(f, bundle, out)
        else:
            caption = f.generate(a.image)["value"] if a.image else a.caption
            row = {"caption": caption}
            row["vector"] = f.embed(caption)["value"]
            label, scores = predict(bundle, [row])[0]
            result = {"caption": caption, "prediction": label, "scores": scores}
            save(out / "prediction.json", result)
            print(result)
    save(out / "config.json", config)


if __name__ == "__main__":
    main()
