"""Run proposal A without importing or changing production modules."""

import argparse
import csv
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from modules_caption.data import CLIP, DATA, PILOT, audit, inventory
from modules_caption.features import (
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
SEED = 42
BATCH = 32
DEVICE = "auto"


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=["audit", "extract", "train", "evaluate", "predict", "diagnose"],
    )
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--device", default=DEVICE, choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--batch-size", type=int, default=BATCH)
    p.add_argument("--seed", type=int, default=SEED)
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
    if a.limit < 0 or a.batch_size < 1:
        p.error("Invalid limit or batch size")
    return a


def extract(f, rows, embed=True):
    for i, r in enumerate(rows, 1):
        c = f.generate(DATA / r["path"])
        r.update(caption=c["value"], caption_seconds=c["seconds"])
        if embed:
            v = f.embed(r["caption"])
            r.update(vector=v["value"], embedding_seconds=v["seconds"])
        print(i, len(rows), r["sample_id"], r["caption"], flush=True)


def public(rows):
    return [{k: v for k, v in r.items() if k != "vector"} for r in rows]


def report(bundle, rows, out):
    from modules_caption.classifiers import conflicts, metrics, predict, targets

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
    if not bundle["text_only"]:
        for r in rows:
            r["vector"] = f.embed(r["caption"])["value"]
    report(bundle, rows, out)


def main():
    a = parse()
    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = REPORTS / run
    print("Report:", out, flush=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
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

    from modules_caption.classifiers import conflicts, fit, predict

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
    if a.command in ("extract", "train"):
        selected = [r for r in rows if a.command == "extract" or r["split"] != "test"]
        extract(f, selected)
        config.update(encoder=f.text)
        save(out / "features.json", public(selected))
        save(out / "conflicts.json", conflicts(selected))
        if a.command == "train":
            train, val = (
                [r for r in selected if r["split"] == s] for s in ("train", "val")
            )
            bundle, results, preds = fit(train, val, a.seed, a.batch_size)
            bundle.update(config=config)
            checkpoint = STORE / run / "pipeline.joblib"
            checkpoint.parent.mkdir(parents=True)
            joblib.dump(bundle, checkpoint)
            if predict(joblib.load(checkpoint), val) != predict(bundle, val):
                raise RuntimeError("Checkpoint roundtrip mismatch")
            save(
                out / "validation.json",
                {
                    "winner": bundle["name"],
                    "metrics": results,
                    "sample_ids": [r["sample_id"] for r in val],
                    "predictions": preds,
                },
            )
            save(STORE / ("smoke.json" if a.limit else "latest.json"), {"run": run})
            print("Winner:", bundle["name"], checkpoint)
    else:
        checkpoint = a.checkpoint
        if checkpoint is None:
            latest = STORE / ("smoke.json" if a.limit else "latest.json")
            checkpoint = (
                STORE / json.loads(latest.read_text())["run"] / "pipeline.joblib"
            )
        bundle = joblib.load(checkpoint)
        trained = bundle["config"]
        config.update(
            checkpoint=str(checkpoint),
            winner=bundle["name"],
            encoder=trained["encoder"],
        )
        if a.command == "evaluate" and config["selection"] != trained["selection"]:
            raise ValueError("Manifest, files or limit changed since training")
        if (a.command in ("evaluate", "diagnose") or a.image) and any(
            trained["visual"][k] != v for k, v in f.visual.items() if k != "device"
        ):
            raise ValueError("Qwen configuration changed")
        if not bundle["text_only"]:
            f.encoder_config()
            if f.text != trained["encoder"]:
                raise ValueError("Encoder configuration changed")
        if a.command == "evaluate":
            test = [r for r in rows if r["split"] == "test"]
            extract(f, test, not bundle["text_only"])
            for r in test:
                d = f.generate(DATA / r["path"], direct=True)
                raw = d["value"]
                label = DIRECT.get(
                    raw.partition(":")[0].strip(" *.").upper(), "INVALID"
                )
                r.update(direct_raw=raw, direct=label, direct_seconds=d["seconds"])
            report(bundle, test, out)
        elif a.command == "diagnose":
            diagnostic(f, bundle, out)
        else:
            caption = f.generate(a.image)["value"] if a.image else a.caption
            row = {"caption": caption}
            if not bundle["text_only"]:
                row["vector"] = f.embed(caption)["value"]
            label, scores = predict(bundle, [row])[0]
            result = {"caption": caption, "prediction": label, "scores": scores}
            save(out / "prediction.json", result)
            print(result)
    save(out / "config.json", config)


if __name__ == "__main__":
    main()
