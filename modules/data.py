import json
from collections import Counter
from pathlib import Path

from .features import ROOT, digest

DATA = ROOT / "dataset"
PILOT = Path(__file__).with_name("pilot.jsonl")
CLIP = "webcam_20261219_170458_832263"
LABELS = ("REAL", "FAKE", "NO_FIRE")
SPLITS = ("train", "val", "test")


def read(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def audit(path, limit=0):
    return audit_rows(list(read(path)), limit, verify_images=True)


def audit_rows(rows, limit=0, *, verify_images=False):
    groups, ids, hashes = {}, set(), {}
    for r in rows:
        key, group, s, label = (
            r[k] for k in ("sample_id", "source_group", "split", "label")
        )
        synthetic = not verify_images and r.get("provenance") == "synthetic caption"
        if synthetic and digest(r["caption"].encode()) != r["sha256"]:
            raise ValueError("Caption hash mismatch")
        p = (DATA / (key if synthetic else r["path"])).resolve()
        rel = p.relative_to(DATA.resolve())
        if (
            rel.parts[0] in ("pairs", "masked")
            or CLIP in str(r)
            or r.get("kind") in ("simulated", "masked_light")
        ):
            raise ValueError(f"Excluded from main evaluation: {p}")
        if (
            not all((group, key, r.get("provenance")))
            or label not in LABELS
            or s not in SPLITS
        ):
            raise ValueError(r)
        if key in ids or groups.setdefault(group, s) != s:
            raise ValueError(f"Duplicate ID or source leakage: {key} {group}")
        ids.add(key)
        h = digest(p.read_bytes()) if verify_images else r["sha256"]
        if h in hashes:
            raise ValueError(
                f"Duplicate image or conflicting labels: {hashes[h]} vs {r}"
            )
        hashes[h] = key, label
        r["sha256"] = h
    if limit:
        seen = Counter()
        subset = []
        for r in rows:
            k = r["split"], r["label"]
            if seen[k] < limit:
                subset.append(r)
                seen[k] += 1
        rows = subset
    classes = sorted({r["label"] for r in rows})
    if not {"REAL", "FAKE"}.issubset(classes):
        raise ValueError("Need REAL and FAKE")
    stats = {}
    for s in SPLITS:
        part = [r for r in rows if r["split"] == s]
        counts = Counter(r["label"] for r in part)
        if sorted(counts) != classes:
            raise ValueError(f"Insufficient class coverage in {s}: {counts}")
        stats[s] = {"counts": counts, "groups": len({r["source_group"] for r in part})}
    return rows, stats


def inventory(out, rows):
    selected = {r["path"] for r in rows}
    counts = Counter()
    with (out / "pending.jsonl").open("w") as pending:
        for filename in ("manifest.jsonl", "review.jsonl"):
            if not (DATA / filename).exists():
                continue
            for r in read(DATA / filename):
                kind = r.get("kind", r.get("reason"))
                counts[kind] += 1
                if (
                    kind not in ("simulated", "masked_light")
                    and r["path"] not in selected
                ):
                    pending.write(
                        json.dumps({"path": r["path"], "reason": kind}) + "\n"
                    )
    return counts
