"""Build region manifests, keeping simulated screens explicitly separate."""

import hashlib
import json
import random
import re
from collections import Counter

from PIL import Image, ImageDraw

from .detect_regions import DATA


def split_for(path):
    name = path.split("/")[-1].split(".rf.")[0]
    if name.startswith(("Img_", "frame_", "WhatsApp-", "ezgif-", "Burning-Flame")):
        return "train"
    name = re.sub(r"^(?:FireDetectionImage_)?(?:Noise|Mirror)?", "", name)
    key = re.split(r"_mp4|_jpg|_png", name)[0]
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def pair(path, box):
    # Keep the original flame visible and show a copy on a simulated phone.
    rng = random.Random(path)
    im = Image.open(DATA / path).convert("RGB").resize((320, 320))
    x, y, r, b = [v * 320 for v in box]
    left = x > 320 - r
    space = x if left else 320 - r
    w = min(int(space) - 14, rng.randint(86, 136))
    if w < 68 or min(r - x, b - y) < 6:
        return None
    h = int(w * rng.uniform(1.45, 1.95))
    u = rng.randint(7, int(space) - w - 6) + (0 if left else int(r) + 1)
    v = rng.randint(7, 313 - h)
    scale = min(w / (r - x), h / (b - y)) * rng.uniform(0.55, 0.85)
    cw, ch = w / scale, h / scale
    cx, cy = (x + r) / 2, (y + b) / 2
    a, d = round(cx - cw / 2), round(cy - ch / 2)
    cw, ch = round(cw), round(ch)
    screen = im.crop((a, d, a + cw, d + ch)).resize((w, h))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle(
        (u - 5, v - 6, u + w + 4, v + h + 5), 7, fill="#141414", outline="#888888"
    )
    im.paste(screen, (u, v))
    dest = "pairs/" + hashlib.sha1(path.encode()).hexdigest() + ".jpg"
    im.save(DATA / dest, quality=94)
    target = [
        (u + (x - a) * w / cw) / 320,
        (v + (y - d) * h / ch) / 320,
        (u + (r - a) * w / cw) / 320,
        (v + (b - d) * h / ch) / 320,
    ]
    return dest, target


def main():
    (DATA / "pairs").mkdir(exist_ok=True)
    rows, review = [], []
    seen = set()
    masks = json.loads((DATA.parent / "mask_regions.json").read_text())
    (DATA / "masked").mkdir(exist_ok=True)
    for line in (DATA / "regions.jsonl").read_text().splitlines():
        item = json.loads(line)
        p = item["path"]
        phone = "_videotest1_mp4-" in p
        reason = None
        if not item["boxes"]:
            reason = "no_detection"
        elif p.startswith("fake/") and not phone:
            reason = "ambiguous_source"
        elif item["scores"][0] < 0.5:
            reason = "low_confidence"
        digest = hashlib.sha256((DATA / p).read_bytes()).digest()
        # Visually checked light fixtures, decorations and fire graphics.
        stem = p.split("_", 1)[1].split("_jpg")[0]
        held_out = {
            "val": ("download-3-", "download-5-", "images-3-", "images-48-"),
            "test": (
                "download-32-",
                "download-7-",
                "download-59-",
                "images-2-",
                "images-47-",
                "images-49-",
                "images-54-",
            ),
        }
        split = next((k for k, names in held_out.items() if stem in names), None)
        if (
            split
            and p.startswith("fake/")
            and len(item["boxes"]) > 1
            and digest not in seen
        ):
            seen.add(digest)
            rows.append(
                {
                    "source": p,
                    "path": p,
                    "box": item["boxes"][0],
                    "label": 1,
                    "kind": "light_or_graphic",
                    "split": split,
                }
            )
            continue
        if p in masks:
            rect, light = masks[p]
            im = Image.open(DATA / p).convert("RGB")
            color = random.Random(p).randint(40, 190)
            ImageDraw.Draw(im).rectangle(
                [round(x * n) for x, n in zip(rect, im.size * 2)], fill=(color,) * 3
            )
            dest = "masked/" + p.split("/")[-1]
            im.save(DATA / dest, quality=95)
            rows.append(
                {
                    "source": p,
                    "path": dest,
                    "box": light,
                    "label": 1,
                    "kind": "masked_light",
                    "split": "train",
                }
            )
            continue
        if reason or digest in seen:
            review.append(dict(**item, reason=reason or "duplicate"))
            continue
        seen.add(digest)
        split = "train" if phone else split_for(p)
        box = item["boxes"][0]
        base = {"source": p, "split": split}
        rows.append(dict(**base, path=p, box=box, label=int(phone), kind="original"))
        if not phone:
            result = pair(p, box)
            if result:
                dest, target = result
                for label, region in enumerate((box, target)):
                    rows.append(
                        dict(
                            **base, path=dest, box=region, label=label, kind="simulated"
                        )
                    )
    for name, items in [("manifest", rows), ("review", review)]:
        (DATA / (name + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in items)
        )
    print(Counter((r["split"], r["kind"], r["label"]) for r in rows))
    print(Counter(r["reason"] for r in review))


if __name__ == "__main__":
    main()
