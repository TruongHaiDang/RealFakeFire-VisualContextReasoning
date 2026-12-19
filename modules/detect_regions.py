"""Cache YOLO fire candidates in normalized xyxy coordinates."""

import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models/fire_smoke_r3_e6_final.pt"
DATA = ROOT / "dataset"

if __name__ == "__main__":
    model = YOLO(str(WEIGHTS))
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    paths = sorted(str(p) for c in ("fake", "real") for p in (DATA / c).glob("*.jpg"))
    out = DATA / "regions.jsonl"
    done = (
        {json.loads(line)["path"] for line in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    paths = [p for p in paths if str(Path(p).relative_to(DATA)) not in done]
    with out.open("a", buffering=1) as f:
        for i in range(0, len(paths), 16):
            for r in model.predict(
                paths[i : i + 16],
                device=device,
                imgsz=320,
                rect=False,
                classes=[0],
                conf=0.25,
                verbose=False,
            ):
                boxes = r.boxes.cpu()
                print(
                    json.dumps(
                        {
                            "path": str(Path(r.path).relative_to(DATA)),
                            "boxes": boxes.xyxyn.tolist(),
                            "scores": boxes.conf.tolist(),
                        }
                    ),
                    file=f,
                )
            if i % 160 == 0:
                print(i, len(paths), flush=True)
