"""Live YOLO boxes with asynchronous Qwen + MiniLM + logistic regression."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic

import cv2
import joblib
import torch
from PIL import Image
from ultralytics import YOLO

from modules.detect_regions import WEIGHTS
from modules.features import Features, STORE
from modules.regions import classify_region


@dataclass
class Track:
    box: list
    seen: float
    label: str = "..."
    updated: float = 0


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in (a, b))
    return w * h / max(1, area - w * h)


def associate(tracks, boxes, now):
    # Match one-to-one. Only draw boxes detected in the current frame.
    tracks[:] = [t for t in tracks if now - t.seen < 0.45]
    pairs = sorted(
        (
            (overlap(t.box, b), i, j)
            for i, t in enumerate(tracks)
            for j, b in enumerate(boxes)
        ),
        reverse=True,
    )
    used, matched = set(), {}
    for score, i, j in pairs:
        if score < 0.2:
            break
        if i not in used and j not in matched:
            used.add(i)
            matched[j] = tracks[i]
    current = []
    for j, box in enumerate(boxes):
        if j not in matched:
            matched[j] = Track(box, now)
            tracks.append(matched[j])
        t = matched[j]
        t.box, t.seen = box, now
        current.append(t)
    return current


class FireClassifier:
    def __init__(self, device, checkpoint=None, *, on_prediction=None):
        if checkpoint is None:
            latest = STORE / "latest.json"
            if not latest.is_file():
                raise SystemExit("Run python create_dataset.py then python train.py train")
            run = json.loads(latest.read_text())["run"]
            checkpoint = STORE / run / "pipeline.joblib"
        self.bundle = joblib.load(checkpoint)
        if self.bundle["config"].get("kind") != "synthetic_regions" or set(
            self.bundle["classes"]
        ) != {"REAL", "FAKE"}:
            raise ValueError("Expected a REAL/FAKE region checkpoint")
        self.features = Features(device)
        if self.features.encoder_config() != self.bundle["config"]["encoder"]:
            raise ValueError("MiniLM configuration differs from training")
        self.detector = YOLO(str(WEIGHTS))
        self.tracks = []
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.on_prediction = on_prediction
        self.features.visual["single_sentence"] = True
        self.warmup = self.pool.submit(self._warmup)
        print(f"Classifier: {checkpoint} | Qwen: {device}", flush=True)

    def _warmup(self):
        self.features.encode_batch(["Warmup"])
        visual = self.features.visual
        self.features.visual = dict(visual, tokens=1)
        try:
            self.features.generate(Image.new("RGB", (1024, 576)))
        finally:
            self.features.visual = visual
        print("Ready", flush=True)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=self.on_prediction is None)
        if self.on_prediction is not None and self.pending is not None:
            self._finish_prediction(monotonic(), [], None)

    def _finish_prediction(self, now, current, frame_index):
        pending, self.pending = self.pending, None
        prediction = pending.result()
        self.active.label = (prediction and prediction["label"]) or "..."
        self.active.updated = now
        if prediction and prediction["label"] is not None:
            print(self.active.label, prediction["caption"], flush=True)
        if self.on_prediction is not None:
            displayed = any(track is self.active for track in current)
            self.on_prediction(
                dict(
                    prediction,
                    source_frame=self.source_frame,
                    bbox_xyxy=self.source_box,
                    display_frame=frame_index if displayed else None,
                    display_bbox_xyxy=self.active.box if displayed else None,
                    display_label=self.active.label if displayed else None,
                )
            )

    def annotate(self, frame, conf=0.25, *, frame_index=None):
        # Keep YOLO off the accelerator while Qwen is generating.
        result = self.detector.predict(
            frame,
            device="cpu",
            imgsz=320,
            rect=False,
            classes=[0],
            conf=conf,
            verbose=False,
        )[0]
        boxes = result.boxes.xyxy.round().int().tolist()
        now = monotonic()
        current = associate(self.tracks, boxes, now)
        if self.pending is not None and self.pending.done():
            self._finish_prediction(now, current, frame_index)
        # One request at a time, with a fresh frame for the least recently
        # classified visible track. Expired track objects cannot label new boxes.
        if self.warmup.done():
            self.warmup.result()
        if current and self.pending is None and self.warmup.done():
            self.active = min(current, key=lambda t: t.updated)
            self.source_frame = frame_index
            self.source_box = self.active.box.copy()
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.pending = self.pool.submit(
                classify_region,
                image,
                self.source_box,
                self.features,
                self.bundle,
                debug=self.on_prediction is not None,
            )
        for track in current:
            x, y, right, bottom = track.box
            label = track.label
            color = {"REAL": (0, 60, 255), "FAKE": (255, 200, 0), "...": (0, 210, 255)}[
                label
            ]
            cv2.rectangle(frame, (x, y), (right, bottom), color, 3)
            font = cv2.FONT_HERSHEY_SIMPLEX
            width = cv2.getTextSize(label, font, 0.8, 2)[0][0] + 12
            left = max(0, min(x, frame.shape[1] - width))
            top = y - 34 if y >= 34 else min(bottom, frame.shape[0] - 34)
            cv2.rectangle(frame, (left, top), (left + width, top + 34), color, -1)
            cv2.putText(
                frame, label, (left + 6, top + 25), font, 0.8, (0, 0, 0), 2, cv2.LINE_AA
            )
        return frame


def main():
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default=device)
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO threshold")
    parser.add_argument(
        "--checkpoint", help="Region pipeline.joblib (default: latest training run)"
    )
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    model = FireClassifier(args.device, args.checkpoint)
    model.warmup.result()
    camera = cv2.VideoCapture(args.camera)
    title = "Fire classification - Q to quit"
    try:
        if not camera.isOpened():
            raise SystemExit(
                f"Cannot open camera {args.camera}. Check camera permissions or --camera."
            )
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Cannot read webcam frame.")
            cv2.imshow(title, model.annotate(frame, args.conf))
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        model.close()


if __name__ == "__main__":
    main()
