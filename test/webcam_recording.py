"""Record raw video, annotated video and fire predictions. Q or Esc stops recording."""

import argparse
import json
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import FireClassifier  # noqa: E402


def open_writer(stack, path, fps, size):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    stack.callback(writer.release)
    if not writer.isOpened():
        raise SystemExit(f"Cannot record to {path}")
    return writer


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
    parser.add_argument("--checkpoint", type=Path, help="Region pipeline.joblib")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    title = "Fire classification - Recording - Q to quit"
    output = ROOT / "dataset" / f"webcam_{datetime.now():%Y%m%d_%H%M%S_%f}"
    with ExitStack() as stack:
        output.mkdir(parents=True)
        log = stack.enter_context((output / "predictions.jsonl").open("w", encoding="utf-8"))

        def log_prediction(prediction):
            log.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            log.flush()

        model = FireClassifier(args.device, args.checkpoint, on_prediction=log_prediction)
        stack.callback(model.close)
        camera = cv2.VideoCapture(args.camera)
        stack.callback(camera.release)
        if not camera.isOpened():
            raise SystemExit(f"Cannot open camera {args.camera}. Check camera permissions or --camera.")
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        stack.callback(cv2.destroyAllWindows)
        frame_index = 0
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Cannot read webcam frame.")
            if frame_index == 0:
                height, width = frame.shape[:2]
                fps = camera.get(cv2.CAP_PROP_FPS)
                fps = fps if 0 < fps <= 240 else 30
                raw = open_writer(stack, output / "raw.mp4", fps, (width, height))
                annotated = open_writer(stack, output / "annotated.mp4", fps, (width, height))
                print(f"Recording to {output}", flush=True)
            raw.write(frame)
            preview = model.annotate(frame, args.conf, frame_index=frame_index)
            annotated.write(preview)
            frame_index += 1
            cv2.imshow(title, preview)
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break


if __name__ == "__main__":
    main()
