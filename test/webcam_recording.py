"""Record raw webcam frames while previewing fire predictions. Q or Esc stops recording."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import CLASSIFICATION_THRESHOLD, FireClassifier  # noqa: E402
from modules.model import DINO_PATH  # noqa: E402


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
    parser.add_argument("--checkpoint", type=Path, default=DINO_PATH, help="Classifier weights (default: %(default)s)")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    model = FireClassifier(args.device, args.checkpoint)
    camera = cv2.VideoCapture(args.camera)
    title = f"Fire classification >= {CLASSIFICATION_THRESHOLD:.0%} - Recording - Q to quit"
    writer = None
    try:
        if not camera.isOpened():
            raise SystemExit(f"Cannot open camera {args.camera}. Check camera permissions or --camera.")
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Cannot read webcam frame.")
            if writer is None:
                output = ROOT / "dataset" / f"webcam_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
                output.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                fps = camera.get(cv2.CAP_PROP_FPS)
                writer = cv2.VideoWriter(
                    str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                    fps if 0 < fps <= 240 else 30, (width, height),
                )
                if not writer.isOpened():
                    raise SystemExit(f"Cannot record to {output}")
                print(f"Recording to {output}", flush=True)
            # annotate draws directly on the frame, so save the camera image first.
            writer.write(frame)
            cv2.imshow(title, model.annotate(frame, args.conf))
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if writer is not None:
            writer.release()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
