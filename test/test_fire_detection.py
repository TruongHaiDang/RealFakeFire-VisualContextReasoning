"""Save YOLO detections from a webcam or video file. Press Q or Esc to quit."""

import argparse
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/fire_smoke_r3_e6_final.pt"
WINDOW = "Fire and smoke | Q or Esc to quit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--video", type=Path, help="Input video file")
    inputs.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    model = YOLO(str(MODEL))
    print("Classes:", model.names)
    source = str(args.video.expanduser()) if args.video else args.camera
    capture = cv2.VideoCapture(source)
    writer = None
    try:
        if not capture.isOpened():
            raise SystemExit(f"Cannot open input: {source}")
        while True:
            ok, frame = capture.read()
            if not ok:
                if args.video and writer is not None:
                    break
                raise SystemExit(f"Cannot read a frame from {source}")
            if writer is None:
                output = ROOT / "dataset" / f"yolo_{datetime.now():%Y%m%d_%H%M%S_%f}"
                output.mkdir(parents=True)
                path = output / "annotated.mp4"
                height, width = frame.shape[:2]
                fps = capture.get(cv2.CAP_PROP_FPS)
                fps = fps if 0 < fps <= 240 else 30
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise SystemExit(f"Cannot record to {path}")
                print(f"Recording to {path}", flush=True)
            result = model.predict(frame, conf=args.conf, verbose=False)[0]
            preview = result.plot()
            writer.write(preview)
            cv2.imshow(WINDOW, preview)
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if writer is not None:
            writer.release()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
