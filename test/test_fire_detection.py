"""Run live fire and smoke detection. Press Q or Esc to quit."""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL = Path(__file__).resolve().parents[1] / "models/fire_smoke_r3_e6_final.pt"
WINDOW = "Fire and smoke | Q or Esc to quit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    model = YOLO(str(MODEL))
    print("Classes:", model.names)
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise SystemExit(f"Cannot open camera {args.camera}. Check camera permissions or try --camera 1.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Cannot read a frame from the webcam.")
            result = model.predict(frame, conf=args.conf, verbose=False)[0]
            cv2.imshow(WINDOW, result.plot())
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
