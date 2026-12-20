"""Show real/fake fire predictions from a webcam. Press Q or Esc to quit."""

import argparse

import cv2
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

from modules.detect_regions import WEIGHTS
from modules.model import DINO_PATH, load_classifier


CLASSIFICATION_THRESHOLD = 0.70


class FireClassifier:
    def __init__(self, device, checkpoint=None):
        self.device = device
        backbone, head, self.size, self.labels = load_classifier(checkpoint if checkpoint is not None else DINO_PATH)
        self.head = head.to(device)
        self.backbone = backbone.to(device)
        self.detector = YOLO(str(WEIGHTS))

    @torch.inference_mode()
    def annotate(self, frame, conf=0.25):
        result = self.detector.predict(
            frame, device=self.device, imgsz=320, rect=False,
            classes=[0], conf=conf, verbose=False,
        )[0]
        boxes = result.boxes
        if not len(boxes):
            return frame

        # The classifier was trained on the entire stretched RGB frame.
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensor = to_tensor(image.resize((self.size, self.size))).unsqueeze(0).to(self.device)
        features = self.backbone(tensor)
        batch = [level.expand(len(boxes), -1, -1, -1) for level in features]
        logits = self.head(batch, boxes.xyxyn.to(self.device))
        scores, indices = logits.softmax(1).max(1)
        keep = scores >= CLASSIFICATION_THRESHOLD

        for box, index, score in zip(
            boxes.xyxy[keep].int().tolist(), indices[keep].tolist(), scores[keep].tolist()
        ):
            x, y, right, bottom = box
            label = self.labels[index]
            color = (0, 60, 255) if label == "real" else (255, 200, 0)
            cv2.rectangle(frame, (x, y), (right, bottom), color, 2)
            text = f"{label.upper()} {score:.1%}"
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
            left = max(0, min(x, frame.shape[1] - width - 8))
            top = max(0, y - 28)
            cv2.rectangle(frame, (left, top), (left + width + 8, top + 28), color, -1)
            cv2.putText(frame, text, (left + 4, top + 21), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 0, 0), 2, cv2.LINE_AA)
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
    parser.add_argument("--checkpoint", help="Classifier weights (default: models/relation_dinov2_best.pt)")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    model = FireClassifier(args.device, args.checkpoint)
    camera = cv2.VideoCapture(args.camera)
    title = "Fire classification - Q to quit"
    try:
        if not camera.isOpened():
            raise SystemExit(f"Cannot open camera {args.camera}. Check camera permissions or --camera.")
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


if __name__ == "__main__":
    main()
