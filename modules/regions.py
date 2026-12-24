"""Localize flame candidates and describe each in its original scene."""

from PIL import Image, ImageDraw
from ultralytics import YOLO
from .detect_regions import WEIGHTS
from .classifiers import predict

PROMPT = (
    "Inspect the whole image around the green rectangle for boundaries of a display, printed surface, projection or visual effect. "
    "Describe the flame in a single phrase of at most 12 words. "
    "If the flame and its source are outside such media, name only the burning source. "
    "If a medium contains the flame and its source, name that medium first. "
    "Ignore objects in the background. Do not mention the green rectangle. "
    "If no flame is visible in the rectangle, say 'No visible flame.'"
)


def detect(path, features, bundle):
    detector = YOLO(str(WEIGHTS))
    image = Image.open(path).convert("RGB")
    boxes = detector.predict(
        image,
        imgsz=320,
        rect=False,
        classes=[0],
        conf=0.25,
        device=features.device,
        verbose=False,
    )[0].boxes.cpu()
    detections = []
    for coords, confidence in zip(boxes.xyxy.tolist(), boxes.conf.tolist()):
        box = list(map(round, coords))
        result = classify_region(image, box, features, bundle)
        if result:
            detections.append(
                dict(bbox_xyxy=box, detector_confidence=confidence, **result)
            )
    return dict(image_size=image.size, detections=detections)


def classify_region(image, box, features, bundle, *, debug=False):
    features.visual = dict(
        features.visual, prompt=PROMPT, preprocess="RGB green box thumbnail 1024"
    )
    marked = image.copy()
    ImageDraw.Draw(marked).rectangle(
        box, outline="lime", width=max(2, max(image.size) // 512)
    )
    caption = features.generate(marked)
    if not caption.strip() or caption.lower().strip(" .") == "no visible flame":
        if debug:
            return dict(label=None, caption=caption, vector=None, scores=None)
        return None
    vector = features.encode_batch([caption])[0]
    label, scores = predict(bundle, [{"vector": vector}])[0]
    result = dict(label=label, caption=caption, classifier_input=caption, scores=scores)
    if debug:
        result["vector"] = vector
    return result
