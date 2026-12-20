"""Compare four views of the same sampled frames using local weights."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import csv
import time

import cv2
from PIL import Image, ImageDraw
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "dataset/webcam_20261219_170458_832263.mp4"
OUTPUT = ROOT / "reports" / (INPUT.stem + "_comparison.csv")
YOLO_PATH = ROOT / "models/fire_smoke_r3_e6_final.pt"
QWEN_PATH = ROOT / "models/Qwen3-VL-2B-Instruct"
INTERVAL = 1.0
CONF = 0.25
MAX_SIDE = 1024
MAX_NEW_TOKENS = 64
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
PROMPT = (
    "Describe the visible flame, its source and its location in one short English sentence. "
    "If it appears on a display, identify the device. Distinguish displayed objects from physical ones. "
    "If there is no visible flame, say 'No visible flame.'"
)
VIEWS = {
    "E0": "",
    "E1": "The green box marks a possible flame. ",
    "E2": "The second image is a context crop of the first image around a possible flame. ",
    "E3": "Images 2 and 3 are a close-up and a wider crop of the same possible flame in image 1. ",
}


def latest_comparison():
    candidates = OUTPUT.parent.glob("????????_??????_??????/" + OUTPUT.name)
    source = max(candidates, default=OUTPUT)
    print("Input CSV:", source, flush=True)
    return source


@contextmanager
def new_report(path):
    # Keep the original run intact and publish only completed CSVs.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if path == OUTPUT:
        path = path.parent / stamp / path.name
    elif path.exists():
        path = path.with_name(f"{path.stem}_{stamp}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".csv.partial")
    print("Output CSV:", path, flush=True)
    with partial.open("x", newline="", encoding="utf-8-sig") as file:
        yield file
    partial.rename(path)


def crop(image, box, scale):
    x, y, r, b = box
    side = round(max(r-x, b-y)*scale)
    w, h = min(side, image.width), min(side, image.height)
    left = max(0, min((x+r-w)//2, image.width-w))
    top = max(0, min((y+b-h)//2, image.height-h))
    return image.crop((left, top, left+w, top+h))


def views(image, mode, box):
    full = image.copy()
    if mode == "E1":
        ImageDraw.Draw(full).rectangle(box, outline="lime", width=4)
    full.thumbnail((MAX_SIDE, MAX_SIDE))
    images = [full]
    if mode == "E3":
        images.append(crop(image, box, 2))
    if mode in ("E2", "E3"):
        context = crop(image, box, 6)
        context.thumbnail((MAX_SIDE, MAX_SIDE))
        images.append(context)
    return images


@torch.inference_mode()
def caption(model, processor, images, mode):
    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": VIEWS[mode] + PROMPT})
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=images, return_tensors="pt").to(DEVICE, dtype=model.dtype)
    tokens = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    detector = YOLO(str(YOLO_PATH))
    assert detector.names[0] == "fire"
    processor = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True)
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_PATH, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to(DEVICE).eval()
    cap = cv2.VideoCapture(str(INPUT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        raise ValueError(INPUT)
    step = max(1, round(fps * INTERVAL))
    print(DEVICE, INPUT, flush=True)
    try:
        with new_report(OUTPUT) as file:
            writer = csv.writer(file)
            writer.writerow(["frame","second","mode","confidence","box","yolo_s","vlm_s","total_s","status","caption"])
            index = -1
            while cap.grab():
                index += 1
                if index % step:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError(index)
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                start = time.perf_counter()
                boxes = detector.predict(frame, classes=[0], conf=CONF, verbose=False, max_det=1)[0].boxes
                box = boxes.xyxy[0].round().int().tolist() if len(boxes) else None
                score = round(float(boxes.conf[0]), 4) if box else None
                elapsed = time.perf_counter() - start
                for mode in VIEWS:
                    detect = elapsed if mode != "E0" else 0
                    skip = mode != "E0" and box is None
                    start = time.perf_counter()
                    result = "" if skip else caption(model, processor, views(image, mode, box), mode)
                    vlm = 0 if skip else time.perf_counter() - start
                    status = "no_detection" if skip else "generated"
                    writer.writerow([index, round(index/fps,3), mode, score if detect else None,
                                     box if detect else None, round(detect,4), round(vlm,4),
                                     round(detect+vlm,4), status, result])
                    file.flush()
                    print(index, mode, result or status, flush=True)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
