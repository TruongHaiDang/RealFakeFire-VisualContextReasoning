"""Burn one Qwen verdict per second into a video."""
import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from yolo_qwen_compare import DEVICE, QWEN_PATH, views

QUESTION = """Is any visible flame produced by combustion happening here and now in the physical scene being filmed?
Answer with exactly one label:
PHYSICAL: At least one visible flame comes from combustion in this scene.
IMITATION: A flame is visible, but every apparent flame is a depiction or imitation, regardless of how it was created.
NO_FIRE: No flame or flame-like depiction or imitation is visible."""


LABELS = {"PHYSICAL": "REAL", "IMITATION": "FAKE", "NO_FIRE": "NO_FIRE"}
COLORS = {"REAL": (75, 85, 255), "FAKE": (255, 205, 50), "NO_FIRE": (40, 230, 255)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path, help="Input video file")
    video = parser.parse_args().video.expanduser()
    if not video.is_file():
        parser.error(f"Video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps > 0:
            parser.error(f"Cannot read video or FPS: {video}")
        output = video.with_name(f"{video.stem}_qwen.mp4")
        number = 1
        while output.exists():
            output = video.with_name(f"{video.stem}_qwen_{number}.mp4")
            number += 1
        classify(cap, fps, output)
        print(f"Saved: {output}")
    finally:
        cap.release()


def subtitle(frame, text):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(height / 360, width / 420)
    thickness = max(1, round(scale * 2.5))
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = (width - tw) // 2, round(height * 0.90)
    pad = max(2, round(9 * scale))
    cv2.rectangle(frame, (x - 2 * pad, y - th - pad),
                  (x + tw + 2 * pad, y + baseline + pad // 2), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, COLORS[text], thickness, cv2.LINE_AA)


@torch.inference_mode()
def classify(cap, fps, output):
    processor = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True)
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_PATH, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to(DEVICE).eval()
    content = [{"type": "image"}, {"type": "text", "text": QUESTION}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No readable frames in video.")
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        if not writer.isOpened():
            raise SystemExit(f"Cannot write video: {output}")
        index = 0
        last_second = -1
        while ok:
            second = int(index / fps)
            if second != last_second:
                images = views(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), "E0", None)
                inputs = processor(text=prompt, images=images, return_tensors="pt").to(DEVICE, dtype=dtype)
                tokens = model.generate(**inputs, max_new_tokens=12, do_sample=False)
                raw = processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                key = raw.partition(":")[0].strip(" *.").upper()
                if key not in LABELS:
                    raise ValueError(f"Unexpected Qwen verdict at frame {index}: {raw!r}")
                label = LABELS[key]
                print(index, label, flush=True)
                last_second = second
            subtitle(frame, label)
            writer.write(frame)
            index += 1
            ok, frame = cap.read()
    finally:
        writer.release()


if __name__ == "__main__":
    main()
