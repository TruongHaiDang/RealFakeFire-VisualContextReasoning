"""Describe one image or sample a video with the local Qwen model."""

import argparse
from pathlib import Path
import sys

import cv2
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.features import Features

PROMPT = (
    "Describe the scene in one short sentence. What is being held? "
    "If a screen is visible, describe what is displayed on it separately "
    "from the objects outside it. Mention any visible flame and its location."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    args = parser.parse_args()
    if (
        not args.input.is_file()
        or not args.interval > 0
        or (args.max_frames is not None and args.max_frames < 1)
    ):
        parser.error("Provide an existing file and positive sampling parameters")
    device = args.device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    features = Features(device)
    features.visual["prompt"] = PROMPT
    if cv2.haveImageReader(str(args.input)):
        with Image.open(args.input) as image:
            print(features.generate(image.convert("RGB")))
        return
    video = cv2.VideoCapture(str(args.input))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not fps > 0:
            parser.error("Cannot determine video frame rate")
        step = max(1, round(fps * args.interval))
        index = 0
        while args.max_frames is None or index < args.max_frames * step:
            ok, frame = video.read()
            if not ok:
                if not index:
                    parser.error("Cannot read video")
                break
            if index % step == 0:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                print(f"{index / fps:.2f}s", features.generate(image), flush=True)
            index += 1
    finally:
        video.release()


if __name__ == "__main__":
    main()
