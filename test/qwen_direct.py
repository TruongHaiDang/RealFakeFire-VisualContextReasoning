"""Ask Qwen about each full frame independently."""
import csv

import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from yolo_qwen_compare import DEVICE, INPUT, OUTPUT, QWEN_PATH, views, new_report

QUESTION = """Is any visible flame produced by combustion happening here and now in the physical scene being filmed?
Answer with exactly one label:
PHYSICAL: At least one visible flame comes from combustion in this scene.
IMITATION: A flame is visible, but every apparent flame is a depiction or imitation, regardless of how it was created.
NO_FIRE: No flame or flame-like depiction or imitation is visible."""
LABELS = {"PHYSICAL": "REAL", "IMITATION": "FAKE", "NO_FIRE": "NO_FIRE"}


@torch.inference_mode()
def main():
    processor = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True)
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_PATH, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to(DEVICE).eval()
    content = [{"type": "image"}, {"type": "text", "text": QUESTION}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
    cap = cv2.VideoCapture(str(INPUT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        raise ValueError(INPUT)
    print(DEVICE, QUESTION, flush=True)
    try:
        with new_report(OUTPUT.with_name(INPUT.stem + "_direct.csv")) as file:
            writer = csv.writer(file)
            writer.writerow(["frame", "second", "raw", "prediction"])
            for index in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
                if not cap.grab():
                    raise RuntimeError(index)
                if index % round(fps):
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError(index)
                images = views(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), "E0", None)
                inputs = processor(text=prompt, images=images, return_tensors="pt").to(DEVICE, dtype=dtype)
                tokens = model.generate(**inputs, max_new_tokens=12, do_sample=False)
                raw = processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                label = LABELS.get(raw.partition(":")[0].strip(" *.").upper(), "INVALID")
                writer.writerow([index, index / fps, raw, label])
                file.flush()
                print(index, raw, flush=True)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
