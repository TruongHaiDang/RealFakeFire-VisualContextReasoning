"""Continue the saved E0 conversation with the same image and a verdict question."""
import csv
import time
import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from yolo_qwen_compare import INPUT, OUTPUT, DEVICE, QWEN_PATH, PROMPT, views, latest_comparison, new_report

QUESTION = """Check the image and your description. Where is the flame relative to the camera?
A recording of an actual fire played on a screen does not count as a physically present flame.
The origin or realism of the displayed content is irrelevant.
A. A flame is physically present in the camera's environment outside any display or print.
B. A flame is visible only within displayed or printed content.
C. No flame is visible anywhere, including on screens or in print.
Answer only A, B or C."""
LABELS = {"A": "REAL", "B": "FAKE", "C": "NO_FIRE"}
RESULT = OUTPUT.with_name(INPUT.stem + "_verdict_presence.csv")


@torch.inference_mode()
def main():
    source = latest_comparison()
    with source.open(encoding="utf-8-sig") as f:
        rows = {int(r["frame"]): r for r in csv.DictReader(f) if r["mode"] == "E0"}
    processor = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True)
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_PATH, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to(DEVICE).eval()
    cap = cv2.VideoCapture(str(INPUT))
    try:
        with RESULT.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["frame","second","caption","raw","prediction","followup_s"])
            for index in range(max(rows)+1):
                if not cap.grab():
                    raise RuntimeError(index)
                if index not in rows:
                    continue
                row = rows[index]
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError(index)
                start = time.perf_counter()
                images = views(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), "E0", None)
                messages = [
                    {"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT}]},
                    {"role":"assistant","content":[{"type":"text","text":row["caption"]}]},
                    {"role":"user","content":[{"type":"text","text":QUESTION}]},
                ]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=text, images=images, return_tensors="pt").to(DEVICE, dtype=dtype)
                tokens = model.generate(**inputs, max_new_tokens=12, do_sample=False)
                raw = processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                # Qwen sometimes repeats the selected option after the letter.
                choice = raw.strip(" *").partition(".")[0].strip().upper()
                label = LABELS.get(choice, "INVALID")
                writer.writerow([index,row["second"],row["caption"],raw,label,round(time.perf_counter()-start,3)])
                f.flush()
                print(row["second"], raw, flush=True)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
