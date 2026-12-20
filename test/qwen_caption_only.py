"""Reclassify the saved E0 captions without passing image data to Qwen."""
import argparse
import csv
import time
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from yolo_qwen_compare import latest_comparison, new_report
from qwen_verdict import PROMPT, DEVICE, QWEN_PATH, QUESTION, LABELS, OUTPUT, INPUT

RESULT = OUTPUT.with_name(INPUT.stem + "_verdict_caption_only.csv")
TEXT_QUESTION = QUESTION.replace("Check the image and your description.", "Use only the caption.")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", action="store_true")
    history = parser.parse_args().history
    result = RESULT.with_name(RESULT.stem + "_history.csv") if history else RESULT
    processor = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True)
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_PATH, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to(DEVICE).eval()
    comparison = latest_comparison()
    with comparison.open(encoding="utf-8-sig") as source, new_report(comparison.with_name(result.name)) as dest:
        writer = csv.writer(dest)
        writer.writerow(["frame","second","caption","raw","prediction","followup_s"])
        for row in csv.DictReader(source):
            if row["mode"] != "E0":
                continue
            start = time.perf_counter()
            prompt = f"Caption: {row['caption']}\n\n{TEXT_QUESTION}"
            messages = [{"role":"user","content":[{"type":"text","text":prompt}]}]
            if history:
                messages = [
                    {"role": role, "content": [{"type": "text", "text": value}]}
                    for role, value in [("user", PROMPT), ("assistant", row["caption"]), ("user", QUESTION)]
                ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor.tokenizer(text, return_tensors="pt").to(DEVICE)
            tokens = model.generate(**inputs, max_new_tokens=12, do_sample=False)
            raw = processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            label = LABELS.get(raw.strip(" *").partition(".")[0].strip().upper(), "INVALID")
            writer.writerow([row["frame"],row["second"],row["caption"],raw,label,round(time.perf_counter()-start,3)])
            print(row["second"], raw, flush=True)


if __name__ == "__main__":
    main()
