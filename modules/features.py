import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
os.environ["HF_HOME"] = str(MODELS / "hf")
QWEN = MODELS / "Qwen3-VL-2B-Instruct"
MINI = MODELS / "all-MiniLM-L6-v2"
STORE = MODELS / "experiments/a_caption"
PROMPT = (
    "Describe the visible flame, its source and its location in one short English sentence. "
    "If it appears on a display, identify the device. Distinguish displayed objects from physical ones. "
    "If there is no visible flame, say 'No visible flame.'"
)
QUESTION = """Is any visible flame produced by combustion happening here and now in the physical scene being filmed?
Answer with exactly one label:
PHYSICAL: At least one visible flame comes from combustion in this scene.
IMITATION: A flame is visible, but every apparent flame is a depiction or imitation, regardless of how it was created.
NO_FIRE: No flame or flame-like depiction or imitation is visible."""
DIRECT = {"PHYSICAL": "REAL", "IMITATION": "FAKE", "NO_FIRE": "NO_FIRE"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def revision(folder):
    files = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix in {".json", ".txt", ".safetensors"}
    )
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode())
        with p.open("rb") as stream:
            h.update(hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def cached(kind, config, content, compute):
    key = digest(json.dumps([config, content], sort_keys=True).encode())
    path = STORE / "cache" / kind / (key + ".json")
    if not path.exists():
        start = time.perf_counter()
        value = compute()
        save(path, {"value": value, "seconds": time.perf_counter() - start})
    return json.loads(path.read_text())


def ensure_minilm():
    files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    ]
    if not all((MINI / name).is_file() for name in files):
        from huggingface_hub import snapshot_download

        snapshot_download(
            "sentence-transformers/all-MiniLM-L6-v2",
            revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            local_dir=MINI,
            allow_patterns=files,
        )


class Features:
    def __init__(self, device, visual=True):
        import torch
        import transformers

        if visual and not (QWEN / "model.safetensors").is_file():
            raise SystemExit("Missing Qwen weights. Run python download_models.py")
        self.device = device
        self.visual = {
            "model": QWEN.name,
            "revision": revision(QWEN) if visual else None,
            "device": device,
            "transformers": transformers.__version__,
            "torch": str(torch.__version__),
            "preprocess": "RGB thumbnail 1024 E0",
            "greedy": True,
            "prompt": PROMPT,
            "tokens": 64,
        }
        self.model = self.encoder = None
        self.text = None

    def generate(self, path, direct=False, refresh=False):
        import torch
        from PIL import Image

        config = (
            dict(self.visual, prompt=QUESTION, tokens=12) if direct else self.visual
        )

        def run():
            if self.model is None:
                from transformers import AutoModelForImageTextToText, AutoProcessor

                self.processor = AutoProcessor.from_pretrained(
                    QWEN, local_files_only=True
                )
                dtype = torch.float32 if self.device == "cpu" else torch.float16
                self.model = (
                    AutoModelForImageTextToText.from_pretrained(
                        QWEN,
                        local_files_only=True,
                        dtype=dtype,
                        attn_implementation="sdpa",
                    )
                    .eval()
                    .requires_grad_(False)
                    .to(self.device)
                )
            im = (
                path.copy()
                if isinstance(path, Image.Image)
                else Image.open(path).convert("RGB")
            )
            im.thumbnail((1024, 1024))
            content = [{"type": "image"}, {"type": "text", "text": config["prompt"]}]
            prompt = self.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.processor(text=prompt, images=[im], return_tensors="pt").to(
                self.device, dtype=self.model.dtype
            )
            with torch.inference_mode():
                options = {}
                if config.get("single_sentence"):
                    # Stop at the first sentence without altering greedy decoding.
                    options["eos_token_id"] = list(
                        dict.fromkeys(
                            [
                                self.processor.tokenizer.eos_token_id,
                                *self.processor.tokenizer.encode(
                                    ".", add_special_tokens=False
                                ),
                            ]
                        )
                    )
                out = self.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=config["tokens"],
                    **options,
                )
            return self.processor.decode(
                out[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
            ).strip()

        if refresh or isinstance(path, Image.Image):
            return run()
        return cached(
            "direct" if direct else "caption", config, digest(path.read_bytes()), run
        )

    def encoder_config(self):

        if self.text is None:
            ensure_minilm()
            self.text = {
                "model": MINI.name,
                "revision": revision(MINI),
                "pool": "masked mean L2 256",
                "transformers": self.visual["transformers"],
                "device": "cpu",
            }

        return self.text

    def encode_batch(self, captions):
        import torch

        self.encoder_config()
        if self.encoder is None:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(MINI, local_files_only=True)
            self.encoder = (
                AutoModel.from_pretrained(MINI, local_files_only=True)
                .eval()
                .requires_grad_(False)
            )
        inputs = self.tokenizer(
            captions, padding=True, return_tensors="pt", truncation=True, max_length=256
        )
        with torch.inference_mode():
            mask = inputs.attention_mask.unsqueeze(-1)
            h = self.encoder(**inputs).last_hidden_state
            return torch.nn.functional.normalize(
                (h * mask).sum(1) / mask.sum(1)
            ).tolist()

    def embed(self, caption):
        self.encoder_config()
        return cached(
            "embedding", self.text, caption, lambda: self.encode_batch([caption])[0]
        )
