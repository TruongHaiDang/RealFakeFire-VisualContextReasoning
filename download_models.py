"""Prepare the local weights used for image and webcam inference."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from modules.features import MODELS, QWEN, ensure_minilm
from modules.detect_regions import WEIGHTS
from huggingface_hub import snapshot_download
import requests

URL = "https://github.com/Supakorn289/fire-smoke-detection-r3e6/releases/download/v1.0.0-r3e6/fire_smoke_r3_e6_final.pt"
SHA256 = "49dc0464d99a6c250cf3c3e305d4149c3d4ce3ee354d9d7a5ae1cb8c53a22183"


def verify(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise SystemExit(f"Unexpected YOLO checksum. Move {path} aside and retry.")


def detector():
    if WEIGHTS.exists():
        verify(WEIGHTS)
        return
    MODELS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as folder:
        temp = Path(folder) / WEIGHTS.name
        with requests.get(URL, stream=True, timeout=90) as response:
            response.raise_for_status()
            response.raw.decode_content = True
            with temp.open("wb") as output:
                shutil.copyfileobj(response.raw, output)
        verify(temp)
        temp.replace(WEIGHTS)


if __name__ == "__main__":
    detector()
    ensure_minilm()
    snapshot_download(
        "Qwen/Qwen3-VL-2B-Instruct",
        revision="89644892e4d85e24eaac8bacfd4f463576704203",
        local_dir=QWEN,
        allow_patterns=["*.json", "merges.txt", "model.safetensors"],
    )
    print("Models ready:", MODELS)
