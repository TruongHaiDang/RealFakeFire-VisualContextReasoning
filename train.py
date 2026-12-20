"""Train the region classifier. Labels: 0 real, 1 fake."""

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

from modules.detect_regions import DATA
from modules.model import DINO, DINO_PATH, IMAGE_SIZE, DinoEncoder, RelationHead


class Regions(Dataset):
    def __init__(self, split, size=IMAGE_SIZE[DINO]):
        self.size = size
        self.train = split == "train"
        self.rows = [
            r
            for r in map(json.loads, (DATA / "manifest.jsonl").read_text().splitlines())
            if r["split"] == split
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        im = Image.open(DATA / row["path"]).convert("RGB").resize((self.size, self.size))
        x, y, r, b = row["box"]
        if self.train:
            if random.random() < 0.5:
                im = ImageOps.mirror(im)
                x, r = 1 - r, 1 - x
            if random.random() < 0.25:
                w, h = self.size // 4, self.size * 3 // 8
                u, v = random.randrange(self.size - w), random.randrange(self.size - h)
                if u + w < x * self.size or u > r * self.size or v + h < y * self.size or v > b * self.size:
                    ImageDraw.Draw(im).rectangle(
                        (u, v, u + w, v + h), fill=(random.randint(40, 190),) * 3
                    )
        return (
            to_tensor(im),
            torch.tensor([x, y, r, b]),
            row["label"],
            row["path"],
            row["kind"],
        )


def epoch(loader, backbone, head, device, optimizer=None, steps=0):
    head.train(optimizer is not None)
    counts = torch.zeros(2, 2, dtype=torch.long)
    pairs = {}
    total = 0
    with torch.set_grad_enabled(optimizer is not None):
        for step, (images, boxes, labels, paths, kinds) in enumerate(loader, 1):
            features = backbone(images.to(device))
            logits = head(features, boxes.to(device))
            loss = torch.nn.functional.cross_entropy(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            pred = logits.argmax(1).cpu()
            total += loss.item() * len(labels)
            counts += torch.bincount(labels * 2 + pred, minlength=4).reshape(2, 2)
            for p, k, ok in zip(paths, kinds, (pred == labels).tolist()):
                if k == "simulated":
                    pairs.setdefault(p, []).append(ok)
            if step == steps:
                break
    complete = [all(v) for v in pairs.values() if len(v) == 2]
    recall = counts.diag() / counts.sum(1).clamp_min(1)
    return {
        "loss": total / int(counts.sum()),
        "balanced_accuracy": recall.mean().item(),
        "confusion": counts.tolist(),
        "pair_accuracy": sum(complete) / len(complete) if complete else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--patience", type=int, default=5,
        help="Stop after this many epochs without higher validation balanced accuracy (0 disables)",
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    parser.add_argument(
        "--out", type=Path, default=DINO_PATH
    )
    parser.add_argument(
        "--steps", type=int, default=0, help="Limit train batches for smoke testing"
    )
    args = parser.parse_args()
    if args.patience < 0:
        parser.error("--patience must be non-negative")
    random.seed(42)
    torch.manual_seed(42)
    backbone = DinoEncoder().to(args.device).eval()
    head = RelationHead(encoder=DINO).to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    loaders = {
        s: DataLoader(Regions(s), batch_size=args.batch, shuffle=s == "train")
        for s in ("train", "val", "test")
    }
    best = -1
    best_epoch = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for i in range(args.epochs):
        train = epoch(
            loaders["train"], backbone, head, args.device, optimizer, args.steps
        )
        val = epoch(loaders["val"], backbone, head, args.device)
        print(i + 1, "train", train, "val", val, flush=True)
        if val["balanced_accuracy"] > best:
            best = val["balanced_accuracy"]
            best_epoch = i + 1
            torch.save(
                {
                    "encoder": DINO,
                    "head": head.state_dict(),
                    "epoch": i + 1,
                    "val": val,
                    "labels": ["real", "fake"],
                },
                args.out,
            )
        elif args.patience and i + 1 - best_epoch >= args.patience:
            print(
                f"Early stopping at epoch {i + 1}. Best epoch {best_epoch}, "
                f"validation balanced accuracy {best:.4f}",
                flush=True,
            )
            break
    head.load_state_dict(
        torch.load(args.out, map_location=args.device, weights_only=True)["head"]
    )
    print("test", epoch(loaders["test"], backbone, head, args.device))


if __name__ == "__main__":
    main()
