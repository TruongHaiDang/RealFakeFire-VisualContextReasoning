"""Export attention maps and token ablation scores for one manifest row."""

import argparse

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from train import DATA, Pyramid, Regions, RelationHead

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DATA.parent / "models/relation_best.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out", default="attention.jpg")
    args = parser.parse_args()
    data = Regions(args.split)
    image, box, label, path, kind = data[args.index]
    head = RelationHead().eval()
    head.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)["head"]
    )
    with torch.no_grad():
        logits, tokens, maps = head(Pyramid()(image[None]), box[None], debug=True)
        others = (tokens.sum(1, keepdim=True) - tokens) / (tokens.size(1) - 1)
        print(path, kind, "label", label, "P(fake)", logits.softmax(-1)[0, 1].item())
        print(
            "P(fake) omitting each final token",
            head.classifier(others).softmax(-1)[0, :, 1].tolist(),
        )
        canvas = Image.new("RGB", (1280, 640))
        for i, m in enumerate(maps[0]):
            alpha = to_pil_image(m / m.max().clamp_min(1e-8)).resize((320, 320))
            overlay = to_pil_image(image)
            overlay.paste((255, 40, 0), (0, 0, 320, 320), alpha)
            canvas.paste(overlay, (320 * (i % 4), 320 * (i // 4)))
        canvas.save(args.out)
