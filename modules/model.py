"""Frozen YOLO pyramid and a box-conditioned relation classifier."""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO

from .detect_regions import WEIGHTS


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        net = YOLO(str(WEIGHTS)).model
        self.levels = net.model[-1].f
        self.layers = net.model[:-1].requires_grad_(False).eval()
        self.save = net.save

    @torch.no_grad()
    def forward(self, x):
        outputs = []
        for layer in self.layers:
            if layer.f != -1:
                if isinstance(layer.f, int):
                    x = outputs[layer.f]
                else:
                    x = [x if i == -1 else outputs[i] for i in layer.f]
            x = layer(x)
            outputs.append(x if layer.i in self.save else None)
        return [outputs[i] for i in self.levels]


class RelationHead(nn.Module):
    def __init__(self, dim=128, tokens=8):
        super().__init__()
        self.project = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in (128, 256, 512))
        self.position = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.queries = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)
        self.local = nn.Linear(9 * dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.reason = nn.TransformerEncoderLayer(dim, 4, dim * 2, batch_first=True)
        self.classifier = nn.Linear(dim, 2)

    def forward(self, features, boxes, debug=False):
        # Normalized xyxy, one target per batch item. Reuse features for multiple targets.
        center = (boxes[:, :2] + boxes[:, 2:]) / 2
        size = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0.001)
        levels = [layer(x) for layer, x in zip(self.project, features)]
        axis = torch.linspace(-0.4, 0.4, 3, device=boxes.device)
        offsets = torch.cartesian_prod(axis, axis).reshape(1, 3, 3, 2)
        grid = center[:, None, None] + offsets * size[:, None, None]
        roi = F.grid_sample(levels[0], grid * 2 - 1, align_corners=False)
        query = self.queries + self.local(roi.flatten(1))[:, None]
        side = levels[1].size(-1)
        ctx = (
            F.avg_pool2d(levels[0], 2) + levels[1] + F.interpolate(levels[2], size=side)
        )
        axis = (torch.arange(side, device=boxes.device) + 0.5) / side
        xy = torch.cartesian_prod(axis, axis).flip(1)
        delta = xy[None] - center[:, None]
        pos = torch.cat((delta, (delta / size[:, None]).clamp(-5, 5)), dim=-1)
        ctx = self.norm(ctx.flatten(2).transpose(1, 2) + self.position(pos))
        rel, attn = self.cross(query, ctx, ctx, need_weights=debug)
        tokens = self.reason(query + rel)
        logits = self.classifier(tokens.mean(1))
        if debug:
            return logits, tokens, attn.unflatten(-1, (side, side))
        return logits
