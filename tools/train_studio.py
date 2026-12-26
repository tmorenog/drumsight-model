"""Train the shared DrumSight kit detector on Blender COCO datasets using PyTorch."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

LABELS = ["Kick", "Snare", "Rack tom", "Floor tom", "Hi-hat", "Ride", "Crash"]
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/synthetic-100-v1"


def samples(dataset):
    coco = json.loads((dataset / "train.json").read_text())
    names = {entry["id"]: entry["name"] for entry in coco["categories"]}
    required = ["kick_drum", "snare_drum", "rack_tom", "floor_tom", "hi_hat",
                "ride_cymbal", "crash_cymbal"]
    if any(names.get(i) != name for i, name in enumerate(required, start=1)):
        raise ValueError(f"{dataset} must use the Blender instrument category IDs 1–7")
    if not coco["images"]:
        raise ValueError(f"No training images in {dataset}")
    images, targets = [], []
    for im in coco["images"]:
        with Image.open(dataset / "images" / im["file_name"]) as image:
            images.append(np.array(image.convert("RGB").resize((128, 80), Image.Resampling.BILINEAR)))
        grid = torch.zeros(7, 5, 10, 16)
        for a in coco["annotations"]:
            if a["image_id"] != im["id"] or not 1 <= a["category_id"] <= 7:
                continue
            x, y, w, h = a["bbox"]
            u = (x + w / 2) * 16 / im["width"]
            v = (y + h / 2) * 10 / im["height"]
            grid[a["category_id"] - 1, :, int(v), int(u)] = torch.tensor(
                [1, u % 1, v % 1, w / im["width"], h / im["height"]])
        targets.append(grid)
    return torch.tensor(np.stack(images)).permute(0, 3, 1, 2).float() / 127.5 - 1, torch.stack(targets)


def augment(x, y):
    # Jitter the crop and rebuild the grid from transformed box centres.
    scale = .8 + .4 * torch.rand(len(x))
    shift = .24 * torch.rand(len(x), 2) - .12
    transform = torch.zeros(len(x), 2, 3)
    transform[:, 0, 0] = transform[:, 1, 1] = 1 / scale
    transform[:, :, 2] = -2 * shift / scale[:, None]
    grid = F.affine_grid(transform, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    b, c, row, col = y[:, :, 0].nonzero(as_tuple=True)
    boxes = y[b, c, :, row, col]
    u = (col + boxes[:, 1] - 8) * scale[b] + 8 + 16 * shift[b, 0]
    v = (row + boxes[:, 2] - 5) * scale[b] + 5 + 10 * shift[b, 1]
    keep = (u >= 0) & (u < 16) & (v >= 0) & (v < 10)
    boxes[:, 1], boxes[:, 2] = u % 1, v % 1
    boxes[:, 3:] *= scale[b, None]
    out = torch.zeros_like(y)
    out[b[keep], c[keep], :, v[keep].long(), u[keep].long()] = boxes[keep]
    return x, out


def train(epochs, datasets):
    torch.manual_seed(41)
    torch.set_num_threads(3)
    batches = [samples(d) for d in datasets]
    images, targets = (torch.cat(tensors) for tensors in zip(*batches))
    print(f"Training on {len(images)} images", flush=True)
    layers = []
    for inputs, outputs, stride in [(3, 16, 2), (16, 24, 2), (24, 40, 2),
                                    (40, 48, 1), (48, 48, 1), (48, 48, 1)]:
        layers.extend([nn.Conv2d(inputs, outputs, 3, stride, 1),
                       nn.BatchNorm2d(outputs), nn.ReLU()])
    model = nn.Sequential(*layers, nn.Conv2d(48, 35, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(epochs):
        for idx in torch.randperm(len(images)).split(20):
            x, y = augment(images[idx], targets[idx])
            if torch.rand(()) < .5:
                x, y = x.flip(3), y.flip(4)
                y[:, :, 1] = 1 - y[:, :, 1]
            x = x + torch.randn(len(x), 3, 1, 1) * .09
            pred = model(x).reshape_as(y)
            mask = y[:, :, 0].bool()
            scores = pred[:, :, 0]
            # Focal loss reduces the contribution of easy background cells.
            ce = F.binary_cross_entropy_with_logits(scores, mask.float(), reduction="none")
            loss = (ce * (scores.sigmoid() - mask.float()).square()).sum() / mask.sum()
            errors = (pred[:, :, 1:].sigmoid() - y[:, :, 1:]).abs()
            loss += (errors[:, :, :2].sum(2) + 5 * errors[:, :, 2:].sum(2))[mask].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 20 == 0:
            print(epoch, loss.item(), flush=True)
    model.eval()
    # Fold batch normalization into the convolution for plain JS inference.
    convs = [torch.nn.utils.fuse_conv_bn_eval(model[i], model[i+1])
             for i in range(0, len(layers), 3)] + [model[-1]]
    def values(t):
        return [round(v, 6) for v in t.detach().flatten().tolist()]
    return {"labels": LABELS, "layers": [
        dict(size=c.kernel_size[0], stride=c.stride[0], weights=values(c.weight),
             bias=values(c.bias)) for c in convs]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--extra", type=Path, action="append", default=[],
                        help="Additional training-only COCO directory with Blender category IDs")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    model = train(args.epochs, [DATA, *args.extra])
    args.output.write_text(json.dumps(model, separators=(",", ":")) + "\n")
