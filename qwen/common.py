"""Shared helpers for the Qwen data pipeline (generate.py + label.py).

This path is an alternative to the Blender renderer (gen.py + tools/to_coco.py):
instead of ray-traced kits with exact object-index masks, it uses Qwen-Image to
synthesise drum-kit photos and Qwen3-VL to detect the instruments in them. The
labels are therefore *predicted boxes*, not ground truth, and the COCO
`segmentation` on this path is just the box rectangle (see box_to_rle). Keep the
class list in step with tools/to_coco.py.
"""
import hashlib
import json
import os

import numpy as np
from pycocotools import mask as mask_util

# Same order / ids as tools/to_coco.py (category_id = index + 1).
CATS = ["kick_drum", "snare_drum", "rack_tom", "floor_tom",
        "hi_hat", "ride_cymbal", "crash_cymbal", "drumstick", "drummer",
        "kick_pedal", "hi_hat_pedal"]
CAT_ID = {c: i + 1 for i, c in enumerate(CATS)}

# Classes a box detector is actually asked to find by default. Sticks and the
# drummer are thin / articulated and are left to pose/keypoint models, exactly
# as in tools/export_mediapipe.py.
INSTRUMENTS = ["kick_drum", "snare_drum", "rack_tom", "floor_tom",
               "hi_hat", "ride_cymbal", "crash_cymbal", "kick_pedal", "hi_hat_pedal"]


def supercategory(c):
    if "cymbal" in c or c == "hi_hat":
        return "cymbal"
    if c == "drumstick":
        return "stick"
    if c == "drummer":
        return "person"
    if c.endswith("_pedal"):
        return "pedal"
    return "drum"


def categories():
    """COCO `categories` list matching tools/to_coco.py."""
    cats = [dict(id=CAT_ID[c], name=c, supercategory=supercategory(c)) for c in CATS]
    cats[CATS.index("drumstick")].update(keypoints=["butt", "tip"], skeleton=[[1, 2]])
    return cats


# Free-text phrases Qwen3-VL tends to return, mapped onto the fixed class names.
# Matched against a lowercased, whitespace-normalised label; longer keys win so
# "hi hat pedal" beats "hi hat". Anything unmatched is dropped by label.py.
SYNONYMS = {
    "kick drum": "kick_drum", "kick": "kick_drum", "bass drum": "kick_drum",
    "bass drum pedal": "kick_pedal", "kick pedal": "kick_pedal",
    "kick drum pedal": "kick_pedal", "bass pedal": "kick_pedal",
    "beater": "kick_pedal", "foot pedal": "kick_pedal",
    "snare": "snare_drum", "snare drum": "snare_drum",
    "rack tom": "rack_tom", "mounted tom": "rack_tom", "tom": "rack_tom",
    "tom tom": "rack_tom", "high tom": "rack_tom", "mid tom": "rack_tom",
    "floor tom": "floor_tom", "low tom": "floor_tom",
    "hi hat": "hi_hat", "hihat": "hi_hat", "hi-hat": "hi_hat",
    "hi hat cymbals": "hi_hat", "hats": "hi_hat",
    "hi hat pedal": "hi_hat_pedal", "hihat pedal": "hi_hat_pedal",
    "hi-hat pedal": "hi_hat_pedal", "hat pedal": "hi_hat_pedal",
    "ride": "ride_cymbal", "ride cymbal": "ride_cymbal",
    "crash": "crash_cymbal", "crash cymbal": "crash_cymbal",
    "cymbal": "crash_cymbal",
    "drumstick": "drumstick", "stick": "drumstick", "drum stick": "drumstick",
    "drummer": "drummer", "player": "drummer", "person": "drummer",
    "musician": "drummer",
}


def normalise_label(raw):
    """Map a model label string to a class name, or None if unknown."""
    key = " ".join(str(raw).lower().replace("_", " ").replace("-", " ").split())
    if key in SYNONYMS:
        return SYNONYMS[key]
    # Fall back to the longest synonym phrase contained in the label.
    best = None
    for phrase, cls in SYNONYMS.items():
        if phrase in key and (best is None or len(phrase) > len(best[0])):
            best = (phrase, cls)
    return best[1] if best else None


def clamp_box(x1, y1, x2, y2, w, h):
    """Order, clip to the image and return [x, y, width, height] (floats)."""
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0.0, min(float(x1), w))
    x2 = max(0.0, min(float(x2), w))
    y1 = max(0.0, min(float(y1), h))
    y2 = max(0.0, min(float(y2), h))
    return [x1, y1, x2 - x1, y2 - y1]


def box_to_rle(bbox, w, h):
    """Compressed COCO RLE for a filled rectangle, so tools/overlay.py (which
    decodes `segmentation`) works. On the Qwen path the mask IS the box."""
    x, y, bw, bh = bbox
    m = np.zeros((h, w), dtype=np.uint8, order="F")
    x0, y0 = int(round(x)), int(round(y))
    x1, y1 = int(round(x + bw)), int(round(y + bh))
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1
    rle = mask_util.encode(m)
    rle["counts"] = rle["counts"].decode()
    return rle


def split_of(key, fr):
    """Deterministic train/val/test split, same hashing style as to_coco.py.
    `key` groups images that must not be split apart (here, the image id)."""
    h = int(hashlib.md5(f"qwen{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < fr[0] else ("val" if h < fr[0] + fr[1] else "test")


def empty_coco():
    return {s: dict(images=[], annotations=[], categories=categories())
            for s in ("train", "val", "test")}


def write_dataset(out_dir, coco, layout, img_src_dir):
    """Write {split}.json, {split}_layout.jsonl, stats.json and an images link,
    mirroring tools/to_coco.py so the same consumers read it."""
    os.makedirs(out_dir, exist_ok=True)
    link = os.path.join(out_dir, "images")
    if not os.path.exists(link):
        os.symlink(os.path.abspath(img_src_dir), link)
    stats = {}
    for s, d in coco.items():
        with open(os.path.join(out_dir, f"{s}.json"), "w") as f:
            json.dump(d, f)
        with open(os.path.join(out_dir, f"{s}_layout.jsonl"), "w") as f:
            for r in layout.get(s, []):
                f.write(json.dumps(r) + "\n")
        per = dict(images=len(d["images"]), empty=0, **{c: 0 for c in CATS})
        id2name = {c["id"]: c["name"] for c in d["categories"]}
        seen = set()
        for a in d["annotations"]:
            per[id2name[a["category_id"]]] += 1
            seen.add(a["image_id"])
        per["empty"] = len(d["images"]) - len(seen)
        stats[s] = per
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    return stats
