"""Validate the entire training set after checkout. Run without python -O."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as masks

root = Path(__file__).resolve().parent
coco = json.loads((root / "train.json").read_text())
images = {i["id"]: i for i in coco["images"]}
names = {i["file_name"] for i in images.values()}
classes = {c["id"]: c["name"] for c in coco["categories"]}
assert len(images) == len(coco["images"]) == len(names) == 100
assert len({i["kit"] for i in images.values()}) == 100
assert names == {p.name for p in (root / "images").glob("*.jpg")}
layouts = [json.loads(line) for line in (root / "train_layout.jsonl").read_text().splitlines()]
assert len(layouts) == 100 and {i["image"] for i in layouts if i["text"]} == names
seen = set()
for name in sorted(names):
    path = root / "images" / name
    rgb = cv2.imread(str(path))
    assert rgb.shape == (360, 640, 3) and rgb.std() > 3, name
    seen.add(hashlib.sha256(rgb.tobytes()).digest())
assert len(seen) == 100
ids = set()
counts = Counter()
instruments = Counter()
for a in coco["annotations"]:
    assert a["id"] not in ids
    ids.add(a["id"])
    im = images[a["image_id"]]
    category = classes[a["category_id"]]
    counts[category] += 1
    if category not in ("drumstick", "drummer"):
        instruments[im["id"]] += 1
    mask = masks.decode(a["segmentation"])
    assert mask.shape == (im["height"], im["width"]) == (360, 640)
    assert int(mask.sum()) == a["area"] >= 16
    assert list(cv2.boundingRect(mask)) == a["bbox"]
    if category == "drumstick":
        assert a["hand"] in ("left", "right") and a["motion"] in ("raised", "strike")
        assert a["target"] and len(a["keypoints"]) == 6
        for j in (0, 3):
            x, y, v = a["keypoints"][j:j+3]
            assert v in (0, 1, 2) and np.isfinite([x, y]).all()
            if v:
                assert 0 <= x < 640 and 0 <= y < 360
    if category == "hi_hat":
        assert a["hi_hat_state"] in ("open", "closed")
assert set(instruments) == set(images)
assert set(counts) == set(classes.values())
print(len(images), "unique images,", len(ids), "verified masks and boxes.")
print(dict(counts))
print("Camera distribution", dict(Counter(i["camera"] for i in images.values())))
print("Mirrored layouts", sum(i["left_handed_layout"] for i in images.values()))
