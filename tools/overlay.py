"""Draw COCO annotations over images to check labels.
Usage: python3 tools/overlay.py DATASET_DIR SPLIT OUT_DIR [N]
"""
import json, os, sys
import cv2, numpy as np
from pycocotools import mask as mask_util

COLORS = {10: (255, 100, 0), 11: (120, 255, 200), 1: (60, 60, 230), 2: (60, 200, 255), 3: (60, 220, 60), 4: (230, 160, 40),
          5: (230, 60, 200), 6: (255, 255, 60), 7: (40, 140, 255), 8: (255, 255, 255), 9: (120, 120, 120)}

ds, split, out = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
os.makedirs(out, exist_ok=True)
c = json.load(open(os.path.join(ds, f"{split}.json")))
names = {k["id"]: k["name"] for k in c["categories"]}
by_img = {}
for a in c["annotations"]:
    by_img.setdefault(a["image_id"], []).append(a)
for im in c["images"][:n]:
    img = cv2.imread(os.path.join(ds, "images", im["file_name"]))
    over = img.copy()
    for a in by_img.get(im["id"], []):
        m = mask_util.decode(a["segmentation"]).astype(bool)
        over[m] = COLORS[a["category_id"]]
    img = cv2.addWeighted(img, 0.5, over, 0.5, 0)
    for a in by_img.get(im["id"], []):
        x, y, w, h = map(int, a["bbox"])
        col = COLORS[a["category_id"]]
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 1, cv2.LINE_AA)
        label = a["instance_name"]
        if "motion" in a: label += f" {a['motion']}"
        if "hi_hat_state" in a: label += f" {a['hi_hat_state']}"
        cv2.putText(img, label, (x + 2, max(y - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
        if "keypoints" in a:
            k = a["keypoints"]
            for j, col2 in ((0, (0, 0, 255)), (1, (0, 255, 0))):  # butt red, tip green
                if k[3 * j + 2] > 0:
                    cv2.circle(img, (int(k[3 * j]), int(k[3 * j + 1])), 4, col2, -1 if k[3 * j + 2] == 2 else 1, cv2.LINE_AA)
    cv2.putText(img, f"{im['file_name']} {im['camera']}{' LEFTY' if im['left_handed_layout'] else ''}",
                (5, im["height"] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out, im["file_name"]), img)
print("wrote", min(n, len(c["images"])), "overlays to", out)
