"""Export a to_coco.py dataset in the folder layout MediaPipe Model Maker reads
(object_detector.Dataset.from_coco_folder): one folder per split, each with
data/ (images) and labels.json (boxes only).

Usage: python3 tools/export_mediapipe.py DATASET_DIR OUT_DIR [--classes kick_drum snare_drum ...]

By default only the instrument and pedal classes are kept: thin diagonal objects
(sticks) and the drummer are poor fits for a box detector and are handled by
pose / keypoint models instead.
"""
import argparse, json, os, shutil

INSTRUMENTS = ["kick_drum", "snare_drum", "rack_tom", "floor_tom", "hi_hat", "ride_cymbal", "crash_cymbal", "kick_pedal", "hi_hat_pedal"]

ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("out")
ap.add_argument("--classes", nargs="+", default=INSTRUMENTS)
ap.add_argument("--min-area", type=float, default=100, help="drop boxes smaller than this (pixels)")
a = ap.parse_args()

for split in ("train", "val", "test"):
    src = os.path.join(a.dataset, f"{split}.json")
    if not os.path.exists(src):
        continue
    c = json.load(open(src))
    old = {k["id"]: k["name"] for k in c["categories"]}
    # Model Maker reserves id 0 for background; keep ids 1..N in the given order
    new = {name: i + 1 for i, name in enumerate(a.classes)}
    d = os.path.join(a.out, split)
    os.makedirs(os.path.join(d, "data"), exist_ok=True)
    anns = []
    for an in c["annotations"]:
        name = old[an["category_id"]]
        x, y, w, h = an["bbox"]
        if name in new and w * h >= a.min_area:
            anns.append(dict(id=len(anns) + 1, image_id=an["image_id"], category_id=new[name], bbox=an["bbox"]))
    images = []
    for im in c["images"]:
        shutil.copyfile(os.path.join(a.dataset, "images", im["file_name"]), os.path.join(d, "data", im["file_name"]))
        images.append(dict(id=im["id"], file_name=im["file_name"]))
    json.dump(dict(categories=[dict(id=v, name=k) for k, v in new.items()], images=images, annotations=anns),
              open(os.path.join(d, "labels.json"), "w"))
    print(f"{split}: {len(images)} images, {len(anns)} boxes -> {d}")
