"""Convert gen.py output (img/*.jpg + raw/*.exr + raw/*.json) into a training dataset.

Usage: python3 tools/to_coco.py RENDER_DIR OUT_DIR [--min-area 40] [--split 0.8 0.1 0.1]

Writes
  OUT_DIR/{train,val,test}.json   COCO instances (RLE masks, boxes, drumstick keypoints)
  OUT_DIR/{train,val,test}_layout.jsonl   one text record per image (for VLM / caption fine-tuning)
  OUT_DIR/images -> symlink to RENDER_DIR/img

Splits are made per KIT, never per image: views of one kit share shell colour,
room and layout, so splitting by image would leak the test set into training.
"""
import argparse, glob, hashlib, json, os
import numpy as np, OpenEXR
from pycocotools import mask as mask_util

IN = 0.0254
CATS = ["kick_drum", "snare_drum", "rack_tom", "floor_tom",
        "hi_hat", "ride_cymbal", "crash_cymbal", "drumstick", "drummer", "kick_pedal", "hi_hat_pedal"]
CAT_ID = {c: i + 1 for i, c in enumerate(CATS)}
NICE = {"kick_drum": "kick drum", "snare_drum": "snare", "rack_tom": "rack tom", "floor_tom": "floor tom",
        "hi_hat": "hi-hat", "ride_cymbal": "ride", "crash_cymbal": "crash", "drumstick": "drumstick", "drummer": "drummer"}


def index_pass(path):
    f = OpenEXR.File(path, separate_channels=True)
    for p in f.parts:
        for k, c in p.channels.items():
            if "Object Index" in k or "IndexOB" in k:
                return np.rint(c.pixels).astype(np.int32)
    raise KeyError(f"no object-index channel in {path}")


def split_of(kit, fr):
    h = int(hashlib.md5(f"kit{kit}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < fr[0] else ("val" if h < fr[0] + fr[1] else "test")


def side_word(x, lefty):
    # x is world x; drummer faces +y so +x is the drummer's right
    if abs(x) < 0.1: return "centre"
    return "drummer's right" if x > 0 else "drummer's left"


def layout_text(meta):
    inst = [v for v in meta["instances"].values() if v["category"] not in ("drumstick", "drummer")]
    sticks = [v for v in meta["instances"].values() if v["category"] == "drumstick"]
    drums = [v for v in inst if v["category"] in ("kick_drum", "snare_drum", "rack_tom", "floor_tom")]
    lefty = meta["left_handed_layout"]
    lines = [f"{len(drums)}-piece kit, {'left' if lefty else 'right'}-handed layout, seen from {meta['camera'].replace('_', ' ')}."]
    for v in sorted(inst, key=lambda v: (CATS.index(v["category"]), v["name"])):
        if v["category"].endswith("_pedal"):
            lines.append("- " + v["category"].replace("_", " ") + " on " + side_word(v["centre"][0], lefty))
            continue
        size = round(v["radius"] * 2 / IN)
        extra = ""
        if v["category"] == "hi_hat":
            extra = ", open" if v.get("open_gap_m", 0) > 0.01 else ", closed"
        lines.append(f"- {NICE[v['category']]}: {size}\" at {side_word(v['centre'][0], lefty)}, height {v['centre'][2]:.2f} m{extra}")
    for s in sticks:
        tgt = s.get("striking") or s.get("aiming_at")
        verb = "striking" if s.get("striking") else "raised over"
        lines.append(f"- {s['hand']} hand stick {verb} the {tgt.replace('_', ' ')}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir"); ap.add_argument("out_dir")
    ap.add_argument("--min-area", type=int, default=40)
    ap.add_argument("--split", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    link = os.path.join(a.out_dir, "images")
    if not os.path.exists(link):
        os.symlink(os.path.abspath(os.path.join(a.render_dir, "img")), link)

    coco = {s: dict(images=[], annotations=[], categories=[]) for s in ("train", "val", "test")}
    for s in coco:
        coco[s]["categories"] = [dict(id=CAT_ID[c], name=c, supercategory="cymbal" if "cymbal" in c or c == "hi_hat"
                                      else ("stick" if c == "drumstick" else ("person" if c == "drummer" else ("pedal" if c.endswith("_pedal") else "drum")))) for c in CATS]
        coco[s]["categories"][CATS.index("drumstick")].update(keypoints=["butt", "tip"], skeleton=[[1, 2]])
    layout = {s: [] for s in coco}
    stats = {s: dict(images=0, empty=0, **{c: 0 for c in CATS}) for s in coco}
    ann_id = 1

    for img_id, jp in enumerate(sorted(glob.glob(os.path.join(a.render_dir, "raw", "*.json"))), 1):
        meta = json.load(open(jp))
        s = split_of(meta["kit"], a.split)
        idx = index_pass(jp[:-5] + ".exr")
        H, W = idx.shape
        coco[s]["images"].append(dict(id=img_id, file_name=f"{meta['id']}.jpg", width=W, height=H,
                                      kit=meta["kit"], camera=meta["camera"], left_handed_layout=meta["left_handed_layout"]))
        stats[s]["images"] += 1
        n_here = 0
        for iid, v in meta["instances"].items():
            m = idx == int(iid)
            area = int(m.sum())
            if area < a.min_area:
                continue
            rle = mask_util.encode(np.asfortranarray(m.astype(np.uint8)))
            bbox = [float(x) for x in mask_util.toBbox(rle)]
            rle["counts"] = rle["counts"].decode()
            ann = dict(id=ann_id, image_id=img_id, category_id=CAT_ID[v["category"]], segmentation=rle,
                       area=area, bbox=bbox, iscrowd=0, instance_name=v["name"])
            if v["category"] == "drumstick":
                ann["keypoints"] = v["keypoints"]
                ann["num_keypoints"] = sum(1 for k in v["keypoints"][2::3] if k > 0)
                ann["hand"] = v["hand"]; ann["lead_hand"] = v.get("lead_hand")
                ann["motion"] = "strike" if v.get("striking") else "raised"
                ann["target"] = v.get("striking") or v.get("aiming_at")
            if v["category"] == "hi_hat":
                ann["hi_hat_state"] = "open" if v.get("open_gap_m", 0) > 0.01 else "closed"
            coco[s]["annotations"].append(ann); ann_id += 1; n_here += 1
            stats[s][v["category"]] += 1
        if n_here == 0:
            stats[s]["empty"] += 1
        layout[s].append(dict(image=f"{meta['id']}.jpg", text=layout_text(meta)))

    for s in coco:
        json.dump(coco[s], open(os.path.join(a.out_dir, f"{s}.json"), "w"))
        with open(os.path.join(a.out_dir, f"{s}_layout.jsonl"), "w") as f:
            for r in layout[s]: f.write(json.dumps(r) + "\n")
    json.dump(stats, open(os.path.join(a.out_dir, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
