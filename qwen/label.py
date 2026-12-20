"""Detect and label drum instruments in images with Qwen3-VL, into a COCO dataset.

Usage:
  python3 qwen/label.py qwen_out dataset_qwen
  python3 qwen/label.py qwen_out dataset_qwen --classes kick_drum snare_drum hi_hat ...
  python3 qwen/label.py qwen_out dataset_qwen --split 1 0 0   # all images in train

Input  (from qwen/generate.py, but any folder of images works):
  IN/img/<id>.jpg          images to label
  IN/meta/<id>.json        optional; used for layout text + image metadata

Output (mirrors tools/to_coco.py so tools/overlay.py and
        tools/export_mediapipe.py read it unchanged):
  OUT/{train,val,test}.json          COCO instances (predicted boxes; RLE = box)
  OUT/{train,val,test}_layout.jsonl  one description per image (from meta)
  OUT/stats.json
  OUT/images -> IN/img

The boxes are Qwen3-VL predictions, not ground truth: review with
tools/overlay.py and treat this as weak/pretraining labels. Model: a
Qwen VL checkpoint via transformers (needs a GPU).
"""
import argparse
import glob
import json
import os
import re

from PIL import Image

from common import (CAT_ID, INSTRUMENTS, box_to_rle, clamp_box, empty_coco,
                    normalise_label, split_of, write_dataset)

PROMPT_TMPL = (
    "Detect every drum-kit component in this image. Consider only these types: {classes}. "
    "Return a JSON array; each element is {{\"label\": <one of the listed types>, "
    "\"bbox_2d\": [x1, y1, x2, y2]}} in absolute pixel coordinates of THIS image "
    "(top-left origin). One entry per distinct physical object (e.g. each tom, each "
    "cymbal separately). Do not include anything not in the list. Output only the JSON array."
)


def parse_detections(text):
    """Pull [{label, bbox_2d:[x1,y1,x2,y2]}, ...] out of the model's reply, tolerating
    code fences and stray prose."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    if not isinstance(data, list):
        return []
    for d in data:
        if not isinstance(d, dict):
            continue
        box = d.get("bbox_2d") or d.get("bbox") or d.get("box")
        label = d.get("label") or d.get("name") or d.get("category")
        if not box or label is None or len(box) != 4:
            continue
        try:
            box = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        out.append((label, box))
    return out


def load_model(name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    print(f"loading {name} ({dtype}) ...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        name, torch_dtype=dtype, device_map="auto")
    processor = AutoProcessor.from_pretrained(name)
    return model, processor


def run_model(model, processor, image, prompt, max_new_tokens):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(model.device)
    ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = ids[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0]


def layout_text(meta, labels_present):
    if meta:
        hand = "left" if meta.get("left_handed_layout") else "right"
        base = (f"{meta.get('pieces', '?')}-piece kit, {hand}-handed layout, "
                f"{meta.get('finish', '')} finish, seen from {meta.get('camera', 'the front')}.")
    else:
        base = "Drum kit."
    present = sorted(set(labels_present))
    return base + (" Detected: " + ", ".join(c.replace("_", " ") for c in present) + "." if present else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--classes", nargs="+", default=INSTRUMENTS,
                    help="class names Qwen is asked to find (default: instruments + pedals)")
    ap.add_argument("--split", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    ap.add_argument("--min-area", type=float, default=100.0, help="drop boxes smaller than this (px^2)")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="label at most N images (0 = all)")
    ap.add_argument("--replay", help="JSONL of {id, text} model outputs instead of running the model "
                                     "(for testing the COCO assembly without a GPU)")
    a = ap.parse_args()

    img_dir = os.path.join(a.in_dir, "img")
    meta_dir = os.path.join(a.in_dir, "meta")
    paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png")))
    if a.limit:
        paths = paths[:a.limit]
    if not paths:
        raise SystemExit(f"no images in {img_dir}")

    nice = [c.replace("_", " ") for c in a.classes]
    prompt = PROMPT_TMPL.format(classes=", ".join(nice))

    replay = {}
    model = processor = None
    if a.replay:
        for line in open(a.replay):
            line = line.strip()
            if line:
                r = json.loads(line)
                replay[r["id"]] = r["text"]
    else:
        model, processor = load_model(a.model)

    coco = empty_coco()
    layout = {s: [] for s in coco}
    ann_id = 1
    for img_id, p in enumerate(paths, 1):
        iid = os.path.splitext(os.path.basename(p))[0]
        im = Image.open(p)
        W, H = im.size
        mp = os.path.join(meta_dir, f"{iid}.json")
        meta = json.load(open(mp)) if os.path.exists(mp) else None

        text = replay.get(iid, "[]") if a.replay else run_model(
            model, processor, im.convert("RGB"), prompt, a.max_new_tokens)
        dets = parse_detections(text)

        s = split_of(iid, a.split)
        img_rec = dict(id=img_id, file_name=os.path.basename(p), width=W, height=H,
                       source="qwen", labeler=a.model)
        if meta:
            img_rec["left_handed_layout"] = bool(meta.get("left_handed_layout"))
            img_rec["camera"] = meta.get("camera")
        coco[s]["images"].append(img_rec)

        present = []
        for raw_label, box in dets:
            cls = normalise_label(raw_label)
            if cls is None or cls not in a.classes:
                continue
            bbox = clamp_box(box[0], box[1], box[2], box[3], W, H)
            area = bbox[2] * bbox[3]
            if area < a.min_area:
                continue
            coco[s]["annotations"].append(dict(
                id=ann_id, image_id=img_id, category_id=CAT_ID[cls],
                segmentation=box_to_rle(bbox, W, H), area=float(area), bbox=bbox,
                iscrowd=0, instance_name=cls, score=None))
            ann_id += 1
            present.append(cls)
        layout[s].append(dict(image=os.path.basename(p), text=layout_text(meta, present)))
        if img_id % 10 == 0:
            print(f"  labelled {img_id}/{len(paths)} (last {iid}: {len(present)} boxes)", flush=True)

    stats = write_dataset(a.out_dir, coco, layout, img_dir)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
