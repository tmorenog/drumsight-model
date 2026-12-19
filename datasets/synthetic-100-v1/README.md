# DrumSight • Synthetic 100 v1

100 distinct acoustic drum kits rendered in Blender Cycles, one view per kit. All 100 JPEGs at 640 × 360 are for training. Use separate, independently labeled real sessions for validation and testing. No source photographs or user uploads were used.

[Inspect four annotated examples](preview.jpg) · [Training images](images/) · [COCO labels](train.json) · [Layout descriptions](train_layout.jsonl)

![Four example renders with instance overlays](preview.jpg)

## Labels

The renderer assigns each object an instance ID. The visible pixels of that instance in the object-index pass define its compressed COCO RLE mask and tight bounding box. The minimum retained area is 16 pixels. These masks include the instrument body and attached hardware tagged by the generator. They are **not strike zones**. For example, a tom mask includes its shell as well as its head. COCO boxes use pixel coordinates in x, y, width, height order with origin at the upper left.

- IDs 1–7 cover kick, snare, rack tom, floor tom, hi-hat, ride and crash. The hi-hat annotation includes an open or closed state.
- ID 8 marks drumsticks with butt and tip keypoints, physical hand, lead hand flag, target and posed stroke state. Keypoint visibility 0 means outside the frame, 1 occluded, 2 visible. Ignore coordinates when visibility is 0.
- ID 9 marks the mannequin. Some kits have no player. Occlusion and cropping can remove labels from a frame.
- Layouts describe the whole simulated scene, including items that may be hidden. Use the masks for visible objects. The preview is for inspection only.

## Use

Run from the repository root with the dependencies for the COCO tools installed.

```sh
D=datasets/synthetic-100-v1
python3 "$D/validate.py"
python3 tools/export_mediapipe.py "$D" mediapipe-synthetic-100
python3 tools/overlay.py "$D" train overlays 10
```

The MediaPipe exporter keeps instrument boxes only and applies its own minimum area. This batch intentionally provides no validation or test JSON. The preview is outside the training image directory. SHA256SUMS covers the 100 images and both label files.

## Reproduction

The generator and tools come from commit 72c18bb9a1f5916e77918d766f7f10ace515cefe. Use a clean checkout of that revision and the render.patch file from this folder. The patch targets Blender 4.3.2 without OpenImageDenoise. It replaces solid hoop disks with rings, fixes tripod orientation, spaces the toms apart, clamps indirect light and handles Blender 4.3 image settings. It leaves the project's default generator unchanged.

```sh
patch -o render43.py gen.py < /path/to/render.patch
blender -b -t 8 --python-exit-code 1 -P render43.py -- --out batch --start 10000 --kits 100 --views 1 --seed 347 --samples 16
python3 tools/to_coco.py batch converted --min-area 16 --split 1 0 0
```

The exporter creates an images symlink. This release contains the JPEGs directly. CPU rendering and library versions can affect individual pixels. The simple rooms, lighting, figures, instrument geometry and posed sticks differ from real footage. A strike pose is a simulation label, not a measured impact. This set cannot validate hit timing, model accuracy on real videos or generalization to electronic kits.
