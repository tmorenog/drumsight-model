# DrumSight detector data and training

| Goal | Start here |
| --- | --- |
| Inspect the labeled Blender images | [Synthetic 100](datasets/synthetic-100-v1/README.md) |
| Fine-tune Qwen3-VL on labeled synthetic kits | [Vision adapter and inference](qwen/detector/README.md) |
| Generate new images and predicted boxes with Qwen | [Qwen pipeline](qwen/README.md) |
| Train the small browser model for [Analysis Studio](https://github.com/tmorenog/drumsight/tree/main/studio) | [Training script](tools/train_studio.py) |
| Prepare a separate MediaPipe detector for the tracker | [MediaPipe export](#using-it-in-drumsight) |

## Small model for both apps

From this repository, install PyTorch, NumPy and Pillow in a Python environment. Run the following commands with the two repositories checked out side by side.

```sh
python3 tools/train_studio.py kit-model.json
cp kit-model.json ../drumsight/studio/public/kit-model.json
```

The command above trains a seven-class baseline on 100 Blender images. To reproduce the updated training split, use the additional 72 Blender kits below in a fresh directory. For the original render settings, see the generator at commit `d864beb`. Exact pixels may differ by Blender version.

```sh
python3 gen.py --out renders/train --start 20014 --kits 72 --views 1 --seed 512 --samples 8
python3 tools/to_coco.py renders/train dataset/train --split 1 0 0
python3 tools/train_studio.py kit-model.json --extra dataset/train
cp kit-model.json ../drumsight/studio/public/kit-model.json
```

Keep kits 20000–20013 for development. Evaluate on kits 20086–20099 with the same render settings, in a separate directory.

```sh
python3 gen.py --out renders/holdout --start 20086 --kits 14 --views 1 --seed 512 --samples 8
python3 tools/to_coco.py renders/holdout dataset/holdout --split 0 0 1
(cd ../drumsight && node evaluation/kit-model.mjs ../drumsight-model/dataset/holdout)
```

The tracker copies the weights on the next build or dev start. Studio reads the exported JSON directly. Keep the label order and input dimensions in sync with Studio's `kit-model.js`. Evaluate with separate real sessions before relying on the results. The model only suggests instrument boxes. Hit detection runs separately.

## Blender data generation

`gen.py` procedurally renders drum kits (with a mannequin drummer and sticks) in Blender and
converts the renders into a COCO-format dataset for instrument segmentation, stick
keypoints / stroke state, and kit-layout descriptions.

There is also a generative alternative in [`qwen/`](qwen/): **Qwen-Image** synthesises
drum-kit photos and **Qwen3-VL** detects the instruments, producing the same COCO format
(boxes only — predicted, not ground truth). It needs a GPU; see `qwen/README.md` for the
RunPod steps. Use whichever source fits; both feed `tools/overlay.py` and `tools/export_mediapipe.py`.

### Blender requirements
- Python 3.11+ with `bpy` (Blender as a module; tested with 5.3), `numpy`, `OpenEXR`,
  `pycocotools`, `opencv-python`
- `pip install -r requirements.txt` (run all commands from the repo root)
- CPU rendering takes about 6 s per 640×360 image on 2 cores; a GPU is much faster
  (set `sc.cycles.device = "GPU"` in `setup_render`).

### 1. Render
```
python3 gen.py --out renders --kits 500 --views 4 --seed 1
```
Each kit is a new random kit and room; each view has a new camera, lighting, drummer
pose and sticks. Re-running with the same arguments skips images already rendered, so
long runs can be resumed. To run in parallel, give each process a different `--start`:
`--start 0 --kits 250` and `--start 250 --kits 250`.

Output per image: `img/<id>.jpg`, `raw/<id>.exr` (object-index pass = instance masks),
`raw/<id>.json` (instances, 3D positions, stick keypoints, scene info).

### 2. Convert to a dataset
```
python3 tools/to_coco.py renders dataset
```
Writes `dataset/{train,val,test}.json` (COCO instances with RLE masks),
`dataset/{split}_layout.jsonl` (one text description of the kit per image) and
`dataset/stats.json`. Splits are made **per kit** (80/10/10) so the same kit never
appears in both training and test data.

Classes: kick_drum, snare_drum, rack_tom, floor_tom, hi_hat, ride_cymbal,
crash_cymbal, drumstick, drummer, kick_pedal, hi_hat_pedal.

New renders include kick pedal (COCO ID 10, including beater) and hi-hat pedal (ID 11). Masks describe visible hardware only. The original synthetic-100-v1 has no pedal labels. Static masks do not indicate a press.

Extra annotation fields:
- drumstick: `keypoints` = [butt x, y, v, tip x, y, v] (COCO visibility 0/1/2),
  `hand` (drummer's physical left/right), `lead_hand`, `motion` (strike / raised),
  `target` (instrument being struck or aimed at)
- hi_hat: `hi_hat_state` (open / closed)
- image: `camera` preset, `left_handed_layout`, `kit`

### 3. Check labels
```
python3 tools/overlay.py dataset train overlays 20
```
Generated folders (`renders/`, `dataset/`, `mediapipe/`, `overlays/`) are git-ignored.

## Using it in DrumSight
DrumSight runs analysis in the browser with `@mediapipe/tasks-vision`, so the
simplest path is a MediaPipe Object Detector model for the kit:

1. Export boxes in Model Maker's folder layout (instrument classes only):
   ```
   python3 tools/export_mediapipe.py dataset mediapipe
   ```
   This writes `mediapipe/{train,val,test}/data/*.jpg` + `labels.json`.
2. Train with MediaPipe Model Maker (Python, TensorFlow; a Colab GPU is fine):
   ```python
   from mediapipe_model_maker import object_detector
   train = object_detector.Dataset.from_coco_folder("mediapipe/train", cache_dir="/tmp/od/train")
   val = object_detector.Dataset.from_coco_folder("mediapipe/val", cache_dir="/tmp/od/val")
   opts = object_detector.ObjectDetectorOptions(
       supported_model=object_detector.SupportedModels.MOBILENET_MULTI_AVG,
       hparams=object_detector.HParams(export_dir="exported", epochs=30))
   model = object_detector.ObjectDetector.create(train_data=train, validation_data=val, options=opts)
   model.export_model()   # exported/model.tflite
   ```
3. Test on hand-labelled real frames. If it is good enough, publish it as a GitHub
   release of this repo (e.g. `kit-detector-v1`, attaching `model.tflite`) with the
   training data version and real-frame scores in the release notes.
4. In DrumSight, commit the file as `public/vision/kit-detector-v1.tflite` (served
   next to `pose.task`) and load it
   with `ObjectDetector.createFromOptions` from the same tasks-vision bundle the pose
   worker uses. Each detection's box and label can pre-fill a kit region (an ellipse
   inscribed in the box) that the user confirms, replacing the rim-suggestion scan.

Stick tips and stroke state need a keypoint model (the `drumstick` keypoints and
`motion` labels in the COCO files); that is a later step, after the kit detector is
measured on real clips.

## Using it in general
- **Instrument detector**: train any COCO instance-segmentation model (YOLO-seg,
  Mask R-CNN, RT-DETR) on `train.json`; pretrain on synthetic, fine-tune on real frames.
- **Strokes**: track stick tips across video frames; a hit is a downward tip motion
  that reverses inside an instrument mask. `motion`/`target` labels train a per-frame
  stroke-state head.
- **Layout knowledge**: `*_layout.jsonl` pairs images with kit descriptions for
  vision-language model fine-tuning.
- **Testing**: report accuracy on hand-labelled real video frames, never only on
  the synthetic test split.

## Known limits
Simplified geometry (no logos, mics, splash/china/cowbell, electronic kits), mannequin
drummer, no motion blur or video compression. Add these over time; measure on real
frames to see which gaps matter.
