# Qwen data pipeline

For the separate trained model and local inference, see the [Qwen3-VL vision adapter](detector/README.md).

An alternative to the Blender renderer (`gen.py` + `tools/to_coco.py`): instead
of ray-traced kits with exact object-index masks, this path uses **Qwen-Image**
to synthesise drum-kit photos and **Qwen3-VL** to detect the instruments in them.
Output is the same COCO format the rest of the repo consumes, so
`tools/overlay.py` and `tools/export_mediapipe.py` work on it unchanged.

```
qwen/generate.py   Qwen-Image  -> img/<id>.jpg + meta/<id>.json
qwen/label.py      Qwen3-VL    -> {train,val,test}.json (+ _layout.jsonl, stats.json)
qwen/pipeline.py   runs both
qwen/common.py     classes, label synonyms, box->RLE, COCO writer
```

**These boxes are model predictions, not ground truth.** Qwen3-VL returns boxes
(no pixel masks), so the COCO `segmentation` here is just the box rectangle.
Always eyeball with `tools/overlay.py`, and use this as weak / pretraining data —
measure the final detector on hand-labelled **real** frames (same rule as the
Blender path).

## Check prompts without a GPU

```sh
python3 qwen/generate.py --out qwen_out --kits 2 --dry-run
```

Inspect `qwen_out/meta/` for prompts. Count completed images under `qwen_out/img/`. The scripts prepare data only. The [Studio training script](../tools/train_studio.py) currently uses the bundled Blender set.

## Run it on RunPod

Pick a GPU pod (A40 / A100 / L40S / 4090 — ~24 GB+ is comfortable for the 8B VL
model and Qwen-Image) from a recent PyTorch template.

**Quick way** — one script does setup + generate + label + previews:

```bash
git clone https://github.com/tmorenog/drumsight-model && cd drumsight-model
KITS=200 SEED=1 bash qwen/runpod.sh
```

Override with env vars: `KITS`, `SEED`, `START` (sharding), `VL_MODEL`,
`GEN_MODEL`, `DATASET`, `WORK`, `SPLIT`, `HF_HOME`. It is safe to re-run.

**Manual way** — the same steps, if you want to run them yourself:

```bash
# 1. get the code
git clone https://github.com/tmorenog/drumsight-model
cd drumsight-model

# 2. deps (torch usually ships in the pod image; this adds the rest)
pip install -r qwen/requirements.txt

# 3. keep the big model downloads on the pod's volume, not the container disk
export HF_HOME=/workspace/hf
mkdir -p "$HF_HOME"

# 4. generate 200 images, then label them -> dataset_qwen/
python3 qwen/pipeline.py --work qwen_out --dataset dataset_qwen --kits 200 --seed 1

# 5. sanity-check the labels
python3 tools/overlay.py dataset_qwen train overlays 20
```

`dataset_qwen/{train,val,test}.json` is now a normal COCO dataset. Export for
MediaPipe Model Maker exactly as the main README describes:

```bash
python3 qwen/generate.py --out qwen_out --kits 200 --seed 1   # step 4, split out
python3 qwen/label.py qwen_out dataset_qwen                   # step 4, split out
python3 tools/export_mediapipe.py dataset_qwen mediapipe
```

### Running the steps separately / sharding

Generation is the slow part; `--start` lets several processes (or pods) share
the work, and re-running skips images that already exist:

```bash
python3 qwen/generate.py --out qwen_out --start 0   --kits 100   # GPU 1
python3 qwen/generate.py --out qwen_out --start 100 --kits 100   # GPU 2
python3 qwen/label.py qwen_out dataset_qwen                      # label everything once
```

### Useful flags

- `generate.py`: `--model` (default `Qwen/Qwen-Image`), `--width/--height`
  (default 1024×576), `--steps`, `--cfg`, `--seed`, `--dry-run` (prompts only,
  no GPU — good for a quick smoke test).
- `label.py`: `--model` (default `Qwen/Qwen3-VL-8B-Instruct`; a larger checkpoint
  gives better grounding), `--classes` (defaults to the instrument + pedal
  classes; add `drumstick drummer` to also box those), `--split`
  (`--split 1 0 0` puts everything in train, recommended since real frames
  should be your val/test), `--min-area`, `--limit N` (label only the first N,
  for a trial), `--replay FILE` (feed canned JSON instead of the model — used by
  the repo's offline test).

## Tips for better data

- **Diversity** comes from `generate.py`'s prompt attributes (room, lighting,
  finish, camera, handedness, drummer present). Edit the lists at the top of that
  file to widen coverage.
- **Label quality** depends on the VL checkpoint and the prompt. If small
  hardware (pedals) is missed, raise image resolution or try a bigger VL model.
- **Bad frames**: generation sometimes produces malformed kits. Review overlays
  and delete `img/<id>.jpg` + `meta/<id>.json` for the bad ones before labelling
  (or after — re-run `label.py`, it re-reads the folder each time).
