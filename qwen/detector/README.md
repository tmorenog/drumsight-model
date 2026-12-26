# DrumSight Qwen vision adapter

`drum-v1.safetensors` contains the trained rank-8 LoRA matrices for
`visual.blocks.23.mlp.linear_fc2` and a seven-class box detector. The frozen base
is [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203).
Only the vision component runs. The text decoder and the browser's compact
detector are independent of this adapter.

## Predict one frame

Run from the repository root with Python, PyTorch 2.9.1 CPU, Transformers
4.57.6, safetensors, NumPy and Pillow. Point `BASE` at a local copy of the pinned
checkpoint containing `config.json` and `model.safetensors`. A vision-only
`visual.safetensors` with the `model.visual.` prefix stripped also works.

```sh
python qwen/detector/predict.py "$BASE" frame.jpg --view rear > kit.json
```

The output contains normalized left, top, right and bottom edges, display
names, colors and raw scores. Load the JSON with the corresponding video and
check every playing surface. Scores are ranking values, not probabilities.
The detector covers kick, snare, rack tom, floor tom, hi-hat, ride and crash.
It cannot infer hidden pedals or time hits.

When a snare is detected, `--view rear` favors a floor tom and ride to its right
and a hi-hat to its left. `--view front` reverses that preference. Each of
`--lefty` and `--mirror` flips it. Unknown, overhead and side views leave the
scores alone. The adjustment is bounded to 0.065 and never creates boxes.
If orientation is unclear, omit all three flags.

## Reproduce training

The bundled Synthetic 100 uses kit IDs 10000–10099. The extra 100 are existing
Blender renders with seed 512, single view, eight samples and IDs 20000–20099.
To recreate the second set, use the Blender environment described in the
[main README](../../README.md). Pixel values may vary by renderer build.

```sh
python gen.py --out renders/qwen --start 20000 --kits 100 --views 1 --seed 512 --samples 8
python tools/to_coco.py renders/qwen dataset/qwen --min-area 40 --split 1 0 0
python qwen/detector/features.py "$BASE" qwen_out/features datasets/synthetic-100-v1 dataset/qwen
python qwen/detector/train.py qwen_out/features dataset/qwen qwen_out/adapter.safetensors
python qwen/detector/evaluate.py qwen_out/features dataset/qwen --adapter qwen_out/adapter.safetensors
python qwen/detector/evaluate.py qwen_out/features dataset/qwen --adapter qwen_out/adapter.safetensors --split test
python qwen/detector/test_detector.py
```

The converter stores all extra records in one COCO file. The training code
splits by kit ID before loading targets. It uses 172 training images
(10000–10099 and 20014–20085), 14 for development (20000–20013), and 14 for the
final comparison (20086–20099). Only frozen features are cached across splits.
The 320 × 192 frame supplies a 20 × 12 patch grid. Cached inputs to the last
MLP projection let training add B(A(x)) directly to the frozen residual output.
At inference the same forward pass combines this adapted representation with
block 17 features. All labels come from rendered geometry. Qwen-generated photos
and predicted boxes have no role in this experiment.

## Evaluation

Matching requires the correct class and a box IoU of at least 0.50. Each
annotation can be matched once. The spatial comparison supplies the recorded
view and handedness as inputs. This is a small synthetic check. A real-video
evaluation needs independently annotated sessions, including left-handed,
mirrored and occluded examples.

The 40-epoch checkpoint used a threshold of 0.60, selected for the best mean
F1 on development kits over thresholds 0.25 to 0.60 in steps of 0.05. Both
variants scored 74 correct from 85 predictions and 115 targets on development.

| 14 held-out kits | Correct | Predictions | Targets | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visual only | 52 | 66 | 114 | 78.8% | 45.6% | 57.8% |
| Visual plus view and handedness | 53 | 66 | 114 | 80.3% | 46.5% | 58.9% |

The layout rule produced one additional match here. This is too little evidence
to establish a reliable improvement. A wrong view or a different arrangement
can make the adjustment worse. Leave the view unknown when unsure.

## Optional serverless detector

The [Python function](serverless/api/kit.py) runs the vision adapter with 4-bit
linear weights. It is disabled by default. Install onnx==1.19.1 and
onnxruntime==1.23.2 alongside the training dependencies. From this directory
run the following using the full 100 extra renders in EXTRA.

```sh
python export_onnx.py "$BASE" serverless/runtime/drum.onnx
python check_onnx.py serverless/runtime/drum.onnx "$EXTRA"
python check_onnx.py serverless/runtime/drum.onnx "$EXTRA" --split test
python serverless/test_api.py "$EXTRA/images/k20086_v0.jpg"
```

The generated file is 179,686,093 bytes and excluded from Git. The original
0.60 threshold missed many instruments after conversion. The best mean F1
on the 14 development kits was at 0.30. On the same 14 test kits used above,
the converted model with layout adjustment found 57 of 114 targets in 92
predictions (62.0% precision and 50.0% recall). The original detector was
more precise. The test set has been inspected for both versions.

Local CPU runs took about 1.4–2.2 seconds per image with roughly 390 MB peak
resident memory. These measurements exclude Vercel startup and network time.
Verify the full dependency bundle, function size limit, plan usage, deployment
protection and spending controls before enabling. The lock limits concurrency
within one process. It cannot cap spending across instances.

For a separate Vercel project use serverless/ as root, with the generated
runtime/drum.onnx present in the deployment input. Use Python 3.12. A Git
checkout alone omits the model. Keep the public directory separate from
runtime. Configure QWEN_PASSWORD as a unique long random ASCII secret (16+
characters) and set QWEN_ENABLED=1 only after checking costs. Keep credentials
out of source control. Use a trusted HTTPS origin for the app proxy described
in the DrumSight README. The API accepts one JPEG under 2 MB with longest
edge at most 1920 px, plus optional view, lefty and mirror query parameters.
Unauthenticated requests cannot run inference. The deployed multipart variant verifies its 17 chunks against the original exported model digest before loading. For a new model use the single runtime/drum.onnx file or update both digest and chunk count. Recheck accuracy and the score threshold after every export.

## Add labeled images

Prepare a folder with images/ and COCO train.json. Use unique filename stems
across all sources. Supply image id, file_name, width and height and pixel
boxes [left, top, width, height]. Label all visible instruments consistently.
Use these category names exactly.

- kick_drum, snare_drum, rack_tom, floor_tom
- hi_hat, ride_cymbal, crash_cymbal

Set aside entire sessions from different cameras or drummers for evaluation.
Do not pass them to --additional. Frame names alone cannot identify near
duplicates. Keep the original 172 training images and 28 evaluation images
in the original two datasets. From the repository root, set EXTRA to the
100 extra Blender renders in COCO format and NEW to the additional training
folder. Use a fresh cache to check for filename collisions before extraction.

```sh
python qwen/detector/features.py "$BASE" qwen_out/cache-v2 datasets/synthetic-100-v1 "$EXTRA" "$NEW"
python qwen/detector/train.py qwen_out/cache-v2 "$EXTRA" qwen_out/v2.safetensors --additional "$NEW"
python qwen/detector/evaluate.py qwen_out/cache-v2 "$EXTRA" --adapter qwen_out/v2.safetensors
python qwen/detector/export_onnx.py "$BASE" qwen_out/v2.onnx --adapter qwen_out/v2.safetensors
```

Repeat --additional for more training folders. Training fits a fresh LoRA
adapter and detection head with the base vision model frozen. It keeps the
training features in memory. The included evaluator covers the synthetic
split only. Check separate real sessions before replacing the deployed model.
