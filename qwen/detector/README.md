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
