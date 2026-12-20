"""Run the whole Qwen path end to end: generate images, then label them.

  python3 qwen/pipeline.py --work qwen_out --dataset dataset_qwen --kits 200 --seed 1

Equivalent to calling qwen/generate.py then qwen/label.py with matching paths.
Flags are forwarded; see those two scripts for the full set.
"""
import argparse
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="scratch dir for img/ + meta/")
    ap.add_argument("--dataset", required=True, help="output COCO dataset dir")
    ap.add_argument("--kits", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gen-model", default="Qwen/Qwen-Image")
    ap.add_argument("--vl-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--split", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    ap.add_argument("--skip-generate", action="store_true", help="label existing --work images only")
    a = ap.parse_args()

    py = sys.executable
    if not a.skip_generate:
        subprocess.run([py, os.path.join(HERE, "generate.py"),
                        "--out", a.work, "--kits", str(a.kits), "--start", str(a.start),
                        "--seed", str(a.seed), "--model", a.gen_model], check=True)
    subprocess.run([py, os.path.join(HERE, "label.py"),
                    a.work, a.dataset, "--model", a.vl_model,
                    "--split", *map(str, a.split)], check=True)
    print(f"\ndone -> {a.dataset}  (check with: python3 tools/overlay.py {a.dataset} train overlays 20)")


if __name__ == "__main__":
    main()
