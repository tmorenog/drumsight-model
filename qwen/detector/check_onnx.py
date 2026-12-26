"""Compare a candidate ONNX detector on the existing labeled split."""
import argparse
import resource
import time
from pathlib import Path
from PIL import Image
from serverless.runtime.inference import load, proposals, THRESHOLD

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    start = time.perf_counter()
    session = load(args.model)
    print("load seconds", time.perf_counter()-start)
    with Image.open(next((args.dataset/"images").glob("*.jpg"))) as image:
        for _ in range(3):
            start = time.perf_counter()
            print(len(proposals(session, image)), "proposals in", time.perf_counter()-start)
    print("peak RSS KiB on Linux", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    from evaluate import score, records, partition
    entries = partition(records([args.dataset]), args.split)
    assert len(entries) == 14
    raw = []
    for im, _ in entries:
        with Image.open(args.dataset/"images"/im["file_name"]) as image:
            raw.append(proposals(session, image))
    for threshold in ([.25,.30,.35,.40,.45,.50,.55,.60] if args.split == "dev" else [THRESHOLD]):
        for spatial in [False, True]:
            print(args.split, threshold, spatial, score(entries, raw, threshold, spatial))
