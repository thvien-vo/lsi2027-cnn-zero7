"""Export the 4,000 test images with the golden labels of W1A2-R3 for pi/bench.py.

The images, their order and the output files are those of python/export_pi_testset.py. R3 takes the same
raw uint8 R, G, B bytes as F0: the FPGA subtracts 128 itself, so there is no normalization on the host.
golden.bin holds the labels of the integer golden model (python/r3/golden.py) in MODE 3, the mode of the
bitstream, and meta.json names the design, so that bench.py refuses labels of another network. --mode 1 writes
the labels of MODE 1 (at most two views), for a W1A2-R4 bitstream that was built with this mode.

  python python/r3/export_r3_testset.py --out ~/r3_testset          # some minutes on a CPU
  python python/r3/export_r3_testset.py --out ~/r3_smoke --count 8  # short trial of the script

Needs the model (scripts/fetch_r3_artifacts.py) and the CIFAR-10 python files. The labels serve the
comparison with the board. Do not use this script to choose a model, a mode or the stop limits.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python" / "r3"), str(ROOT / "python")]
import export_pi_testset as f0  # noqa: E402

GOLDEN_CORRECT = {3: 3747, 1: 3746}  # of 4,000 images by mode, M1/M2 = 5000/10000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="output folder, outside the repository")
    ap.add_argument("--cifar", type=Path, default=f0.BATCH.parent, help="folder cifar-10-batches-py")
    ap.add_argument("--npz", type=Path, help="R3 model, default as in golden.py")
    ap.add_argument("--count", type=int, default=f0.COUNT, help="export only the first images")
    ap.add_argument("--mode", type=int, choices=(1, 3), default=3, help="stop mode of the bitstream")
    args = ap.parse_args()
    out = args.out.expanduser().resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit(f"the output folder must be outside the repository: {out}")
    if not 1 <= args.count <= f0.COUNT:
        sys.exit(f"--count must be in 1..{f0.COUNT}")
    import golden                   # reads --npz itself

    f0.BATCH = args.cifar.expanduser() / "test_batch"
    images, true = f0.load_test_set()
    f0.check(images.shape == (f0.COUNT, 32, 32, 3) and images.dtype == np.uint8,
             f"{f0.COUNT} images of 32x32x3 uint8")
    f0.check(np.bincount(true, minlength=4).tolist() == [f0.COUNT // 4] * 4, f"{f0.COUNT // 4} images per class")
    images, true = images[:args.count], true[:args.count]
    x = images.transpose(0, 3, 1, 2)
    scores = np.stack([np.concatenate([golden.forward(golden.view(x[i:i + 200], v))
                                       for i in range(0, len(x), 200)]) for v in range(4)])
    labels, views, _ = golden.adaptive(scores, args.mode)
    labels = labels.astype(np.uint8)
    correct = int((labels == true).sum())
    if args.count == f0.COUNT and args.mode in GOLDEN_CORRECT:
        f0.check(correct == GOLDEN_CORRECT[args.mode],
                 f"golden accuracy is {GOLDEN_CORRECT[args.mode]}/{f0.COUNT} (found {correct})")
    print(f"mode {args.mode}: {correct}/{args.count} correct, images with 1/2/4 views: "
          + "/".join(str(int((views == n).sum())) for n in (1, 2, 4)))

    files = {"images.bin": images.tobytes(), "true.bin": true.tobytes(), "golden.bin": labels.tobytes()}
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    meta = {"design": "r3", "mode": args.mode, "count": args.count, "classes": f0.CLASS_NAMES,
            "model_sha256": hashlib.sha256(golden.NPZ.read_bytes()).hexdigest(),
            "sha256": {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files}}
    f0.check(all(meta["sha256"][k] == hashlib.sha256(v).hexdigest() for k, v in files.items()),
             f"files read back from {out} are identical")
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"R3_TESTSET_DONE {args.count} images in {out}")


if __name__ == "__main__":
    main()
