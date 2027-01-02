"""Real test images for r3_network.tex and r3_stop_rule.tex, written to docs/figures/examples/.

Runs the integer golden model (python/r3/golden.py) in the four views on the 4,000 CIFAR-10 test images of
the four classes, checks the number of images that stop after 1, 2 and 4 views, and takes the image with the
smallest index of each branch. The views come from golden.view(), the same column order as in the RTL.
Image numbers are positions in the CIFAR-10 test batch (0 to 9,999). Some minutes on a CPU.

  python docs/figures/r3_examples.py --cifar cifar-10-batches-py --scores r3_test_views.npz

--scores keeps the scores (array "scores", 4 x 4,000 x 4), so that a second run does not need the model run.
"""
import argparse
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "python" / "r3"), str(ROOT / "python")]
import export_pi_testset as f0  # noqa: E402

EXPECTED = {1: 3769, 2: 110, 4: 121}


def run(job):
    import golden
    x, v = job
    return golden.forward(golden.view(x, v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cifar", type=Path, default=f0.BATCH.parent, help="folder cifar-10-batches-py")
    ap.add_argument("--scores", type=Path, help="file with the scores, written if it does not exist")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    f0.BATCH = args.cifar.expanduser() / "test_batch"
    images, true = f0.load_test_set()
    with open(f0.BATCH, "rb") as f:
        number = np.flatnonzero(np.isin(pickle.load(f, encoding="latin1")["labels"], list(f0.CIFAR_TO_SPEC)))
    x = images.transpose(0, 3, 1, 2)
    if args.scores and args.scores.exists():
        s = np.load(args.scores)["scores"]
    else:
        with Pool(args.jobs) as p:
            r = p.map(run, [(x[i:i + 100], v) for v in range(4) for i in range(0, len(x), 100)], 1)
        s = np.concatenate(r).reshape(4, len(x), 4)
        if args.scores:
            np.savez(args.scores, scores=s)

    sys.argv = sys.argv[:1]         # golden.py reads the command line itself
    import golden
    label, n, _ = golden.adaptive(s, 3)
    top = np.sort(np.cumsum(s, 0), -1)
    margin = top[..., 3] - top[..., 2]
    for k, want in EXPECTED.items():
        f0.check(int((n == k).sum()) == want, f"{want} images stop after {k} view(s)")
    first = int(np.flatnonzero((true <= 1) & (label == true))[0])
    print(f"network: first correct cat or dog is #{number[first]}, {f0.CLASS_NAMES[true[first]]}")

    (HERE / "examples").mkdir(exist_ok=True)

    def save(i, v):
        im = golden.view(x[i:i + 1], v)[0].transpose(1, 2, 0)
        Image.fromarray(im.repeat(8, 0).repeat(8, 1)).save(HERE / "examples" / f"test_{number[i]}_view{v}.png")

    save(first, 0)
    for k in EXPECTED:
        i = int(np.flatnonzero(n == k)[0])
        print(f"{k} view(s): #{number[i]} true {f0.CLASS_NAMES[true[i]]} pred {f0.CLASS_NAMES[label[i]]}, "
              f"margin after 1 view {margin[0, i]:,}, after 2 views {margin[1, i]:,}")
        for v in range(k):
            save(i, v)


if __name__ == "__main__":
    main()
