"""Choose 200 test images that exercise the W1A2-R4 RTL and write tb/r4/set200.csv.

  python python/r4/select_vectors.py --cifar DIR [--scores FILE.npy]

The set only verifies the hardware. It is not used to choose a model, a mode or a stop limit.
Fixed rule, in this order, without repetition. Distances and scores come from the integer golden
model (python/r3/golden.py, MODE 3), and equal values are ordered by the image index.

  m1_above, m1_below   10 images each: one-view margin closest to M1 = 5,000, >= M1 and < M1
  m2_above, m2_below   10 images each: two-view margin closest to M2 = 10,000, only images that reach
                       view 2, >= M2 and < M2
  max_margin           10 images: largest final margin
  max_score            10 images: largest |sum| of any class after one, two or four views
  two_views            random images with two views until the set has 30
  four_views           random images with four views until the set has 40
  random               random images, the class with the fewest images so far first, up to 200

The random order is numpy.random.default_rng(2027).permutation(4000). --scores is an array 4 x 4,000 x 4
(view, image, class) of golden scores; without it they are computed, which takes some minutes. The
scores of the chosen images are always computed again and compared. Needs the R3 model, see docs/r3.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python" / "r3"), str(ROOT / "python")]
import export_pi_testset as f0  # noqa: E402

OUT = ROOT / "tb/r4/set200.csv"
SIZE, TWO, FOUR = 200, 30, 40


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cifar", type=Path, default=f0.BATCH.parent, help="folder cifar-10-batches-py")
    ap.add_argument("--npz", type=Path, help="R3 model, default as in python/r3/golden.py")
    ap.add_argument("--scores", type=Path, help="golden scores of the 4,000 images, made earlier")
    args = ap.parse_args()
    import golden                   # reads --npz itself

    f0.BATCH = args.cifar.expanduser() / "test_batch"
    images, true = f0.load_test_set()
    x = images.transpose(0, 3, 1, 2)

    def forward(part):
        return np.stack([np.concatenate([golden.forward(golden.view(part[i:i + 100], v))
                                         for i in range(0, len(part), 100)]) for v in range(4)])

    s = np.load(args.scores) if args.scores else forward(x)
    f0.check(s.shape == (4, f0.COUNT, 4), "scores are 4 views x 4,000 images x 4 classes")
    label, views, total = golden.adaptive(s, 3)
    sums = np.cumsum(s, 0)
    top = np.sort(sums, -1)
    margin = top[..., 3] - top[..., 2]                          # after 1, 2, 3, 4 views
    final = margin[views - 1, np.arange(f0.COUNT)]
    size = np.max([np.where(views >= v, np.abs(sums[v - 1]).max(-1), 0) for v in (1, 2, 4)], 0)
    order = np.random.default_rng(2027).permutation(f0.COUNT)
    chosen = {}

    def take(name, candidates, n):
        for i in candidates:
            if n <= 0:
                return
            if int(i) not in chosen:
                chosen[int(i)] = name
                n -= 1

    def closest(m, limit, mask):
        return sorted(np.flatnonzero(mask), key=lambda i: (abs(int(m[i]) - limit), i))

    m1, m2, later = margin[0], margin[1], views > 1
    take("m1_above", closest(m1, golden.M1, m1 >= golden.M1), 10)
    take("m1_below", closest(m1, golden.M1, m1 < golden.M1), 10)
    take("m2_above", closest(m2, golden.M2, later & (m2 >= golden.M2)), 10)
    take("m2_below", closest(m2, golden.M2, later & (m2 < golden.M2)), 10)
    take("max_margin", np.argsort(-final, kind="stable"), 10)
    take("max_score", np.argsort(-size, kind="stable"), 10)
    for name, v, n in (("two_views", 2, TWO), ("four_views", 4, FOUR)):
        take(name, [i for i in order if views[i] == v], n - sum(views[i] == v for i in chosen))
    while len(chosen) < SIZE:
        c = np.bincount([true[i] for i in chosen], minlength=4).argmin()
        take("random", [i for i in order if true[i] == c], 1)

    ids = list(chosen)
    f0.check(np.array_equal(forward(x[ids]), s[:, ids]), f"scores of the {SIZE} images computed again")
    with OUT.open("w", newline="\n") as f:
        f.write("test_index,group,class,label,views,margin," +
                ",".join(f"v{v}c{c}" for v in range(4) for c in range(4)) + "\n")
        for i in ids:
            row = [i, chosen[i], true[i], label[i], views[i], final[i], *s[:, i].ravel()]
            f.write(",".join(map(str, row)) + "\n")
    print("images per class", np.bincount(true[ids], minlength=4).tolist(),
          "views 1/2/4", [int((views[ids] == v).sum()) for v in (1, 2, 4)],
          "of", [int((views == v).sum()) for v in (1, 2, 4)])
    print("largest final margin", final[ids].max(), "largest |sum|", size[ids].max(), "-> in all images", size.max())


if __name__ == "__main__":
    main()
