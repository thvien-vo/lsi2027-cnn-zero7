"""Webcam test set: read a folder of photos and preprocess them like the Raspberry Pi host.

Folder layout: <root>/<class>/<image files>, class in {cat, dog, deer, horse}.
Preprocessing (pi_preprocess): RGB, centre crop to a square, resize to 32x32 with area
averaging, uint8. The Pi host must use the same function (assumption until the Pi code is
fixed; change it here and on the Pi together).
Usage:
  python python/z7/webcam.py --root webcam_photos --save python/out/z7/webcam.npz
  python python/z7/webcam.py --root webcam_photos --eval-run python/out/z7/<qat run>
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from z7data import CLASS_NAMES  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def pi_preprocess(rgb):
    """rgb: HxWx3 uint8 -> 3x32x32 uint8 (centre square crop, INTER_AREA resize)."""
    import cv2
    h, w = rgb.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = rgb[y0:y0 + s, x0:x0 + s]
    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(small.transpose(2, 0, 1)).astype(np.uint8)


def load_folder(root):
    import cv2
    xs, ys, names = [], [], []
    for c, cname in enumerate(CLASS_NAMES):
        files = sorted(f for f in glob.glob(os.path.join(root, cname, "*")) if f.lower().endswith(EXTS))
        for f in files:
            bgr = cv2.imread(f, cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"skip unreadable {f}")
                continue
            xs.append(pi_preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            ys.append(c)
            names.append(os.path.relpath(f, root))
    if not xs:
        raise SystemExit(f"no images under {root}/<{'|'.join(CLASS_NAMES)}>/")
    return np.stack(xs), np.array(ys, dtype=np.int64), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--save", default=None, help="write an npz with x (N,3,32,32 uint8), y, names")
    ap.add_argument("--eval-run", default=None, help="QAT run folder with export/ (after final_test.py)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    x, y, names = load_folder(args.root)
    print(f"webcam set: {len(x)} images, per class {np.bincount(y, minlength=4).tolist()}")
    if args.save:
        np.savez_compressed(args.save, x=x, y=y, names=np.array(names))
        print(f"saved {args.save}")
    if args.eval_run:
        from intmodel import golden_infer, read_export
        p = read_export(os.path.join(args.eval_run, "export"))
        lab = np.concatenate([golden_infer(x[k:k + 256], p)[0] for k in range(0, len(x), 256)])
        print(f"golden integer accuracy on the webcam set: {(lab == y).mean() * 100:.2f}% ({int((lab == y).sum())}/{len(y)})")
        for c, n in enumerate(CLASS_NAMES):
            m = y == c
            if m.any():
                print(f"  {n:6s} {(lab[m] == c).mean() * 100:5.1f}% of {int(m.sum())}")


if __name__ == "__main__":
    main()
