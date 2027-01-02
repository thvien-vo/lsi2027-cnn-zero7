"""Write four_classes.npz, the CIFAR-10 file of the R3 training, from the official CIFAR-10 training batches.

  python python/r3/make_four_classes.py                                  # downloads CIFAR-10 if needed
  python python/r3/make_four_classes.py --cifar DIR --out FILE           # DIR holds cifar-10-batches-py

Arrays: train_all_x (uint8, 20000 x 3 x 32 x 32) and train_all_y (cat 0, dog 1, deer 2, horse 3), the 20,000
training images of the four classes in CIFAR-10 order. Only the training batches are read, no test image.
The bytes of the file differ from the entry in configs/kit.sha256 (another compression), so the script checks
the SHA-256 of the two arrays instead. python/r3/golden.py gives the stored R3 validation scores with them.
"""
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import data  # noqa: E402

SHA = "aa12485d4c75d08ad40f5c86c6857715f9c9d2e77a9508b5d9d97bfa58ec710d"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cifar", default=data.ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "data/r3_kit/data/four_classes.npz")
    a = ap.parse_args()
    from torchvision.datasets import CIFAR10
    have = (Path(a.cifar) / "cifar-10-batches-py").is_dir()
    tr = CIFAR10(root=a.cifar, train=True, download=not have)
    x, y = data._select(tr.data, np.array(tr.targets))
    x, y = x.numpy(), y.numpy().astype(np.int64)
    sha = hashlib.sha256(x.tobytes() + y.astype("<i8").tobytes()).hexdigest()
    if sha != SHA:
        sys.exit(f"FAIL: SHA-256 of the arrays is {sha}, expected {SHA}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, train_all_x=x, train_all_y=y)
    print(f"FOUR_CLASSES_OK {len(x)} images, per class {np.bincount(y).tolist()} -> {a.out}")
