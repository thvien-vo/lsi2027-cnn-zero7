"""M01 - 4-class data (cat/dog/deer/horse) from CIFAR-10.

CIFAR label -> spec label: cat 3 -> 0, dog 5 -> 1, deer 4 -> 2, horse 7 -> 3.
The original 4-class training set has 20,000 images, split 90/10 with seed 2027;
the test set has 4,000 images. Images are stored as uint8 NCHW (N, 3, 32, 32);
normalization is done inside the model.
"""

import os
import sys

import numpy as np
import torch

SEED = 2027
CIFAR_TO_SPEC = {3: 0, 5: 1, 4: 2, 7: 3}   # cat, dog, deer, horse
CLASS_NAMES = ["cat", "dog", "deer", "horse"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "cifar_raw")


def _select(images, labels):
    keep = np.isin(labels, list(CIFAR_TO_SPEC))
    x = images[keep]                                   # N,32,32,3 uint8 (HWC)
    y = np.array([CIFAR_TO_SPEC[int(v)] for v in labels[keep]], dtype=np.int64)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y)


def load_splits(root=ROOT):
    """Return a dict with train/val/test, each entry being (x uint8 N,3,32,32; y int64 N)."""
    from torchvision.datasets import CIFAR10
    tr = CIFAR10(root=root, train=True, download=True)
    te = CIFAR10(root=root, train=False, download=True)
    x_all, y_all = _select(tr.data, np.array(tr.targets))
    x_te, y_te = _select(te.data, np.array(te.targets))
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(x_all), generator=g)
    n_val = len(x_all) // 10
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    return {
        "train": (x_all[tr_idx], y_all[tr_idx]),
        "val": (x_all[val_idx], y_all[val_idx]),
        "test": (x_te, y_te),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    s = load_splits()
    for k in ("train", "val", "test"):
        x, y = s[k]
        per = torch.bincount(y, minlength=4).tolist()
        print(f"{k}: {len(x)} images, shape {tuple(x.shape)}, dtype {x.dtype}, "
              f"per class {dict(zip(CLASS_NAMES, per))}")
    assert len(s["train"][0]) == 18000 and len(s["val"][0]) == 2000
    assert len(s["test"][0]) == 4000
    assert torch.bincount(s["test"][1]).tolist() == [1000] * 4
    print("DATA_OK: train 18000, val 2000, test 4000, 1000 per class in test")


if __name__ == "__main__":
    main()
