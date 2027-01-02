"""Z7 data: the fixed 4-class CIFAR-10 split of M01, the 10-class variant, CINIC-10 extra data.

4-class split (same as python/data.py, seed 2027): train 18,000 / val 2,000 from the CIFAR-10
training set, test = the 4,000 official test images. The test set is only returned to
final_test.py (see TEST_GUARD there).
10-class variant: all CIFAR-10 training images except the 2,000 4-class validation images
(so the same val set is used for model selection); labels are the CIFAR-10 indices.
CINIC-10 extra data: an .npz with train_x (N,3,32,32 uint8) and train_y (spec labels 0..3),
for example cinic10_imagenet_4cls.npz (ImageNet part of CINIC-10 only). Exact and near
duplicates of the CIFAR-10 4-class val and test images are removed before training.
Offline/testing: --data-npz FILE with train_x/train_y/val_x/val_y/test_x/test_y replaces CIFAR-10.
"""

import hashlib
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import data as m01_data  # noqa: E402  (python/data.py: split seed and CIFAR folder)

CIFAR_TO_SPEC, CIFAR_ROOT, SEED = m01_data.CIFAR_TO_SPEC, m01_data.ROOT, m01_data.SEED

CLASS_NAMES = ["cat", "dog", "deer", "horse"]


def _cifar(train):
    from torchvision.datasets import CIFAR10
    have = os.path.isdir(os.path.join(CIFAR_ROOT, "cifar-10-batches-py"))
    ds = CIFAR10(root=CIFAR_ROOT, train=train, download=not have)
    return ds.data, np.array(ds.targets)


def _split_perm(n4):
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(n4, generator=g)
    n_val = n4 // 10
    return perm[n_val:].numpy(), perm[:n_val].numpy()


def _nchw(x):
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).contiguous()


def load(n_cls=4, data_npz=None, with_test=False):
    """Returns dict train/val[/test] of (x uint8 N,3,32,32, y int64). val/test labels are 0..3."""
    if data_npz:
        d = np.load(data_npz)
        out = {"train": (torch.from_numpy(d["train_x"]), torch.from_numpy(d["train_y"]).long()),
               "val": (torch.from_numpy(d["val_x"]), torch.from_numpy(d["val_y"]).long())}
        if with_test:
            out["test"] = (torch.from_numpy(d["test_x"]), torch.from_numpy(d["test_y"]).long())
        if n_cls == 10:
            raise SystemExit("--classes 10 needs the real CIFAR-10 (not --data-npz)")
        return out
    imgs, labels = _cifar(True)
    keep = np.flatnonzero(np.isin(labels, list(CIFAR_TO_SPEC)))      # 4-class images, original order
    y4 = np.array([CIFAR_TO_SPEC[int(v)] for v in labels[keep]], dtype=np.int64)
    tr_pos, va_pos = _split_perm(len(keep))                           # positions in the 4-class subset
    out = {"val": (_nchw(imgs[keep[va_pos]]), torch.from_numpy(y4[va_pos]))}
    if n_cls == 4:
        out["train"] = (_nchw(imgs[keep[tr_pos]]), torch.from_numpy(y4[tr_pos]))
    else:
        mask = np.ones(len(labels), bool)
        mask[keep[va_pos]] = False                                    # the 4-class val never trains
        out["train"] = (_nchw(imgs[mask]), torch.from_numpy(labels[mask].astype(np.int64)))
    if with_test:
        ti, tl = _cifar(False)
        k = np.isin(tl, list(CIFAR_TO_SPEC))
        out["test"] = (_nchw(ti[k]), torch.from_numpy(np.array([CIFAR_TO_SPEC[int(v)] for v in tl[k]])))
    return out


def load_test_only(data_npz=None):
    """Only final_test.py may call this."""
    if data_npz:
        d = np.load(data_npz)
        return torch.from_numpy(d["test_x"]), torch.from_numpy(d["test_y"]).long()
    ti, tl = _cifar(False)
    k = np.isin(tl, list(CIFAR_TO_SPEC))
    return _nchw(ti[k]), torch.from_numpy(np.array([CIFAR_TO_SPEC[int(v)] for v in tl[k]], dtype=np.int64))


def _thumb(x):
    """8x8 grey thumbnails (float32, zero-mean unit-norm) for near-duplicate search."""
    g = x.float().mean(1, keepdim=True)
    t = torch.nn.functional.avg_pool2d(g, 4).flatten(1)
    t = t - t.mean(1, keepdim=True)
    return t / t.norm(dim=1, keepdim=True).clamp_min(1e-6)


def load_cinic(path, protect, thr=0.995, log=print):
    """Load extra 4-class data and drop exact/near duplicates of the protected (val+test) images.

    protect: uint8 tensor (M,3,32,32). Near duplicate = cosine similarity of the 8x8 grey
    thumbnails >= thr (also checked for the horizontal flip).
    """
    d = np.load(path)
    x = torch.from_numpy(d["train_x"]).contiguous()
    y = torch.from_numpy(d["train_y"]).long()
    assert x.dtype == torch.uint8 and x.shape[1:] == (3, 32, 32), x.shape
    assert int(y.min()) >= 0 and int(y.max()) <= 3
    ph = {hashlib.sha1(a.numpy().tobytes()).hexdigest() for a in protect}
    exact = np.array([hashlib.sha1(a.numpy().tobytes()).hexdigest() in ph for a in x])
    tp = _thumb(protect)
    near = np.zeros(len(x), bool)
    for k in range(0, len(x), 4096):
        xb = x[k:k + 4096]
        s1 = (_thumb(xb) @ tp.T).amax(1)
        s2 = (_thumb(xb.flip(3)) @ tp.T).amax(1)
        near[k:k + len(xb)] = (torch.maximum(s1, s2) >= thr).numpy()
    drop = exact | near
    log(f"extra data {os.path.basename(path)}: {len(x)} images, removed {int(exact.sum())} exact and "
        f"{int((near & ~exact).sum())} near duplicates of the {len(protect)} CIFAR val+test images "
        f"(thumbnail cosine >= {thr}); kept {int((~drop).sum())}, per class "
        f"{torch.bincount(y[torch.from_numpy(~drop)], minlength=4).tolist()}")
    keep = torch.from_numpy(~drop)
    return x[keep], y[keep]
