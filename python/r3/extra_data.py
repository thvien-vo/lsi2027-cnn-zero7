"""Keep the four classes of a generated CIFAR-10 style file as extra training images.

  python python/r3/extra_data.py data/extra/edm_1m.npz data/extra/edm_1m_4cls --val data/r3_kit/data/four_classes.npz

Input:  npz with one uint8 image array (N x 32 x 32 x 3 or N x 3 x 32 x 32) and one integer label array in
        CIFAR-10 order, as in the EDM files of Wang et al. (ICML 2023) and in CIFAR-5m. It is read in parts,
        so a file larger than the memory works too.
Output: <out>_x.npy (uint8 N x 3 x 32 x 32) and <out>_y.npy (cat 0, dog 1, deer 2, horse 3).

The generator was trained on the 50,000 CIFAR-10 training images. Our 2,000 validation images are among them, so
generated images that nearly copy a validation image (also mirrored) are dropped. The 10,000 test images were not
used by the generator.
"""
import argparse
import zipfile
from pathlib import Path
import numpy as np
import torch

CIFAR = {3: 0, 5: 1, 4: 2, 7: 3}                    # CIFAR-10 label -> ours
ROOT = Path(__file__).resolve().parents[2]


def arrays(path):
    """Name, shape and dtype of every array in an npz, without reading the data."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            with z.open(n) as f:
                v = np.lib.format.read_magic(f)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
                assert not fortran
                out[n] = (shape, dtype)
    return out


def parts(path, name, shape, n):
    """The array in parts of n images."""
    with zipfile.ZipFile(path) as z, z.open(name) as f:
        v = np.lib.format.read_magic(f)
        (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        size = int(np.prod(shape[1:]))
        for i in range(0, shape[0], n):
            k = min(n, shape[0] - i)
            buf = f.read(k * size)
            assert len(buf) == k * size, "the file is not complete, download it again"
            yield i, np.frombuffer(buf, np.uint8).reshape(k, *shape[1:])


@torch.no_grad()
def nearest(x, ref):
    """Root mean square distance (0..255) of every image to the nearest reference image."""
    a, out = x.flatten(1).float(), []
    for p in a.split(4096):
        d = (p * p).sum(1, keepdim=True) + (ref * ref).sum(1)[None] - 2 * p @ ref.T
        out.append((d.min(1)[0].clamp_min(0) / ref.shape[1]).sqrt())
    return torch.cat(out).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("npz", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--val", type=Path, required=True, help="four_classes.npz with the 20,000 CIFAR-10 training images")
    ap.add_argument("--split", type=Path, default=ROOT / "data/splits/split_indices.npz")
    ap.add_argument("--min-dist", type=float, default=12.0, help="smallest allowed distance to a validation image")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    c = np.load(a.val)
    v = c["train_all_x"]
    v = v.transpose(0, 3, 1, 2) if v.shape[-1] == 3 else v
    v = torch.from_numpy(np.ascontiguousarray(v[np.load(a.split)["validation_indices"]])).to(dev).float()
    ref = torch.cat([v, v.flip(3)]).flatten(1)

    info = arrays(a.npz)
    xs = [n for n, (s, t) in info.items() if len(s) == 4 and t == np.uint8]
    ys = [n for n, (s, t) in info.items() if t.kind in "iu" and np.prod(s) == s[0]]
    assert len(xs) == 1 and len(ys) == 1, f"expected one image and one label array, found {info}"
    y = np.load(a.npz)[ys[0][:-4]].reshape(-1)
    shape = info[xs[0]][0]
    assert len(y) == shape[0] and y.min() >= 0 and y.max() <= 9, "labels are not CIFAR-10 labels"
    lut = np.full(10, -1)
    for k, n in CIFAR.items():
        lut[k] = n
    y = lut[y]
    print(f"{a.npz.name}: {shape[0]:,} images, of our classes {[int((y == k).sum()) for k in range(4)]} (cat, dog, deer, horse)", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{a.out}_x.tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(int((y >= 0).sum()), 3, 32, 32))
    keep_y, n, copies = [], 0, 0
    for i, p in parts(a.npz, xs[0], shape, 50000):
        m = y[i:i + len(p)]
        p, m = p[m >= 0], m[m >= 0]
        if p.shape[-1] == 3:
            p = p.transpose(0, 3, 1, 2)
        p = np.ascontiguousarray(p)
        ok = nearest(torch.from_numpy(p).to(dev), ref) >= a.min_dist
        copies += int((~ok).sum())
        mm[n:n + ok.sum()] = p[ok]
        keep_y.append(m[ok]); n += int(ok.sum())
    final = np.lib.format.open_memmap(f"{a.out}_x.npy", mode="w+", dtype=np.uint8, shape=(n, 3, 32, 32))
    for i in range(0, n, 50000):
        final[i:i + 50000] = mm[i:min(i + 50000, n)]
    final.flush()
    del mm, final
    tmp.unlink()
    keep_y = np.concatenate(keep_y)
    np.save(f"{a.out}_y.npy", keep_y.astype(np.int64))
    print(f"EXTRA_DONE kept {n:,} images {np.bincount(keep_y, minlength=4).tolist()}, dropped {copies} near copies of validation images")


if __name__ == "__main__":
    main()
