"""Download real photos of the four classes as extra training images.

  pip install datasets pillow
  python python/r3/real_data.py data/extra/real_4cls --kit data/r3_kit          # run it again to resume

Sources: microsoft/cats_vs_dogs (cat, dog), Rapidata/Animals-10 (cat, dog, horse), rmokady/SDIP_horse (horse), all
from Hugging Face without an account, and iNaturalist photos of the deer family with a Creative Commons license
(CC0, BY or BY-NC). The list comes from GBIF, ten years with the same share, the photos from the AWS open-data bucket.

Every photo gives two 32 x 32 candidates, the whole centre square and its inner 70%. The two teachers of the kit
choose the better one and drop photos in which they do not see the class (tracks, far animals, wrong labels).
Near copies of our validation images and of the 10,000 CIFAR-10 test images are dropped too. Test labels are not used.
Output: <out>_x.npy, <out>_y.npy (cat 0, dog 1, deer 2, horse 3) and <out>_deer.csv with the photo credits.
"""
import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from extra_data import nearest

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("cat", "dog", "deer", "horse")
GBIF = "https://api.gbif.org/v1/occurrence/search?"
INAT, CERVIDAE = "50c9509d-22c7-4a22-a47d-8c48425ef4a7", 5298      # iNaturalist research-grade set, deer family
LICENSES = ("/publicdomain/", "/licenses/by/", "/licenses/by-nc/")


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lsi2027-cnn-zero7 (student project)"}), timeout=30) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * 2 ** k)


def deer_list(path, n):
    """CSV with photo id, url, license, credit and observation. One photo per observation."""
    if path.exists() and path.stat().st_size:
        return list(csv.reader(path.open()))[:n]
    rows, years = [], range(2025, 2015, -1)
    for k, year in enumerate(years):
        off, want = 0, n * (k + 1) // len(years)
        while len(rows) < want and off < 99000:             # GBIF does not go beyond offset 100,000
            q = dict(datasetKey=INAT, taxonKey=CERVIDAE, mediaType="StillImage", year=year, limit=300, offset=off)
            r = json.loads(get(GBIF + urllib.parse.urlencode(q)))
            for o in r["results"]:
                for m in o.get("media", []):
                    u = m.get("identifier", "")
                    if "/inaturalist-open-data." in u and "/original." in u and any(v in m.get("license", "") for v in LICENSES):
                        rows.append([u.split("/")[-2], u.replace("/original.", "/small."), m["license"], m.get("rightsHolder", ""), o["key"]])
                        break
            off += 300
            if r["endOfRecords"]:
                break
        print(f"  deer list {len(rows)} (until {year})", flush=True)
    assert rows, "GBIF returned no deer photos"
    with open(f"{path}.tmp", "w", newline="") as f:
        csv.writer(f).writerows(rows[:n])
    os.replace(f"{path}.tmp", path)
    return rows[:n]


def deer_files(rows, folder):
    folder.mkdir(parents=True, exist_ok=True)

    def one(r):
        p = folder / f"{r[0]}.jpg"
        if not p.exists():
            try:
                b = get(r[1], 3)
            except Exception:
                return None
            t = p.with_suffix(".part")
            t.write_bytes(b); t.rename(p)
        return p
    with ThreadPoolExecutor(16) as ex:
        out = []
        for k, p in enumerate(ex.map(one, rows)):
            out += [p] if p else []
            if k % 2000 == 1999:
                print(f"  deer photos {k + 1}", flush=True)
    return out


class Photos(torch.utils.data.Dataset):
    """Item: the two candidates of photo i and 1, or zeros and 0 if the photo cannot be used."""
    def __init__(self, load, n):
        self.load, self.n = load, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        try:
            im = self.load(i).convert("RGB")
            s = min(im.size)
            if s < 32:
                raise ValueError("too small")
            c = []
            for z in (s, int(0.7 * s)):
                x0, y0 = (im.width - z) // 2, (im.height - z) // 2
                c.append(np.asarray(im.resize((32, 32), Image.BICUBIC, box=(x0, y0, x0 + z, y0 + z))))
            return torch.from_numpy(np.stack(c).transpose(0, 3, 1, 2).copy()), 1
        except Exception:
            return torch.zeros(2, 3, 32, 32, dtype=torch.uint8), 0


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=ROOT / "data/splits/split_indices.npz")
    ap.add_argument("--deer", type=int, default=40000, help="iNaturalist photos to download")
    ap.add_argument("--max-horse", type=int, default=60000, help="photos used from SDIP_horse")
    ap.add_argument("--min-prob", type=float, default=0.3, help="smallest teacher probability of the class")
    ap.add_argument("--min-dist", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    a.kit = a.kit.expanduser().resolve()
    sys.path[:0] = [str(a.kit), str(a.kit / "source")]
    import council
    from datasets import load_dataset
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = [council.load_teacher(a.kit / "teachers" / n, dev) for n in ("teacher_r18_w64_95k.pt", "teacher2_resnet34_w64_95k_pet.pt")]
    a.out.parent.mkdir(parents=True, exist_ok=True)

    d = np.load(a.kit / "data/four_classes.npz")["train_all_x"]
    d = d.transpose(0, 3, 1, 2) if d.shape[-1] == 3 else d
    val = [d[np.load(a.split)["validation_indices"]], np.load(a.kit / "data/cinic10_imagenet_4cls.npz")["val_ood_x"]]
    test = load_dataset("uoft-cs/cifar10", split="test")
    val.append(np.stack([np.asarray(im.convert("RGB")) for im in test["img"]]).transpose(0, 3, 1, 2))
    ref = torch.cat([torch.from_numpy(np.ascontiguousarray(v)) for v in val])
    ref = torch.cat([ref, ref.flip(3)]).flatten(1).to(dev).float()

    def hf(name, labels, want=None):
        """labels: the label column, or our class if the whole set is one class (then at most want photos)."""
        ds = load_dataset(name, split="train")
        if isinstance(labels, int):
            idx = np.random.default_rng(0).permutation(len(ds))[:want]
            return (lambda i: ds[int(idx[i])]["image"]), np.full(len(idx), labels)
        names = [s.lower() for s in ds.features[labels].names]
        y = np.array([NAMES.index(names[v]) if names[v] in NAMES else -1 for v in ds[labels]])
        idx = np.flatnonzero(y >= 0)
        return (lambda i: ds[int(idx[i])]["image"]), y[idx]

    def deer():
        files = deer_files(deer_list(Path(f"{a.out}_deer.csv"), a.deer), a.out.parent / "inat_deer")
        return (lambda i: Image.open(io.BytesIO(files[i].read_bytes()))), np.full(len(files), 2)

    xs, ys = [], []
    for tag, src in (("cats_vs_dogs", lambda: hf("microsoft/cats_vs_dogs", "labels")),
                     ("animals_10", lambda: hf("Rapidata/Animals-10", "label")),
                     ("sdip_horse", lambda: hf("rmokady/SDIP_horse", 3, a.max_horse)),
                     ("inat_deer", deer)):
        part = Path(f"{a.out}_{tag}.npz")                       # finished sources are not read again
        if not part.exists():
            load, y = src()
            keep_x, keep_y, bad, unseen, copies = [], [], 0, 0, 0
            dl = torch.utils.data.DataLoader(Photos(load, len(y)), batch_size=512, num_workers=a.workers)
            pos = 0
            for c, ok in dl:
                yb = torch.from_numpy(y[pos:pos + len(ok)]).to(dev); pos += len(ok)
                c, good = c.to(dev), ok.to(dev).bool()
                with torch.no_grad():
                    p = [torch.softmax(sum(t(c[:, k].float() / 255) for t in T) / len(T), 1).gather(1, yb[:, None])[:, 0] for k in (0, 1)]
                second = p[1] > p[0]
                x = torch.where(second[:, None, None, None], c[:, 1], c[:, 0])
                seen = torch.maximum(p[0], p[1]) >= a.min_prob
                new = torch.from_numpy(nearest(x, ref)).to(dev) >= a.min_dist
                bad += int((~good).sum()); unseen += int((good & ~seen).sum()); copies += int((good & seen & ~new).sum())
                m = good & seen & new
                keep_x.append(x[m].cpu().numpy()); keep_y.append(yb[m].cpu().numpy())
            x, y2 = np.concatenate(keep_x), np.concatenate(keep_y).astype(np.int64)
            print(f"{tag}: {len(y)} photos, kept {len(y2)} {np.bincount(y2, minlength=4).tolist()}, unreadable {bad}, "
                  f"class not seen by the teachers {unseen}, near copies {copies}", flush=True)
            with open(f"{part}.tmp", "wb") as f:
                np.savez(f, x=x, y=y2)
            os.replace(f"{part}.tmp", part)
        z = np.load(part)
        xs.append(z["x"]); ys.append(z["y"])
    x, y = np.concatenate(xs), np.concatenate(ys)
    np.save(f"{a.out}_x.npy", x); np.save(f"{a.out}_y.npy", y)
    print(f"REAL_DONE {len(y):,} photos {dict(zip(NAMES, np.bincount(y, minlength=4).tolist()))}")


if __name__ == "__main__":
    main()
