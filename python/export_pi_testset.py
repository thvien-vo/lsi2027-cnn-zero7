"""M05 step 5 - Export the 4,000 test images for pi/bench.py on the Raspberry Pi.

Reads the CIFAR-10 test batch directly (pickle + numpy, no torch). The class mapping and the
image order are those of python/data.py: test-set order, cat 3 -> 0, dog 5 -> 1, deer 4 -> 2,
horse 7 -> 3.
Files in the output folder (must be outside the repository):
  images.bin   4,000 x 3,072 bytes, wire order of the spec (row, column, channel R, G, B)
  true.bin     4,000 x uint8, true labels
  golden.bin   4,000 x uint8, golden model labels (python/out/golden_test_labels.npy)
  meta.json    image count, class names, SHA-256 of each file
Nothing is written if a check fails.
Usage: python3 python/export_pi_testset.py [--out ~/m05_testset]
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit("numpy is missing. Install it with: sudo apt install python3-numpy")

ROOT = Path(__file__).resolve().parent.parent
BATCH = ROOT / "python" / "out" / "cifar_raw" / "cifar-10-batches-py" / "test_batch"
GOLDEN = ROOT / "python" / "out" / "golden_test_labels.npy"
VEC = ROOT / "tb" / "vectors"
CIFAR_TO_SPEC = {3: 0, 5: 1, 4: 2, 7: 3}   # cat, dog, deer, horse
CLASS_NAMES = ["cat", "dog", "deer", "horse"]
COUNT = 4000
GOLDEN_CORRECT = 3266


def check(ok, msg):
    if not ok:
        sys.exit("CHECK FAILED: " + msg)
    print("check OK: " + msg)


def load_test_set():
    with open(BATCH, "rb") as f:
        batch = pickle.load(f, encoding="latin1")
    labels = np.array(batch["labels"])
    keep = np.isin(labels, list(CIFAR_TO_SPEC))
    # stored as channel, row, column; the wire order is row, column, channel
    images = batch["data"][keep].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    true = np.array([CIFAR_TO_SPEC[int(v)] for v in labels[keep]], dtype=np.uint8)
    return images, true


def compare_vectors(images, true, golden):
    """Return (number of test_<i> vectors, list of differences)."""
    n, bad = 0, []
    for m in json.loads((VEC / "manifest.json").read_text()):
        if not m["source"].startswith("test_"):
            continue
        n += 1
        i, tag = int(m["source"][5:]), "%03d" % m["index"]
        image = bytes(int(t, 16) for t in (VEC / ("img_%s.hex" % tag)).read_text().split())
        labels = [int(t) for t in (VEC / ("label_%s.txt" % tag)).read_text().split()]
        if image != images[i].tobytes():
            bad.append("image %s" % tag)
        if labels != [golden[i], true[i]] or labels != [m["golden_label"], m["true_label"]]:
            bad.append("label %s" % tag)
    return n, bad


def main():
    ap = argparse.ArgumentParser(description="Export the test set for pi/bench.py.")
    ap.add_argument("--out", default="~/m05_testset", help="output folder, outside the repository")
    out = Path(ap.parse_args().out).expanduser().resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit("the output folder must be outside the repository: %s" % out)

    images, true = load_test_set()
    golden = np.load(GOLDEN)
    check(images.shape == (COUNT, 32, 32, 3) and images.dtype == np.uint8,
          "%d images of 32x32x3 uint8" % COUNT)
    per_class = np.bincount(true, minlength=4).tolist()
    check(per_class == [COUNT // 4] * 4, "%d images per class" % (COUNT // 4))
    check(golden.shape == (COUNT,) and golden.min() >= 0 and golden.max() <= 3,
          "%d golden labels in 0..3" % COUNT)
    correct = int((golden == true).sum())
    check(correct == GOLDEN_CORRECT, "golden accuracy is %d/%d (found %d)"
          % (GOLDEN_CORRECT, COUNT, correct))
    n, bad = compare_vectors(images, true, golden)
    check(n > 0 and not bad, "%d test_<i> vectors equal image, true label and golden label i%s"
          % (n, " (differences: %s)" % ", ".join(bad) if bad else ""))

    files = {"images.bin": images.tobytes(), "true.bin": true.tobytes(),
             "golden.bin": golden.astype(np.uint8).tobytes()}
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    meta = {"count": COUNT, "classes": CLASS_NAMES,
            "sha256": {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                       for name in files}}
    check(all(meta["sha256"][k] == hashlib.sha256(v).hexdigest() for k, v in files.items()),
          "files read back from %s are identical" % out)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    for name, data in files.items():
        print("%-10s %9d bytes  sha256 %s" % (name, len(data), meta["sha256"][name]))
    print("TESTSET_DONE %d images in %s" % (COUNT, out))


if __name__ == "__main__":
    main()
