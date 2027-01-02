"""Open the 4,000 official test images ONCE for the frozen W1A2-R3 model (integer golden, NumPy).

  python python/r3/final_test.py --yes-open-the-test-set

Run it only after the team has frozen the model, the mode and the stop limits. The test images were
already evaluated once on 2 January 2027 with all five modes (docs/r3.md), so the model, the mode and
the stop limits must not be changed because of a test result. The result file
results/r3/final_test.json names the model by SHA-256; a second run is refused.
--selftest checks the script on the validation images and writes nothing.
"""
import hashlib, json, sys, time
import numpy as np
import golden

OUT = golden.ROOT / "results/r3/final_test.json"
NAMES = ["cat", "dog", "deer", "horse"]


def evaluate(x, y):
    s = np.stack([np.concatenate([golden.forward(golden.view(x[i:i + 200], v)) for i in range(0, len(x), 200)]) for v in range(4)])
    res = {}
    for m in range(5):
        lab, n, _ = golden.adaptive(s, m)
        cm = np.zeros((4, 4), int)
        np.add.at(cm, (y, lab), 1)
        res[f"mode{m}"] = dict(accuracy=round(100 * float((lab == y).mean()), 3), recall=dict(zip(NAMES, (100 * cm.diagonal() / cm.sum(1)).round(2).tolist())),
                               confusion=cm.tolist(), passes={str(k): int((n == k).sum()) for k in (1, 2, 4)})
    return res


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        xc, yc, _, _ = golden.validation()
        r = evaluate(xc[:400], yc[:400])
        s = golden.P["val_cif_scores_4v_stack"][:, :400]
        ok = all(r[f"mode{m}"]["accuracy"] == round(100 * float((golden.adaptive(s, m)[0] == yc[:400]).mean()), 3) for m in range(5))
        print("FINAL_TEST_SELFTEST_" + ("PASS" if ok else "FAIL"), r["mode3"]["accuracy"])
        sys.exit(not ok)
    if OUT.exists():
        sys.exit(f"TEST_ALREADY_OPENED: {OUT}")
    if "--yes-open-the-test-set" not in sys.argv:
        sys.exit(__doc__)
    sys.path.insert(0, str(golden.ROOT / "python"))
    import data
    x, y = data.load_splits()["test"]
    x, y = x.numpy(), y.numpy()
    assert x.shape == (4000, 3, 32, 32) and np.bincount(y).tolist() == [1000] * 4
    r = dict(date=time.strftime("%Y-%m-%d %H:%M"), npz_sha256=hashlib.sha256(golden.NPZ.read_bytes()).hexdigest(),
             m1=golden.M1, m2=golden.M2, images=4000, deployed="mode3", **evaluate(x, y))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, indent=1) + "\n")
    print("mode 3 test accuracy", r["mode3"]["accuracy"], r["mode3"]["recall"], "->", OUT)
