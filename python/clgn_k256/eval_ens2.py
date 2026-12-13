"""Evaluate only the frozen validation split. Does not load the official test arrays."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from pack_ens2 import REPO_ROOT, export_ckpt_to_dict, golden, torch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    data_args = ap.add_mutually_exclusive_group(required=True)
    data_args.add_argument("--data-npz", type=Path, help="four_classes.npz, train_all_x/train_all_y")
    data_args.add_argument("--cifar-root", type=Path, help="Download/read only CIFAR-10 training data here (torchvision)")
    ap.add_argument("--split-npz", type=Path, default=REPO_ROOT / "models/clgn/b0_ep181/split_indices.npz")
    ap.add_argument("--ckpt0", type=Path, default=REPO_ROOT / "models/clgn/k256_ens2/model0_p7_raw_ep36/checkpoint.pt")
    ap.add_argument("--ckpt1", type=Path, default=REPO_ROOT / "models/clgn/k256_ens2/model1_k256_light_ep71/checkpoint.pt")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports/CLGN_K256_ENS2/validation")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        ap.error("batch-size and threads must be positive")
    torch.set_num_threads(args.threads)
    with np.load(args.split_npz, allow_pickle=False) as split:
        vi = split["validation_indices"]
    assert vi.ndim == 1 and len(vi) == 2000 and len(np.unique(vi)) == 2000
    if args.data_npz:
        with np.load(args.data_npz, allow_pickle=False) as data:
            # Deliberately access only the original training set, then select validation.
            x, y = data["train_all_x"][vi], data["train_all_y"][vi]
        data_hashes = {"dataset_npz": sha(args.data_npz)}
    else:
        from torchvision.datasets import CIFAR10
        dataset = CIFAR10(root=str(args.cifar_root), train=True, download=True)
        targets = np.array(dataset.targets)
        keep = np.isin(targets, [3, 5, 4, 7])
        x = dataset.data[keep][vi]
        remap = {3: 0, 5: 1, 4: 2, 7: 3}
        y = np.array([remap[int(v)] for v in targets[keep]], dtype=np.int64)[vi]
        data_hashes = {"cifar_train_" + f.name: sha(f)
                       for f in sorted((args.cifar_root / "cifar-10-batches-py").glob("data_batch_*"))}
        assert len(data_hashes) == 5
    if x.shape == (2000, 32, 32, 3):
        x = x.transpose(0, 3, 1, 2).copy()
    assert x.shape == (2000, 3, 32, 32) and x.dtype == np.uint8
    assert y.shape == (2000,) and np.all((y >= 0) & (y < 4))
    models = [export_ckpt_to_dict(p)[:2] for p in [args.ckpt0, args.ckpt1]]
    counts = []
    for model_id, (model, net) in enumerate(models):
        batches = []
        for start in range(0, len(vi), args.batch_size):
            xb = x[start:start + args.batch_size]
            _, c = golden.infer(xb, net)
            # Check every count against the PyTorch hard model on the first batch.
            if start == 0:
                with torch.inference_mode():
                    ref = model(torch.from_numpy(xb), hard=True).round().long().numpy()
                np.testing.assert_array_equal(c, ref)
            batches.append(c)
            if start % (args.batch_size * 10) == 0:
                print(f"model {model_id} validation {min(start+len(xb),len(vi))}/2000", flush=True)
        counts.append(np.concatenate(batches))
    total = counts[0] + counts[1]
    assert np.all((total >= 0) & (total <= 4096))
    labels = [c.argmax(1) for c in [*counts, total]]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "predictions.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["train_index", "target", "model0_label", "model1_label", "ensemble_label"]
                   + [f"{prefix}_c{i}" for prefix in ["model0", "model1", "ensemble"] for i in range(4)])
        for j, idx in enumerate(vi):
            w.writerow([int(idx), int(y[j]), *[int(p[j]) for p in labels],
                        *counts[0][j].tolist(), *counts[1][j].tolist(), *total[j].tolist()])
    summary = {
        "split": "validation_only", "n_images": len(vi), "official_test_evaluated": False,
        "rule": "sum integer counts, argmax selects lowest index on ties",
        "selection": "frozen raw ep36 and light ep71; no model or hyperparameter search",
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "device": "cpu",
        "sha256": {**data_hashes, **{name: sha(p) for name, p in [
            ("split", args.split_npz),
            ("checkpoint0", args.ckpt0), ("checkpoint1", args.ckpt1)]}},
        "validation_xy_sha256": hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
        "results": {name: {"correct": int((p == y).sum()), "accuracy_pct": float((p == y).mean() * 100)}
                    for name, p in zip(["model0", "model1", "ensemble"], labels)},
        "torch_hard_vs_numpy_counts_first_batch": len(x[:args.batch_size]),
        "predictions_sha256": sha(args.out_dir / "predictions.csv"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)
    print("ENS2_VALIDATION_EVAL_PASS")


if __name__ == "__main__":
    main()
