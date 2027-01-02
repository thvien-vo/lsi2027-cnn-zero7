"""Collect every Z7 run into one Markdown table (the numbers part of the task report).

Reads python/out/z7/*/result.json (+ test_result.json when the test set was opened) and writes
tasks/Z7_tables_<date>.md (tasks/ is git-ignored; the written report links to it). Groups QAT runs that differ
only in the seed and prints mean +- std. The prose part of the report is written by hand.
Usage: python python/z7/report.py [--out tasks/Z7_tables_2026-12-25.md]
"""

import argparse
import glob
import json
import os
import re
import statistics
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "python", "out", "z7")


def pct(v):
    return "" if v is None else f"{v * 100:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "tasks", f"Z7_tables_{time.strftime('%Y-%m-%d')}.md"))
    args = ap.parse_args()
    runs = []
    for rj in sorted(glob.glob(os.path.join(OUT, "*", "result.json"))):
        if os.path.basename(os.path.dirname(rj)).startswith("selftest_"):
            continue                                  # synthetic-data self-test runs are not results
        r = json.load(open(rj))
        tj = os.path.join(os.path.dirname(rj), "test_result.json")
        r["test"] = json.load(open(tj)) if os.path.exists(tj) else None
        r["dir"] = os.path.relpath(os.path.dirname(rj), ROOT)
        runs.append(r)
    L = [f"# Z7 training results ({time.strftime('%Y-%m-%d %H:%M')})", "",
         "Numbers written by python/z7/report.py from the run folders; every row links to its log.", "",
         "| run | stage | widths / pad | params | weight bits | MACs | val float | val integer | test float | test hard | seed | min | device | log |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        cfg, sz, t = r["cfg"], r["size"], r["test"]
        w = "/".join(str(v) for v in cfg["widths"]) + (" same" if cfg["padding"] else " valid") + (" +res" if cfg["residual"] else "")
        L.append(f"| {r['run']} | {r['stage']} | {w} | {sz['params']:,} | {sz['weight_bits']:,} | {sz['macs']:,} | "
                 f"{pct(r.get('best_val') if r['stage'] == 'float' else r.get('float_val'))} | {pct(r.get('best_val_int'))} | "
                 f"{pct(t['test_float']) if t else ''} | {pct(t['test_hard']) if t else ''} | {r['seed']} | "
                 f"{r['minutes']:.1f} | {r['device']} | {r['dir']}/train.log |")
    L += ["", "## MACs per layer", "", "| config | " + " | ".join(["conv1", "conv2", "res", "conv3", "fc"]) + " |", "|---|---|---|---|---|---|"]
    seen = set()
    for r in runs:
        key = json.dumps(r["cfg"], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        m = {row["layer"]: row["macs"] for row in r["size"]["layers"]}
        res = m.get("res_a", 0) + m.get("res_b", 0)
        L.append(f"| {r['cfg']['widths']} pad {r['cfg']['padding']} | {m['conv1']:,} | {m['conv2']:,} | {res:,} | {m['conv3']:,} | {m['fc']:,} |")
    groups = {}
    for r in runs:
        if r["stage"] == "qat" and r["test"]:
            groups.setdefault(re.sub(r"_s\d+", "", r["run"]), []).append(r)
    L += ["", "## Mean +- std over seeds (QAT runs with an opened test set)", "",
          "| config | seeds | test hard mean | std | test float mean | val integer mean |", "|---|---|---|---|---|---|"]
    for k, rs in sorted(groups.items()):
        th = [r["test"]["test_hard"] * 100 for r in rs]
        tf = [r["test"]["test_float"] * 100 for r in rs if r["test"]["test_float"] is not None]
        vi = [r["best_val_int"] * 100 for r in rs]
        sd = statistics.stdev(th) if len(th) > 1 else float("nan")
        L.append(f"| {k} | {len(rs)} | {statistics.mean(th):.2f} | {sd:.2f} | "
                 f"{statistics.mean(tf):.2f} | {statistics.mean(vi):.2f} |" if tf else
                 f"| {k} | {len(rs)} | {statistics.mean(th):.2f} | {sd:.2f} |  | {statistics.mean(vi):.2f} |")
    best = max((r for r in runs if r["test"]), key=lambda r: r["val_int"] if "val_int" in r else r.get("best_val_int", 0), default=None)
    if best:
        cm = best["test"]["confusion"]
        names = ["cat", "dog", "deer", "horse"]
        L += ["", f"## Confusion matrix (golden, test) of {best['run']} (chosen by val integer accuracy)", "",
              "| true \\ pred | " + " | ".join(names) + " |", "|---|---|---|---|---|"]
        for i, n in enumerate(names):
            L.append(f"| {n} | " + " | ".join(str(v) for v in cm[i]) + " |")
        acc = best["test"]["accumulators"]
        L += ["", "| layer | max abs acc on test | bits | worst-case bound | bits |", "|---|---|---|---|---|"]
        for n, a in acc.items():
            L.append(f"| {n} | {a['observed_max_abs']:,} | {a['observed_bits']} | {a['bound']:,} | {a['bound_bits']} |")
        L += ["", f"golden vs PyTorch integer model bit exact: {best['test']['golden_vs_torch_int_bit_exact']}, "
              f"golden vs fake-quant label agreement {best['test']['golden_vs_fakequant_agreement'] * 100:.2f}%"]
    L += ["", "## Commands", ""] + [f"- `{r['command']}`" for r in runs]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print(f"REPORT_DONE {len(runs)} runs -> {args.out}")


if __name__ == "__main__":
    main()
