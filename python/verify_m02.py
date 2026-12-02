"""M02 verification - check the integer golden model against spec/system_spec.md section 3.

Needs only NumPy (no dataset, no QAT checkpoint):
  1. rtl/mem/*.mem: line count, hex width, value ranges, agreement with quant_params.json,
     (M, n) choice, int32 accumulator bound, layer-to-layer scale chain.
  2. Unit tests of golden.py: requant against the exact round-half-up definition
     (fractions), saturation, n = 0, argmax ties, int32 overflow guard, output dtypes, and a
     static scan of golden.py for float arithmetic in the inference functions.
  3. Independent reference model written from the spec text (a NumPy path that does not use
     sliding_window_view/einsum, and a pure-Python integer path) compared with golden.infer and
     with the files in tb/vectors/ for every layer of every vector.
  4. Step-by-step calculation of one conv1 output value
     -> results/M02/M02_conv1_hand_check.md
Usage: python python/verify_m02.py [--full-python]
"""

import argparse
import ast
import copy
import json
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import infer, load_params, requant  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEM = os.path.join(ROOT, "rtl", "mem")
VEC = os.path.join(ROOT, "tb", "vectors")
HAND_MD = os.path.join(ROOT, "results", "M02", "M02_conv1_hand_check.md")
CONVS = ("conv1", "conv2", "conv3")
LAYERS = ("conv1", "pool1", "conv2", "pool2", "conv3", "pool3")
HEX_WIDTH = {"w": 2, "b": 8, "m": 4, "n": 2}
# hand-check point: vector, output channel, output row, output column
HAND = (0, 3, 12, 10)

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


SIGNOFF_PREFIX = "Owner sign-off:"
SIGNOFF_TEMPLATE = "Owner sign-off: [ ] confirmed by hand  (name, date)"


def existing_signoff(path):
    """Return the owner's sign-off line if the report already has one that is
    filled in (anything other than the empty template), else None."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s.startswith(SIGNOFF_PREFIX) and s.strip() != SIGNOFF_TEMPLATE:
                return s
    return None


def strip_signoff(text):
    """Report text without the sign-off line, to detect content changes."""
    return "\n".join(l for l in text.splitlines()
                     if not l.startswith(SIGNOFF_PREFIX)).strip()


def to_signed(v, bits):
    return v - (1 << bits) if v >= 1 << (bits - 1) else v


def read_tokens(path):
    with open(path) as f:
        return f.read().split()


# ---------------------------------------------------------------------------
# 1. rtl/mem files
# ---------------------------------------------------------------------------
def check_mem():
    print("\n== 1. rtl/mem files ==")
    with open(os.path.join(MEM, "quant_params.json")) as f:
        meta = json.load(f)["layers"]
    files = sorted(os.listdir(MEM))
    expected = sorted([f"{k}_{t}.mem" for k in CONVS for t in "wbmn"] +
                      ["fc_w.mem", "fc_b.mem", "quant_params.json"])
    check("mem: exactly the 15 expected files", files == expected, f"{len(files)} files")
    gp = load_params()
    prev_s_out = 1.0 / 255.0
    for name in (*CONVS, "fc"):
        e = meta[name]
        shape = tuple(e["shape"])
        o = shape[0]
        kinds = ("w", "b", "m", "n") if name != "fc" else ("w", "b")
        vals = {}
        for k in kinds:
            tok = read_tokens(os.path.join(MEM, f"{name}_{k}.mem"))
            count = int(np.prod(shape)) if k == "w" else o
            width_ok = all(len(t) == HEX_WIDTH[k] for t in tok)
            hex_ok = all(c in "0123456789abcdef" for t in tok for c in t)
            check(f"{name}_{k}.mem: {count} lines, {HEX_WIDTH[k]} lowercase hex digits each",
                  len(tok) == count and width_ok and hex_ok, f"{len(tok)} lines")
            raw = [int(t, 16) for t in tok]
            bits = HEX_WIDTH[k] * 4
            vals[k] = [to_signed(v, bits) for v in raw] if k in "wb" else raw
        w = np.array(vals["w"], dtype=np.int64).reshape(shape)
        b = np.array(vals["b"], dtype=np.int64)
        check(f"{name}: weights int8 symmetric in [-127, 127] (no -128 = 0x80)",
              w.min() >= -127 and w.max() <= 127, f"min {w.min()}, max {w.max()}")
        check(f"{name}: bias int32 equals quant_params.json bias_int",
              b.tolist() == e["bias_int"] and abs(b).max() < 2 ** 31,
              f"range {b.min()} .. {b.max()}")
        check(f"{name}: golden.load_params reads the same weights and biases",
              np.array_equal(gp[name]["w"].astype(np.int64), w) and
              np.array_equal(gp[name]["b"].astype(np.int64), b) and
              gp[name]["w"].dtype == np.int8 and gp[name]["b"].dtype == np.int32)
        wf = np.abs(w.reshape(o, -1))
        bound = int((wf.sum(1) * 255 + np.abs(b)).max())
        check(f"{name}: worst-case |acc| = max(sum|w|*255 + |b|) < 2^31 and equals acc_bound",
              bound == e["acc_bound"] and bound < 2 ** 31, f"{bound:,}")
        check(f"{name}: s_in equals s_out of the previous layer (1/255 for conv1)",
              e["s_in"] == prev_s_out, f"s_in {e['s_in']:.6g}")
        s_w = np.array(e["s_w"], dtype=np.float64)
        if name == "fc":
            check("fc: one shared per-tensor weight scale (spec v3)",
                  len(set(e["s_w"])) == 1 and len(e["s_w"]) == o, f"s_w {s_w[0]:.6g}")
            continue
        m = np.array(vals["m"], dtype=np.int64)
        n = np.array(vals["n"], dtype=np.int64)
        check(f"{name}: M uint16 in [1, 65535], n in [0, 31], equal to quant_params.json",
              m.min() >= 1 and m.max() <= 65535 and n.min() >= 0 and n.max() <= 31 and
              m.tolist() == e["M"] and n.tolist() == e["n"] and
              np.array_equal(gp[name]["m"], m) and np.array_equal(gp[name]["n"], n),
              f"M {m.min()}..{m.max()}, n {n.min()}..{n.max()}")
        r = e["s_in"] * s_w / e["s_out"]
        m_ok = all(mm == round(rr * 2 ** nn) for mm, nn, rr in zip(m, n, r))
        n_max = all(nn == 31 or round(rr * 2 ** (nn + 1)) > 65535 for nn, rr in zip(n, r))
        check(f"{name}: M = round(r * 2^n) with the largest n that keeps M < 2^16",
              m_ok and n_max)
        rel = np.abs(m / 2.0 ** n - r) / r
        check(f"{name}: |M/2^n - r| / r <= 0.5/M and equals max_rel_err_mn",
              (rel <= 0.5 / m + 1e-15).all() and abs(rel.max() - e["max_rel_err_mn"]) < 1e-12,
              f"max {rel.max():.3e}")
        prev_s_out = e["s_out"]


# ---------------------------------------------------------------------------
# 2. Unit tests of golden.py
# ---------------------------------------------------------------------------
def ref_requant_exact(acc, m, n):
    """Spec: round-half-up of acc*M/2^n (adding 2^(n-1) before the shift), then clamp 0..255.
    Computed with exact fractions. For n = 0 nothing is added (2^(n-1) is not an integer)."""
    if n == 0:
        y = acc * m
    else:
        q = Fraction(acc * m, 2 ** n) + Fraction(1, 2)
        y = q.numerator // q.denominator            # floor
    return min(max(y, 0), 255)


def check_units(p, img0):
    print("\n== 2. Unit tests of golden.py ==")
    rng = np.random.RandomState(2027)
    cases = []
    for name in CONVS:                               # real (M, n) pairs, random and extreme acc
        for m, n in zip(p[name]["m"], p[name]["n"]):
            accs = list(rng.randint(-(2 ** 31), 2 ** 31 - 1, 20, dtype=np.int64))
            r = 2 ** int(n) / int(m)                 # acc around the 0..255 output range
            accs += [int(r * t) + d for t in (0.5, 1.5, 100.5, 254.5, 255.5, 256) for d in (-1, 0, 1)]
            accs += [-(2 ** 31), 2 ** 31 - 1, 0, -1, 1]
            cases += [(int(a), int(m), int(n)) for a in accs]
    # exact halves: acc*M/2^n = k + 0.5 -> must round up
    cases += [(1, 1, 1), (3, 1, 1), (5, 1, 1), (-1, 1, 1), (-5, 1, 1), (1, 8, 4), (1, 3, 1),
              (509, 1, 1), (511, 1, 1), (7, 65535, 31), (100, 65535, 0), (2, 100, 0)]
    bad = 0
    for a, m, n in cases:
        got = int(requant(np.array([[[[a]]]], dtype=np.int32), np.array([m]), np.array([n]))[0, 0, 0, 0])
        if got != ref_requant_exact(a, m, n):
            bad += 1
            if bad <= 5:
                print(f"   requant({a}, {m}, {n}) = {got}, expected {ref_requant_exact(a, m, n)}")
    check("requant = exact round-half-up + clamp 0..255 (incl. negatives, halves, saturation, "
          "int32 extremes, n = 0)", bad == 0, f"{len(cases)} cases, {bad} wrong")
    out = requant(np.array([[[[-(2 ** 31)], [2 ** 31 - 1]]]], dtype=np.int32).reshape(1, 1, 2, 1),
                  np.array([65535]), np.array([0]))
    check("requant: acc * M uses a wide product (no wrap-around at -2^31 * 65535)",
          out.dtype == np.uint8 and out.ravel().tolist() == [0, 255])

    for b, want in (([5, 7, 7, 3], 1), ([9, 9, 9, 9], 0), ([1, 2, 3, 3], 2), ([-4, -4, -9, -4], 0)):
        q = copy.deepcopy(p)
        q["fc"]["w"] = np.zeros_like(q["fc"]["w"])
        q["fc"]["b"] = np.array(b, dtype=np.int32)
        lab, logit = infer(img0, q)
        check(f"argmax tie {b} -> smallest index {want}", int(lab[0]) == want and
              logit.dtype == np.int32)

    for layer in ("conv1", "fc"):
        q = copy.deepcopy(p)
        q[layer]["w"] = np.full_like(q[layer]["w"], 127)
        q[layer]["b"] = np.full_like(q[layer]["b"], 2 ** 31 - 1)
        try:
            infer(img0, q)
            raised = False
        except AssertionError as ex:
            raised = "overflow" in str(ex)
        check(f"int32 overflow in {layer} is detected (assert), not wrapped", raised)

    lab, logit, out = infer(img0, p, layers=True)
    dt_ok = all(out[k].dtype == np.uint8 for k in LAYERS) and out["fc"].dtype == np.int32
    check("layer outputs: conv/pool uint8, fc int32 logits, label int", dt_ok and
          np.issubdtype(lab.dtype, np.integer))

    # static check: the dtype asserts only see the outputs, so also scan the source of the
    # inference functions for float arithmetic (true division, float literals, float casts)
    with open(os.path.join(ROOT, "python", "golden.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    funcs = {"conv3x3", "requant", "maxpool2", "infer"}
    seen, bad = set(), []
    banned = {"float", "float16", "float32", "float64", "double", "half", "true_divide",
              "divide", "trunc", "rint", "round", "around", "floor", "ceil", "sqrt", "exp"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in funcs:
            seen.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                    bad.append(f"{node.name}:{sub.lineno} '/'")
                elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.Div):
                    bad.append(f"{node.name}:{sub.lineno} '/='")
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    bad.append(f"{node.name}:{sub.lineno} literal {sub.value}")
                elif isinstance(sub, (ast.Name, ast.Attribute)):
                    ident = sub.id if isinstance(sub, ast.Name) else sub.attr
                    if ident in banned:
                        bad.append(f"{node.name}:{sub.lineno} {ident}")
    check("golden.py inference functions contain no float arithmetic (static scan)",
          seen == funcs and not bad, ", ".join(bad) if bad else f"{len(seen)} functions scanned")


# ---------------------------------------------------------------------------
# 3. Independent reference model
# ---------------------------------------------------------------------------
def ref_numpy(img, p):
    """Spec section 3 with a different NumPy path: shifted slices per (ky, kx), floor division."""
    x = img[0].astype(np.int64)                                   # C,H,W
    out = {}
    for name in CONVS:
        w = p[name]["w"].astype(np.int64)
        b = p[name]["b"].astype(np.int64)
        c, h, wd = x.shape
        acc = np.zeros((w.shape[0], h - 2, wd - 2), dtype=np.int64) + b[:, None, None]
        for ky in range(3):
            for kx in range(3):
                acc += np.tensordot(w[:, :, ky, kx], x[:, ky:ky + h - 2, kx:kx + wd - 2], axes=(1, 0))
        assert acc.min() >= -(2 ** 31) and acc.max() < 2 ** 31
        m = p[name]["m"].astype(np.int64)[:, None, None]
        n = p[name]["n"].astype(np.int64)[:, None, None]
        half = np.where(n > 0, 2 ** np.maximum(n - 1, 0), 0)
        y = np.clip((acc * m + half) // (2 ** n), 0, 255)
        out[name] = y
        h2, w2 = y.shape[1] // 2, y.shape[2] // 2
        y = y[:, :2 * h2, :2 * w2]
        x = np.maximum(np.maximum(y[:, 0::2, 0::2], y[:, 0::2, 1::2]),
                       np.maximum(y[:, 1::2, 0::2], y[:, 1::2, 1::2]))
        out["pool" + name[-1]] = x
    flat = x.reshape(-1)                                          # c*4 + y*2 + x
    logits = p["fc"]["w"].astype(np.int64) @ flat + p["fc"]["b"].astype(np.int64)
    assert logits.min() >= -(2 ** 31) and logits.max() < 2 ** 31
    out["fc"] = logits
    best = 0
    for k in range(1, len(logits)):
        if logits[k] > logits[best]:
            best = k
    return best, out


def ref_python(img_bytes, p):
    """Spec section 3 with Python integers only (no NumPy arithmetic). img_bytes: wire order."""
    x = [[[img_bytes[r * 96 + col * 3 + c] for col in range(32)] for r in range(32)] for c in range(3)]
    for name in CONVS:
        w = [int(v) for v in p[name]["w"].reshape(-1)]
        b = [int(v) for v in p[name]["b"]]
        mm = [int(v) for v in p[name]["m"]]
        nn = [int(v) for v in p[name]["n"]]
        ci, h, wd = len(x), len(x[0]), len(x[0][0])
        co = len(b)
        y = []
        for o in range(co):
            plane = []
            for r in range(h - 2):
                row = []
                for col in range(wd - 2):
                    acc = b[o]
                    for c in range(ci):
                        xc = x[c]
                        base = (o * ci + c) * 9
                        for ky in range(3):
                            xr = xc[r + ky]
                            for kx in range(3):
                                acc += w[base + ky * 3 + kx] * xr[col + kx]
                    assert -(2 ** 31) <= acc < 2 ** 31
                    t = acc * mm[o] + ((1 << (nn[o] - 1)) if nn[o] > 0 else 0)
                    row.append(min(max(t >> nn[o], 0), 255))
                plane.append(row)
            y.append(plane)
        x = [[[max(pl[2 * r][2 * col], pl[2 * r][2 * col + 1], pl[2 * r + 1][2 * col], pl[2 * r + 1][2 * col + 1])
               for col in range(len(pl[0]) // 2)] for r in range(len(pl) // 2)] for pl in y]
    flat = [x[c][r][col] for c in range(len(x)) for r in range(2) for col in range(2)]
    fw = p["fc"]["w"].astype(np.int64).tolist()
    logits = [sum(a * f for a, f in zip(fw[k], flat)) + int(p["fc"]["b"][k]) for k in range(4)]
    best = max(range(4), key=lambda k: (logits[k], -k))
    return best, logits


def load_vector(i):
    tag = f"{i:03d}"
    img_bytes = [int(t, 16) for t in read_tokens(os.path.join(VEC, f"img_{tag}.hex"))]
    img = np.array(img_bytes, dtype=np.uint8).reshape(32, 32, 3).transpose(2, 0, 1)[None]
    hexes = {k: np.array([int(t, 16) for t in read_tokens(os.path.join(VEC, f"{k}_{tag}.hex"))])
             for k in LAYERS}
    fc = np.array([to_signed(int(t, 16), 32) for t in read_tokens(os.path.join(VEC, f"fc_{tag}.hex"))])
    lab = [int(t) for t in read_tokens(os.path.join(VEC, f"label_{tag}.txt"))]
    return img_bytes, img, hexes, fc, lab


def check_vectors(p, full_python):
    print("\n== 3. Golden vs independent reference vs tb/vectors ==")
    with open(os.path.join(VEC, "manifest.json")) as f:
        manifest = json.load(f)
    check("tb/vectors: 50 vectors, 9 files each + manifest.json",
          len(manifest) == 50 and len(os.listdir(VEC)) == 451, f"{len(os.listdir(VEC))} files")
    py_set = set(range(50)) if full_python else {0, 20, 28, 32, 37, 38, 42}
    n_bad = {k: 0 for k in ("golden_vs_ref", "golden_vs_hex", "label", "wire", "python")}
    sat = {k: [0, 0] for k in CONVS}
    for m in manifest:
        i = m["index"]
        img_bytes, img, hexes, fc_hex, lab = load_vector(i)
        k = 5 * 96 + 7 * 3 + 2                                    # spot check of the wire order
        if not (len(img_bytes) == 3072 and img[0, 2, 5, 7] == img_bytes[k]):
            n_bad["wire"] += 1
        g_lab, g_logit, g_out = infer(img, p, layers=True)
        r_lab, r_out = ref_numpy(img, p)
        same_ref = all(np.array_equal(g_out[kk][0].astype(np.int64), r_out[kk]) for kk in LAYERS)
        same_ref &= np.array_equal(g_logit[0].astype(np.int64), r_out["fc"]) and int(g_lab[0]) == r_lab
        n_bad["golden_vs_ref"] += not same_ref
        same_hex = all(np.array_equal(g_out[kk][0].transpose(1, 2, 0).reshape(-1), hexes[kk]) for kk in LAYERS)
        same_hex &= np.array_equal(g_logit[0].astype(np.int64), fc_hex)
        n_bad["golden_vs_hex"] += not same_hex
        n_bad["label"] += not (lab[0] == int(g_lab[0]) == m["golden_label"] and lab[1] == m["true_label"])
        for kk in CONVS:
            sat[kk][0] += int((g_out[kk] == 255).sum())
            sat[kk][1] += int((g_out[kk] == 0).sum())
        if i in py_set:
            pl, plog = ref_python(img_bytes, p)
            n_bad["python"] += not (pl == int(g_lab[0]) and plog == g_logit[0].tolist())
    check("wire order: byte k -> row k/96, column (k%96)/3, channel k%3", n_bad["wire"] == 0)
    check("golden == independent NumPy reference, every layer, 50/50 vectors",
          n_bad["golden_vs_ref"] == 0, f"{50 - n_bad['golden_vs_ref']}/50")
    check("golden == tb/vectors hex files (conv1..pool3, fc), 50/50 vectors",
          n_bad["golden_vs_hex"] == 0, f"{50 - n_bad['golden_vs_hex']}/50")
    check("label files == golden label == manifest", n_bad["label"] == 0)
    check(f"pure-Python integer reference == golden logits and label ({len(py_set)} vectors)",
          n_bad["python"] == 0, f"{len(py_set) - n_bad['python']}/{len(py_set)}")
    want = {"conv1": [1663, 348636], "conv2": [578, 166072], "conv3": [89, 35361]}
    check("saturation counts match M02 report (values 255 / 0 over 50 vectors)", sat == want,
          ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sat.items()))


# ---------------------------------------------------------------------------
# 4. Hand check of one conv1 value
# ---------------------------------------------------------------------------
def hand_check(p):
    print("\n== 4. conv1 hand check ==")
    vi, o, r, c = HAND
    img_bytes, img, hexes, _, _ = load_vector(vi)
    with open(os.path.join(VEC, "manifest.json")) as f:
        src = json.load(f)[vi]
    with open(os.path.join(MEM, "quant_params.json")) as f:
        meta = json.load(f)["layers"]["conv1"]
    w = p["conv1"]["w"]
    rows, acc_sum = [], 0
    for ch in range(3):
        for ky in range(3):
            for kx in range(3):
                byte = (r + ky) * 96 + (c + kx) * 3 + ch
                widx = ((o * 3 + ch) * 3 + ky) * 3 + kx
                xv, wv = img_bytes[byte], int(w[o, ch, ky, kx])
                acc_sum += xv * wv
                rows.append((ch, ky, kx, byte + 1, xv, widx + 1, wv, xv * wv, acc_sum))
    bias = int(p["conv1"]["b"][o])
    m, n = int(p["conv1"]["m"][o]), int(p["conv1"]["n"][o])
    acc = acc_sum + bias
    prod = acc * m
    rnd = 1 << (n - 1)
    shifted = (prod + rnd) >> n
    y = min(max(shifted, 0), 255)
    g = int(infer(img, p, layers=True)[2]["conv1"][0, o, r, c])
    hex_line = (r * 30 + c) * 16 + o
    hx = int(hexes["conv1"][hex_line])
    real = acc * meta["s_in"] * meta["s_w"][o] / meta["s_out"]
    ok = check(f"conv1 hand check (vector {vi:03d}, channel {o}, row {r}, col {c}): "
               f"y = {y}, golden = {g}, conv1_{vi:03d}.hex = {hx}", y == g == hx and 0 < y < 255)

    L = []
    L.append("# M02 - conv1 hand check (success criterion 5)\n")
    L.append("Generated by `python/verify_m02.py`. Every number below can be read directly from the "
             "files (line numbers are 1-based) and recomputed with a calculator.\n")
    L.append("## Chosen point\n")
    L.append("| Item | Value |\n|---|---|")
    L.append(f"| Vector | `tb/vectors/img_{vi:03d}.hex` ({src['source']}, true label {src['true_label']}, "
             f"golden label {src['golden_label']}) |")
    L.append(f"| Output | conv1, output channel o = {o}, output row r = {r}, output column c = {c} |")
    L.append(f"| Input window | rows {r}..{r + 2}, columns {c}..{c + 2}, channels R, G, B |")
    L.append("| Pixel line in img hex | (r+ky)*96 + (c+kx)*3 + ch + 1 |")
    L.append("| Weight line in `rtl/mem/conv1_w.mem` | ((o*3 + ch)*3 + ky)*3 + kx + 1 |")
    L.append(f"| Bias / M / n line in `conv1_b/m/n.mem` | o + 1 = {o + 1} |")
    L.append(f"| Output line in `conv1_{vi:03d}.hex` | (r*30 + c)*16 + o + 1 = {hex_line + 1} |\n")
    L.append("## Step 1 - 27 products x * w\n")
    L.append("| ch | ky | kx | img line | x (uint8) | w line | w (int8) | x*w | running sum |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for ch, ky, kx, bl, xv, wl, wv, pr, s in rows:
        L.append(f"| {'RGB'[ch]} | {ky} | {kx} | {bl} | {xv} | {wl} | {wv} | {pr} | {s} |")
    L.append("")
    L.append("## Step 2 - bias and requantization\n")
    L.append("| Step | Formula | Value |\n|---|---|---|")
    L.append(f"| Sum of products | sum x*w | {acc_sum} |")
    L.append(f"| Bias (int32) | `conv1_b.mem` line {o + 1} = 0x{bias & 0xffffffff:08x} | {bias} |")
    L.append(f"| Accumulator (int32) | sum + bias | {acc} |")
    L.append(f"| M (uint16) | `conv1_m.mem` line {o + 1} = 0x{m:04x} | {m} |")
    L.append(f"| n (shift) | `conv1_n.mem` line {o + 1} = 0x{n:02x} | {n} |")
    L.append(f"| Product | acc * M | {prod} |")
    L.append(f"| Rounding constant | 2^(n-1) | {rnd} |")
    L.append(f"| Shift | (acc*M + 2^(n-1)) >> n | {shifted} |")
    L.append(f"| Saturation | clamp(., 0, 255) | **{y}** |\n")
    L.append("## Step 3 - comparison\n")
    L.append("| Source | Value |\n|---|---|")
    L.append(f"| Hand calculation | {y} |")
    L.append(f"| `golden.infer` | {g} |")
    L.append(f"| `tb/vectors/conv1_{vi:03d}.hex` line {hex_line + 1} | {hx} (0x{hx:02x}) |")
    L.append(f"| Float check: acc * s_in * s_w[o] / s_out | {real:.4f} (rounds to {round(real)}) |\n")
    L.append(f"Result: **{'MATCH' if ok else 'MISMATCH'}**. The value is inside 1..254, so neither "
             "the ReLU clamp nor the 255 saturation hides an error.\n")
    signed = existing_signoff(HAND_MD)
    L.append((signed or SIGNOFF_TEMPLATE) + "\n")
    text = "\n".join(L)
    if signed is not None:
        with open(HAND_MD, encoding="utf-8") as f:
            old = f.read()
        if strip_signoff(old) != strip_signoff(text):
            print("   WARNING: hand-check content changed since the owner signed it; "
                  "the sign-off line was kept, please re-check and sign again")
    with open(HAND_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"   written {os.path.relpath(HAND_MD, ROOT)}"
          + (" (existing owner sign-off kept)" if signed is not None else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-python", action="store_true",
                    help="run the pure-Python reference on all 50 vectors (slow, ~1-2 min)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    p = load_params()
    img0 = load_vector(0)[1]
    check_mem()
    check_units(p, img0)
    check_vectors(p, args.full_python)
    hand_check(p)
    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\nRESULT: CHECKS={len(RESULTS)} PASS={len(RESULTS) - n_fail} FAIL={n_fail}")
    print("M02_VERIFY_PASS" if n_fail == 0 else "M02_VERIFY_FAIL")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
