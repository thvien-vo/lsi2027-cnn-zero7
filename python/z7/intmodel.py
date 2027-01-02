"""Z7 integer model: M02-style export, numpy golden model and a PyTorch integer model.

Integer arithmetic (same rules as spec section 3 / python/golden.py, extended to W4 and padding):
  - input: uint8 pixel, scale 1/255, zero point 0; "same" padding inserts zeros (0 = black / 0 act)
  - conv: int8 or int4 weights (two's complement, symmetric range), int32 bias at scale s_in*s_w[c],
    int32 accumulation
  - requant per output channel: y = clamp((acc*M + (n>0 ? 1<<(n-1) : 0)) >> n, 0, 255),
    M < 2^16, n in 0..31, arithmetic shift  (ReLU is the clamp at 0)
  - maxpool 2x2 stride 2, odd last row/column dropped
  - fc: int8 weights with ONE per-tensor scale, int32 bias, int32 logits, no ReLU;
    flatten order c*H*W + y*W + x (PyTorch); argmax = smallest index on ties
Two independent implementations are kept on purpose:
  golden_infer  (numpy, sliding windows + einsum)    -> the reference for the RTL
  TorchInt      (torch conv2d on exact integers in float64, int64 requant) -> the "quantized
                PyTorch model"; both must agree on every layer value and label.
"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view

INPUT_SCALE = 1.0 / 255.0
CONV_LAYERS = ("conv1", "conv2", "conv3")


def choose_mn(r):
    """Largest n in 0..31 with M = round(r * 2^n) < 2^16 (same as python/export.py)."""
    assert 0.0 < r < 65535.0, r
    n = 31
    while n > 0 and round(r * 2 ** n) > 65535:
        n -= 1
    m = round(r * 2 ** n)
    assert 1 <= m <= 65535
    return m, n


@torch.no_grad()
def export_params(q):
    """Integer parameters of a trained Z7Quant (plain 3-conv network)."""
    if q.residual:
        raise NotImplementedError("integer export of the residual Z7-L is not implemented yet")
    p = {"meta": {"padding": int(q.padding), "widths": list(q.widths), "bits": dict(q.bits),
                  "input_scale": INPUT_SCALE}, "layers": {}}
    s_in = INPUT_SCALE
    for name, layer, act in (("conv1", q.conv1, q.act1), ("conv2", q.conv2, q.act2),
                             ("conv3", q.conv3, q.act3), ("fc", q.fc, None)):
        w_int = layer.int_weight().detach().cpu().numpy().astype(np.int64)
        s_w = layer.s.detach().abs().double().reshape(-1).cpu().numpy()
        if s_w.size == 1:
            s_w = np.repeat(s_w, w_int.shape[0])
        b_int = np.round(layer.bias.detach().double().cpu().numpy() / (s_in * s_w)).astype(np.int64)
        assert np.abs(b_int).max() < 2 ** 31, (name, "bias does not fit int32")
        e = {"w": w_int, "b": b_int, "bits": int(layer.bits), "s_in": s_in, "s_w": s_w.tolist()}
        if act is not None:
            s_out = float(act.s.detach().abs().cpu())
            mn = [choose_mn(float(r)) for r in s_in * s_w / s_out]
            e["m"] = np.array([m for m, _ in mn], dtype=np.int64)
            e["n"] = np.array([n for _, n in mn], dtype=np.int64)
            e["s_out"] = s_out
            e["max_rel_err_mn"] = float(max(abs(m / 2 ** n - r) / r
                                            for (m, n), r in zip(mn, s_in * s_w / s_out)))
            s_in = s_out
        else:
            assert float(s_w.max()) == float(s_w.min()), "fc scale must be shared by all outputs"
            e["logit_scale"] = float(s_in * s_w[0])
        lim = 2 ** (layer.bits - 1) - 1
        assert w_int.min() >= -lim - 1 and w_int.max() <= lim, (name, w_int.min(), w_int.max())
        p["layers"][name] = e
    bound_report(p)
    return p


def bound_report(p):
    """Worst-case accumulator bound sum|w|*255 + |b| and the signed bits it needs, per layer."""
    for name, e in p["layers"].items():
        wf = np.abs(e["w"].reshape(e["w"].shape[0], -1)).sum(1)
        bound = int((wf * 255 + np.abs(e["b"])).max())
        e["acc_bound"] = bound
        e["acc_bound_bits"] = int(bound).bit_length() + 1        # + sign bit
        assert bound < 2 ** 31, (name, bound)
    return p


# ---------------------------------------------------------------- .mem files (M02 style) ----
def _write_mem(path, values, digits):
    mask = (1 << (4 * digits)) - 1
    with open(path, "w", newline="\n") as f:
        for v in np.asarray(values).reshape(-1):
            f.write(f"{int(v) & mask:0{digits}x}\n")


def _read_mem(path, bits, signed):
    with open(path) as f:
        v = np.array([int(t, 16) for t in f.read().split()], dtype=np.int64)
    if signed:
        v = np.where(v >= 1 << (bits - 1), v - (1 << bits), v)
    return v


def write_export(p, out_dir):
    """Writes <layer>_w.mem (int8: 2 hex digits, int4: 1 hex digit), _b.mem (8), _m.mem (4),
    _n.mem (2) and quant_params.json, the same layout as rtl/mem of M02."""
    os.makedirs(out_dir, exist_ok=True)
    meta = {"format": {
        "weights": "two's complement, one weight per line; int8 -> 2 hex digits, int4 -> 1 hex digit",
        "weight_order_conv": "[out_channel][in_channel][ky][kx] (PyTorch layout), row-major flatten",
        "weight_order_fc": "[out][in]; in = c*H*W + y*W + x of the last pooled map (PyTorch flatten)",
        "bias": "int32, 8 hex digits per line, one per output channel, scale s_in*s_w[c]",
        "m": "uint16, 4 hex digits per line (conv layers)",
        "n": "right shift 0..31, 2 hex digits per line (conv layers)",
        "requant": "y = clamp((acc*M + (n>0 ? 1<<(n-1) : 0)) >> n, 0, 255), arithmetic shift",
        "padding": "conv padding in pixels (0 = valid, 1 = same); padded values are 0",
        "input": "uint8 pixel, scale 1/255, zero point 0 (no mean/std layer)"},
        "meta": p["meta"], "layers": {}}
    for name, e in p["layers"].items():
        digits = 1 if e["bits"] <= 4 else 2
        _write_mem(os.path.join(out_dir, f"{name}_w.mem"), e["w"], digits)
        _write_mem(os.path.join(out_dir, f"{name}_b.mem"), e["b"], 8)
        j = {"shape": list(e["w"].shape), "bits": e["bits"], "s_in": e["s_in"], "s_w": e["s_w"],
             "bias_int": e["b"].tolist(), "acc_bound": e["acc_bound"], "acc_bound_bits": e["acc_bound_bits"]}
        if "m" in e:
            _write_mem(os.path.join(out_dir, f"{name}_m.mem"), e["m"], 4)
            _write_mem(os.path.join(out_dir, f"{name}_n.mem"), e["n"], 2)
            j.update(M=e["m"].tolist(), n=e["n"].tolist(), s_out=e["s_out"], max_rel_err_mn=e["max_rel_err_mn"])
        else:
            j["logit_scale"] = e["logit_scale"]
        if "acc_max_observed" in e:
            j["acc_max_observed"] = e["acc_max_observed"]
            j["acc_observed_bits"] = e["acc_observed_bits"]
        meta["layers"][name] = j
    with open(os.path.join(out_dir, "quant_params.json"), "w", newline="\n") as f:
        json.dump(meta, f, indent=1)


def read_export(out_dir):
    """Reads back exactly what write_export wrote (the golden model only uses these files)."""
    with open(os.path.join(out_dir, "quant_params.json")) as f:
        meta = json.load(f)
    p = {"meta": meta["meta"], "layers": {}}
    for name, j in meta["layers"].items():
        bits = j["bits"]
        digits_bits = 4 if bits <= 4 else 8
        w = _read_mem(os.path.join(out_dir, f"{name}_w.mem"), digits_bits, True).reshape(j["shape"])
        e = {"w": w, "b": _read_mem(os.path.join(out_dir, f"{name}_b.mem"), 32, True), "bits": bits}
        if "M" in j:
            e["m"] = _read_mem(os.path.join(out_dir, f"{name}_m.mem"), 16, False)
            e["n"] = _read_mem(os.path.join(out_dir, f"{name}_n.mem"), 8, False)
        p["layers"][name] = e
    return p


# -------------------------------------------------------------------- numpy golden model ----
def _conv_np(x, w, b, pad, stats=None, name=None):
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = sliding_window_view(x, (3, 3), axis=(2, 3))
    acc = np.einsum("nchwyx,ocyx->nohw", win.astype(np.int64), w.astype(np.int64))
    acc = acc + b.astype(np.int64).reshape(1, -1, 1, 1)
    assert acc.min() >= -(1 << 31) and acc.max() < (1 << 31), "int32 overflow"
    if stats is not None:
        stats[name] = max(stats.get(name, 0), int(np.abs(acc).max()))
    return acc


def _requant_np(acc, m, n):
    m = m.reshape(1, -1, 1, 1)
    n = n.reshape(1, -1, 1, 1)
    rnd = np.where(n > 0, np.left_shift(1, np.maximum(n - 1, 0)), 0)
    return np.clip((acc * m + rnd) >> n, 0, 255).astype(np.uint8)


def _pool_np(x):
    nb, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :, :h2 * 2, :w2 * 2].reshape(nb, c, h2, 2, w2, 2).max(axis=(3, 5))


def golden_infer(img, p, layers=False, stats=None):
    """img uint8 (N,3,32,32) -> labels (smallest index on ties), int32 logits[, layer outputs]."""
    assert img.dtype == np.uint8 and img.ndim == 4 and img.shape[1:] == (3, 32, 32)
    pad = int(p["meta"]["padding"])
    out, x = {}, img
    for k in CONV_LAYERS:
        e = p["layers"][k]
        y = _requant_np(_conv_np(x, e["w"], e["b"], pad, stats, k), e["m"], e["n"])
        out[k] = y
        x = _pool_np(y)
        out["pool" + k[-1]] = x
    e = p["layers"]["fc"]
    acc = x.reshape(x.shape[0], -1).astype(np.int64) @ e["w"].astype(np.int64).T + e["b"]
    assert acc.min() >= -(1 << 31) and acc.max() < (1 << 31), "int32 overflow"
    if stats is not None:
        stats["fc"] = max(stats.get("fc", 0), int(np.abs(acc).max()))
    logits = acc.astype(np.int32)
    out["fc"] = logits
    labels = np.argmax(logits, axis=1)
    return (labels, logits, out) if layers else (labels, logits)


# ------------------------------------------------------------------ PyTorch integer model ----
class TorchInt:
    """Quantized PyTorch model that computes exactly the integer arithmetic (on CPU or GPU)."""

    def __init__(self, p, device="cpu"):
        self.pad = int(p["meta"]["padding"])
        self.dev = device
        L = p["layers"]
        f64 = dict(dtype=torch.float64, device=device)
        self.w = {k: torch.tensor(L[k]["w"], **f64) for k in L}
        self.b = {k: torch.tensor(L[k]["b"], **f64) for k in L}
        self.m = {k: torch.tensor(L[k]["m"], dtype=torch.int64, device=device).view(1, -1, 1, 1) for k in CONV_LAYERS}
        self.n = {k: torch.tensor(L[k]["n"], dtype=torch.int64, device=device).view(1, -1, 1, 1) for k in CONV_LAYERS}

    @torch.no_grad()
    def __call__(self, img_u8, layers=False):
        x = img_u8.to(self.dev).to(torch.float64)
        out = {}
        for k in CONV_LAYERS:
            acc = F.conv2d(x, self.w[k], self.b[k], padding=self.pad)     # exact: |acc| < 2^31 << 2^53
            acc = acc.round().to(torch.int64)
            rnd = torch.where(self.n[k] > 0, torch.ones_like(self.n[k]) << (self.n[k] - 1).clamp_min(0),
                              torch.zeros_like(self.n[k]))
            y = torch.clamp((acc * self.m[k] + rnd) >> self.n[k], 0, 255)
            out[k] = y
            x = F.max_pool2d(y.to(torch.float64), 2, 2)
            out["pool" + k[-1]] = x.to(torch.int64)
        logits = (F.linear(x.flatten(1), self.w["fc"], self.b["fc"])).round().to(torch.int64)
        out["fc"] = logits
        labels = torch.argmax(logits, 1)       # torch.argmax returns the first maximal index
        return (labels, logits, out) if layers else (labels, logits)


def torch_int_accuracy(p, x, y, device="cpu", bs=1000):
    ti = TorchInt(p, device)
    ok = 0
    for k in range(0, len(x), bs):
        ok += (ti(x[k:k + bs])[0].cpu() == y[k:k + bs]).sum().item()
    return ok / len(x)
