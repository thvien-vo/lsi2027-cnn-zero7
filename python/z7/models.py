"""Z7 networks: float model, LSQ quantized model, size counters.

Layout (all configs): conv3x3 -> BN -> ReLU -> maxpool2, three times, then fc.
  Z7-S: widths 16/32/64, padding 0 (valid)  == F0 architecture (fc 256 -> 4)
  Z7-M: widths 32/64/96, padding 1 (same)   (fc 1536 -> 4)
  Z7-L: Z7-M plus one residual block c2->c2 at 8x8 (float + fake-quant only, no integer export yet)
The input is the raw image in [0, 1] (no mean/std layer): with "same" padding the zero border then
means a black pixel both in PyTorch and in the hardware, so nothing has to be folded at the border.
Quantization plan (default): conv1 W8, conv2 W4, conv3 W4, fc W8; activations uint8 after ReLU.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ANIMAL_IDX_10 = [3, 5, 4, 7]   # CIFAR-10 indices of cat, dog, deer, horse (spec class order)

PRESETS = {
    "z7s": {"widths": (16, 32, 64), "padding": 0, "residual": False},
    "z7m": {"widths": (32, 64, 96), "padding": 1, "residual": False},
    "z7l": {"widths": (32, 64, 96), "padding": 1, "residual": True},
}
DEFAULT_BITS = {"conv1": 8, "conv2": 4, "conv3": 4, "res_a": 4, "res_b": 4, "fc": 8}
WEIGHT_BIT_LIMIT = 900_000    # hard limit from the task: total weight bits <= 0.9 Mbit


def arch_config(arch, widths=None):
    cfg = dict(PRESETS[arch])
    if widths is not None:
        cfg["widths"] = tuple(int(w) for w in widths)
    return cfg


def _spatial(padding, residual):
    """Spatial sizes after conv1..conv3 and the final pooled size (32x32 input)."""
    h, sizes = 32, []
    for _ in range(3):
        h = h - 2 + 2 * padding
        sizes.append(h)
        h //= 2
    return sizes, h


class Z7Float(nn.Module):
    def __init__(self, widths=(32, 64, 96), padding=1, residual=False, n_cls=4):
        super().__init__()
        c1, c2, c3 = widths
        self.widths, self.padding, self.residual, self.n_cls = tuple(widths), padding, residual, n_cls
        self.conv1 = nn.Conv2d(3, c1, 3, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        if residual:
            self.res_a = nn.Conv2d(c2, c2, 3, padding=1, bias=False)
            self.bn_a = nn.BatchNorm2d(c2)
            self.res_b = nn.Conv2d(c2, c2, 3, padding=1, bias=False)
            self.bn_b = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=padding, bias=False)
        self.bn3 = nn.BatchNorm2d(c3)
        self.pool = nn.MaxPool2d(2, 2)
        _, hf = _spatial(padding, residual)
        self.fc = nn.Linear(c3 * hf * hf, n_cls)

    def features(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        if self.residual:
            y = F.relu(self.bn_a(self.res_a(x)))
            x = F.relu(self.bn_b(self.res_b(y)) + x)
        return self.pool(F.relu(self.bn3(self.conv3(x))))

    def forward(self, x):
        return self.fc(torch.flatten(self.features(x), 1))


def build_float(cfg, n_cls=4):
    return Z7Float(cfg["widths"], cfg["padding"], cfg["residual"], n_cls)


def size_report(cfg, bits=None, n_cls_hw=4):
    """Parameters, weight bits and MACs per layer of the deployed (4-class) network."""
    bits = dict(DEFAULT_BITS, **(bits or {}))
    c1, c2, c3 = cfg["widths"]
    p = cfg["padding"]
    sizes, hf = _spatial(p, cfg["residual"])
    layers = [("conv1", 3, c1, sizes[0]), ("conv2", c1, c2, sizes[1])]
    if cfg["residual"]:
        h = sizes[1] // 2
        layers += [("res_a", c2, c2, h), ("res_b", c2, c2, h)]
    layers.append(("conv3", c2, c3, sizes[2]))
    rows, tot_w, tot_bits, tot_mac = [], 0, 0, 0
    for name, cin, cout, h in layers:
        w = cin * cout * 9
        mac = w * h * h
        rows.append({"layer": name, "weights": w, "bits": w * bits[name], "macs": mac, "out_hw": h})
        tot_w += w; tot_bits += w * bits[name]; tot_mac += mac
    fin = c3 * hf * hf
    w = fin * n_cls_hw
    rows.append({"layer": "fc", "weights": w, "bits": w * bits["fc"], "macs": w, "out_hw": 1})
    tot_w += w; tot_bits += w * bits["fc"]; tot_mac += w
    return {"layers": rows, "weights": tot_w, "params": tot_w + n_cls_hw, "weight_bits": tot_bits,
            "macs": tot_mac, "fc_in": fin, "fits_bit_limit": tot_bits <= WEIGHT_BIT_LIMIT}


# ----------------------------------------------------------------------------------------------
# LSQ quantization (Esser et al. 2020): learned step size with gradient scaling.
# ----------------------------------------------------------------------------------------------
def _grad_scale(s, g):
    return (s - s * g).detach() + s * g


def _round_pass(x):
    return (x.round() - x).detach() + x


def lsq(x, s, qn, qp, g):
    s = _grad_scale(s, g)
    return _round_pass(torch.clamp(x / s, qn, qp)) * s


def wq_range(bits, full_range=False):
    """Signed symmetric range: [-(2^(b-1)-1), 2^(b-1)-1] like M02 (-127..127); -7..7 for 4 bit."""
    qp = 2 ** (bits - 1) - 1
    return (-qp - 1 if full_range else -qp), qp


class QConv(nn.Module):
    """Conv (BN already folded) with LSQ per-output-channel weight quantization."""

    def __init__(self, w, b, bits, padding, full_range=False):
        super().__init__()
        self.weight = nn.Parameter(w.clone())
        self.bias = nn.Parameter(b.clone())
        self.bits, self.padding = bits, padding
        self.qn, self.qp = wq_range(bits, full_range)
        init = 2 * w.abs().mean((1, 2, 3)) / math.sqrt(self.qp)
        init = torch.maximum(init, w.abs().amax((1, 2, 3)) / self.qp / 4)
        self.s = nn.Parameter(init.clamp_min(1e-8))

    def qweight(self):
        g = 1.0 / math.sqrt(self.weight[0].numel() * self.qp)
        return lsq(self.weight, self.s.view(-1, 1, 1, 1), self.qn, self.qp, g)

    def int_weight(self):
        return torch.clamp(torch.round(self.weight / self.s.view(-1, 1, 1, 1)), self.qn, self.qp)

    def forward(self, x):
        return F.conv2d(x, self.qweight(), self.bias, padding=self.padding)


class QLinear(nn.Module):
    """fc with ONE per-tensor weight scale (spec: the 4 int32 logits must share one unit)."""

    def __init__(self, w, b, bits, full_range=False):
        super().__init__()
        self.weight = nn.Parameter(w.clone())
        self.bias = nn.Parameter(b.clone())
        self.bits = bits
        self.qn, self.qp = wq_range(bits, full_range)
        self.s = nn.Parameter(torch.tensor([max(2 * w.abs().mean().item() / math.sqrt(self.qp),
                                                w.abs().max().item() / self.qp)]))

    def qweight(self):
        g = 1.0 / math.sqrt(self.weight.numel() * self.qp)
        return lsq(self.weight, self.s, self.qn, self.qp, g)

    def int_weight(self):
        return torch.clamp(torch.round(self.weight / self.s), self.qn, self.qp)

    def forward(self, x):
        return F.linear(x, self.qweight(), self.bias)


class QAct(nn.Module):
    """uint8 activation after ReLU, per-tensor LSQ step, zero point 0."""

    def __init__(self):
        super().__init__()
        self.s = nn.Parameter(torch.tensor([1.0 / 32]))
        self.calibrating = False
        self.calib_max = []

    def forward(self, x):
        x = F.relu(x)
        if self.calibrating:
            self.calib_max.append(torch.quantile(x.detach().flatten()[::7].float(), 0.9995).item())
            return x
        g = 1.0 / math.sqrt(x[0].numel() * 255)
        return lsq(x, self.s, 0, 255, g)


def fold_bn(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return conv.weight * s.view(-1, 1, 1, 1), bn.bias - bn.running_mean * s


class Z7Quant(nn.Module):
    """Folded network that the integer hardware computes. Input: x on the k/255 grid."""

    def __init__(self, fm, bits=None, full_range=False, keep_classes=None):
        super().__init__()
        bits = dict(DEFAULT_BITS, **(bits or {}))
        self.widths, self.padding, self.residual = fm.widths, fm.padding, fm.residual
        self.bits = {k: bits[k] for k in ("conv1", "conv2", "conv3", "fc")}
        p = fm.padding
        with torch.no_grad():
            self.conv1 = QConv(*fold_bn(fm.conv1, fm.bn1), bits["conv1"], p, full_range)
            self.conv2 = QConv(*fold_bn(fm.conv2, fm.bn2), bits["conv2"], p, full_range)
            if fm.residual:
                self.res_a = QConv(*fold_bn(fm.res_a, fm.bn_a), bits["res_a"], 1, full_range)
                self.res_b = QConv(*fold_bn(fm.res_b, fm.bn_b), bits["res_b"], 1, full_range)
                self.act_a, self.act_b = QAct(), QAct()
                self.bits.update(res_a=bits["res_a"], res_b=bits["res_b"])
            self.conv3 = QConv(*fold_bn(fm.conv3, fm.bn3), bits["conv3"], p, full_range)
            w, b = fm.fc.weight, fm.fc.bias
            if keep_classes is not None:          # 10-class training: keep the 4 animal rows
                w, b = w[keep_classes], b[keep_classes]
            self.fc = QLinear(w, b, bits["fc"], full_range)
        self.act1, self.act2, self.act3 = QAct(), QAct(), QAct()
        self.pool = nn.MaxPool2d(2, 2)

    def acts(self):
        a = [self.act1, self.act2, self.act3]
        return a + ([self.act_a, self.act_b] if self.residual else [])

    def forward(self, x):
        x = self.pool(self.act1(self.conv1(x)))
        x = self.pool(self.act2(self.conv2(x)))
        if self.residual:
            y = self.act_a(self.res_a(x))
            x = self.act_b(self.res_b(y) + x)
        x = self.pool(self.act3(self.conv3(x)))
        return self.fc(torch.flatten(x, 1))

    @torch.no_grad()
    def calibrate(self, x_batches):
        for a in self.acts():
            a.calibrating, a.calib_max = True, []
        for xb in x_batches:
            self(xb)
        for a in self.acts():
            a.calibrating = False
            a.s.fill_(max(sum(a.calib_max) / len(a.calib_max), 1e-3) / 255.0)
