"""W1A2 Variant 3A — 100% Drop-In Model Upgrade for Locked W1A2 RTL [48, 80, 96, 128] (37/45 BRAM, 0 DSP).

Drop-in compatibility:
  - Identical architecture: W1A2ResNet widths=(48, 80, 96, 128), blocks=(1, 2, 2, 1), uint2 activations,
    Canonical static uint12 Theta (int13 stem), ZERO DSP, ZERO Shift-Add, ZERO RTL changes!
  - Exported canonical_q4_*.npz is checked against ALL assertions of audits/w1a2_rtl_20261216/gen.py!

Clean algorithmic upgrades over J131 (92.85% / 79.03% 2V HFlip; 93.30% / 79.28% Adap 1->2->4V):
  1. Controlled Stanford Dogs ratio (--sdogs-ratio 0.12 = 2,400/20,000 dog slots per epoch, keeping 88%
     CINIC/Pet/STL dogs so CINIC-10 OOD distribution is NOT diluted like J132!).
  2. Extended schedule: 15 ep Stage 1 + 120 ep Stage 2 (incl. 20 ep Clean Polish, w_fd=0 last 10 ep).
  3. True 0-DSP Static-Theta Q4 HFlip selection during Clean Polish (ep 101..120) + BN-recalibrated EMA
     candidate evaluation -> directly maximizes real FPGA integer hardware accuracy without quantization
     checkpoint-selection drift!
  4. Full end-of-run verification on 6,000 validation images across 1-View, 2-View HFlip, 4-View Shift
     (orig+hflip+flipl1+r1), and Adaptive 1->2->4V-Shift (m1=220, m2=440) for both Q0 and Q4.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

if (SCRIPT_DIR / "council.py").exists():
    import council as council_mod
    STANDALONE_KIT = True
else:
    sys.path.insert(0, str(SCRIPT_DIR.parent / "teacher_council_20261211"))
    import council as council_mod
    STANDALONE_KIT = False

CLASS_NAMES = ("cat", "dog", "deer", "horse")


def atomic_write_json(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    txt = json.dumps(obj, indent=2)
    tmp.write_text(txt, encoding="utf-8")
    for _ in range(15):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    path.write_text(txt, encoding="utf-8")


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    for _ in range(15):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    torch.save(obj, path)


def quant_uint2_ste(x: torch.Tensor) -> torch.Tensor:
    xc = x.clamp(0.0, 1.0)
    q = torch.floor(xc * 3.0 + 0.5) / 3.0
    return q - xc.detach() + xc


def bin_weight_ste(w: torch.Tensor) -> torch.Tensor:
    wb = torch.where(w >= 0.0, torch.ones_like(w), -torch.ones_like(w))
    wc = w.clamp(-1.0, 1.0)
    return wb - wc.detach() + wc


def shift_x_edge(x: torch.Tensor, dx: int) -> torch.Tensor:
    if dx == 0:
        return x
    if dx > 0:
        pad = x[:, :, :, :1].expand(-1, -1, -1, dx)
        return torch.cat([pad, x[:, :, :, :-dx]], dim=3)
    k = -dx
    pad = x[:, :, :, -1:].expand(-1, -1, -1, k)
    return torch.cat([x[:, :, :, k:], pad], dim=3)


def augment_det(x_u8: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    b, c, h, w = x_u8.shape
    dev = x_u8.device
    flip = torch.rand(b, generator=g, device=dev) < 0.5
    x = torch.where(flip.view(b, 1, 1, 1), x_u8.flip(3), x_u8)
    pad = 4
    xp = F.pad(x.float(), (pad, pad, pad, pad), mode="reflect").to(torch.uint8)
    oy = torch.randint(0, 2 * pad + 1, (b,), generator=g, device=dev)
    ox = torch.randint(0, 2 * pad + 1, (b,), generator=g, device=dev)
    ys = oy[:, None] + torch.arange(h, device=dev)[None, :]
    xs = ox[:, None] + torch.arange(w, device=dev)[None, :]
    bi = torch.arange(b, device=dev)[:, None, None]
    return xp.permute(0, 2, 3, 1)[bi, ys[:, :, None], xs[:, None, :]].permute(0, 3, 1, 2).contiguous()


def cutout_det(x_u8: torch.Tensor, size: int, g: torch.Generator) -> torch.Tensor:
    if size <= 0:
        return x_u8
    b, c, h, w = x_u8.shape
    dev = x_u8.device
    out = x_u8.clone()
    cy = torch.randint(0, h, (b,), generator=g, device=dev)
    cx = torch.randint(0, w, (b,), generator=g, device=dev)
    half = size // 2
    y1, y2 = (cy - half).clamp(0, h), (cy - half + size).clamp(0, h)
    x1, x2 = (cx - half).clamp(0, w), (cx - half + size).clamp(0, w)
    yy = torch.arange(h, device=dev).view(1, 1, h, 1)
    xx = torch.arange(w, device=dev).view(1, 1, 1, w)
    mask = (yy >= y1.view(b, 1, 1, 1)) & (yy < y2.view(b, 1, 1, 1)) & (xx >= x1.view(b, 1, 1, 1)) & (xx < x2.view(b, 1, 1, 1))
    out[mask.expand(b, c, h, w)] = 128
    return out


def cutmix_det(x_u8: torch.Tensor, y: torch.Tensor, g: torch.Generator):
    b, c, h, w = x_u8.shape
    dev = x_u8.device
    perm = torch.randperm(b, generator=g, device=dev)
    lam = float(torch.empty(1, device=dev).uniform_(0.35, 0.65, generator=g).item())
    cut_rat = math.sqrt(1.0 - lam)
    cw, ch = max(2, int(round(w * cut_rat))), max(2, int(round(h * cut_rat)))
    cx = int(torch.randint(0, w, (1,), generator=g, device=dev).item())
    cy = int(torch.randint(0, h, (1,), generator=g, device=dev).item())
    x1, x2 = max(0, cx - cw // 2), min(w, cx + cw // 2)
    y1, y2 = max(0, cy - ch // 2), min(h, cy + ch // 2)
    out = x_u8.clone()
    out[:, :, y1:y2, x1:x2] = x_u8[perm, :, y1:y2, x1:x2]
    lam_eff = 1.0 - ((x2 - x1) * (y2 - y1)) / float(h * w)
    return out, y, y[perm], lam_eff


def sample_n(idxs: torch.Tensor, n_want: int, g: torch.Generator) -> torch.Tensor:
    n = len(idxs)
    if n >= n_want:
        return idxs[torch.randperm(n, generator=g, device=idxs.device)[:n_want]]
    extra = idxs[torch.randint(0, n, (n_want - n,), generator=g, device=idxs.device)]
    return torch.cat([idxs, extra], dim=0)


def sample_controlled_ood(base_cls_idx: list[torch.Tensor], sd_idx: torch.Tensor | None,
                          n_per_cls: int, sdogs_ratio: float, g: torch.Generator):
    """Sample n_per_cls per class; for dog(1), cap Stanford Dogs strictly at sdogs_ratio (e.g. 12%)!"""
    base_parts = []
    sd_pick = None
    for c in range(4):
        if c == 1 and sd_idx is not None and sdogs_ratio > 0.0:
            n_sd = int(round(n_per_cls * sdogs_ratio))
            n_base = n_per_cls - n_sd
            base_parts.append(sample_n(base_cls_idx[1], n_base, g))
            sd_pick = sample_n(sd_idx, n_sd, g)
        else:
            base_parts.append(sample_n(base_cls_idx[c], n_per_cls, g))
    return torch.cat(base_parts, dim=0), sd_pick


def load_splits_3a(cifar_npz: Path, split_npz: Path, cinic_npz: Path, pet_npz: Path, stl_npz: Path,
                   stanford_dogs_npz: Path | None):
    """Load 108,386 clean base pool + optional 19,159 clean Stanford Dogs (kept separate for controlled mixing!).
    NEVER touches sealed 4k CIFAR test!
    """
    cif = np.load(cifar_npz)
    sp = np.load(split_npz)
    val_idx = sp["validation_indices"]
    tr_mask = np.ones(len(cif["train_all_x"]), dtype=bool)
    tr_mask[val_idx] = False

    xc_all = cif["train_all_x"]
    if xc_all.shape[-1] == 3:
        xc_all = np.transpose(xc_all, (0, 3, 1, 2))
    yc_all = cif["train_all_y"].reshape(-1).astype(np.int64)

    xtr_cif = torch.from_numpy(np.ascontiguousarray(xc_all[tr_mask]))
    ytr_cif = torch.from_numpy(np.ascontiguousarray(yc_all[tr_mask]))
    xva_cif = torch.from_numpy(np.ascontiguousarray(xc_all[val_idx]))
    yva_cif = torch.from_numpy(np.ascontiguousarray(yc_all[val_idx]))

    cin = np.load(cinic_npz)
    xtr_cin = torch.from_numpy(np.ascontiguousarray(cin["train_x"]))
    ytr_cin = torch.from_numpy(np.ascontiguousarray(cin["train_y"].astype(np.int64)))
    xva_ood = torch.from_numpy(np.ascontiguousarray(cin["val_ood_x"]))
    yva_ood = torch.from_numpy(np.ascontiguousarray(cin["val_ood_y"].astype(np.int64)))

    pet = np.load(pet_npz)
    xtr_pet = torch.from_numpy(np.ascontiguousarray(pet["train_x"]))
    ytr_pet = torch.from_numpy(np.ascontiguousarray(pet["train_y"].astype(np.int64)))

    stl = np.load(stl_npz)
    xtr_stl = torch.from_numpy(np.ascontiguousarray(stl["train_x"]))
    ytr_stl = torch.from_numpy(np.ascontiguousarray(stl["train_y"].astype(np.int64)))

    assert len(xtr_cif) == 18000 and len(xva_cif) == 2000
    assert len(xtr_cin) == 77837 and len(xva_ood) == 4000
    assert len(xtr_pet) == 7349 and len(xtr_stl) == 5200

    xtr_base_ood = torch.cat([xtr_cin, xtr_pet, xtr_stl], dim=0)
    ytr_base_ood = torch.cat([ytr_cin, ytr_pet, ytr_stl], dim=0)

    xtr_sd, ytr_sd = None, None
    if stanford_dogs_npz is not None:
        sd = np.load(stanford_dogs_npz)
        xtr_sd = torch.from_numpy(np.ascontiguousarray(sd["train_x"]))
        ytr_sd = torch.from_numpy(np.ascontiguousarray(sd["train_y"].astype(np.int64)))
        assert len(xtr_sd) == 19159 and bool((ytr_sd == 1).all()), "Invalid Stanford Dogs NPZ!"

    return xtr_cif, ytr_cif, xva_cif, yva_cif, xtr_cin, ytr_cin, xtr_base_ood, ytr_base_ood, xtr_sd, ytr_sd, xva_ood, yva_ood


class W1ConvBN2b(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1, in_scale_div: float = 3.0):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.k = k
        self.stride = stride
        self.in_scale_div = in_scale_div
        self.binarize_w = True
        self.w = nn.Parameter(torch.empty(c_out, c_in, k, k))
        nn.init.kaiming_normal_(self.w, mode="fan_out", nonlinearity="relu")
        self.bn = nn.BatchNorm2d(c_out, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = bin_weight_ste(self.w) if self.binarize_w else self.w
        return self.bn(F.conv2d(x, w_eff, bias=None, stride=self.stride, padding=self.k // 2))

    @torch.no_grad()
    def export_3thr(self, frac_bits: int = 4):
        mu = self.bn.running_mean.detach().float().cpu().numpy()
        std = np.sqrt(self.bn.running_var.detach().float().cpu().numpy() + self.bn.eps)
        gamma = self.bn.weight.detach().float().cpu().numpy()
        beta = self.bn.bias.detach().float().cpu().numpy()
        wb = torch.where(self.w.detach().float() >= 0.0, 1.0, -1.0).cpu()

        m = (3.0 / self.in_scale_div) * (gamma / std)
        b = 3.0 * (beta - (gamma * mu) / std)
        neg = m < 0.0
        if np.any(neg):
            wb[torch.from_numpy(neg)] = -wb[torch.from_numpy(neg)]
            m = np.where(neg, -m, m)

        scale_q = float(1 << frac_bits)
        T = np.zeros((3, self.c_out), dtype=np.int64)
        S = np.zeros((self.c_out,), dtype=np.int64)
        BIG = 1 << 30
        for c in range(self.c_out):
            mc, bc = float(m[c]), float(b[c])
            if mc < 1e-8:
                S[c] = BIG
                for ki, thr in enumerate((0.5, 1.5, 2.5)):
                    need_skip = math.ceil(thr - bc - 1e-9)
                    T[ki, c] = int(need_skip * BIG) if need_skip > 0 else -BIG
            else:
                S[c] = int(round(scale_q / mc))
                for ki, thr in enumerate((0.5, 1.5, 2.5)):
                    T[ki, c] = int(math.ceil(((thr - bc) * scale_q) / mc))
        return wb, torch.from_numpy(T), torch.from_numpy(S), frac_bits

    @torch.no_grad()
    def forward_exact_u2(self, x_int: torch.Tensor, wb: torch.Tensor, T: torch.Tensor, S: torch.Tensor,
                         frac_bits: int, skip_u2: torch.Tensor | None = None) -> torch.Tensor:
        dev = x_int.device
        y_int = torch.round(F.conv2d(x_int.float(), wb.to(dev).float(), stride=self.stride, padding=self.k // 2)).to(torch.int64)
        y_q = y_int << frac_bits
        if skip_u2 is not None:
            s_vec = S.to(dev).view(1, -1, 1, 1)
            sk = skip_u2.to(torch.int64)
            off = torch.where(
                sk == 0, torch.zeros_like(y_q),
                torch.where(sk == 1, s_vec, torch.where(sk == 2, s_vec << 1, s_vec + (s_vec << 1)))
            )
            y_q = y_q + off
        T_d = T.to(dev)
        return (
            (y_q >= T_d[0].view(1, -1, 1, 1)).to(torch.int32)
            + (y_q >= T_d[1].view(1, -1, 1, 1)).to(torch.int32)
            + (y_q >= T_d[2].view(1, -1, 1, 1)).to(torch.int32)
        )

    @torch.no_grad()
    def export_canonical_theta(self, frac_bits: int = 4, has_skip: bool = False):
        wb, T, S, fb = self.export_3thr(frac_bits=frac_bits)
        den = 1 << fb
        N = self.c_in * self.k * self.k
        is_stem = (self.in_scale_div > 10.0)
        n_neg = (wb < 0).reshape(self.c_out, -1).sum(dim=1).numpy().astype(np.int64)
        n_skips = 4 if has_skip else 1
        theta = np.zeros((self.c_out, n_skips, 3), dtype=np.int32)
        T_np, S_np = T.numpy(), S.numpy()
        lo, hi = (-3457, 3457) if is_stem else (0, 3 * N + 1)
        for c in range(self.c_out):
            off = 0 if is_stem else int(3 * n_neg[c])
            for s in range(n_skips):
                for k in range(3):
                    num = int(T_np[k, c]) - s * int(S_np[c])
                    cdiv = -((-num) // den)
                    theta[c, s, k] = max(lo, min(hi, cdiv + off))
        assert (np.diff(theta, axis=2) >= 0).all(), "Non-monotonic thresholds!"
        if not is_stem:
            assert int(theta.min()) >= 0 and int(theta.max()) <= 4095
        else:
            # Exact audits/w1a2_rtl_20261216/gen.py stem assertion: sth = th[:,0] - nneg + 3456 in [0, 8191]
            sth = theta[:, 0, :] - n_neg[:, None] + 3456
            assert int(sth.min()) >= 0 and int(sth.max()) < 8192, f"Stem gen.py range overflow: {sth.min()}..{sth.max()}"
        return wb, torch.from_numpy(theta), torch.from_numpy(n_neg.astype(np.int32)), is_stem

    @torch.no_grad()
    def forward_canonical_theta(self, x_int: torch.Tensor, wb: torch.Tensor, theta: torch.Tensor,
                                n_neg: torch.Tensor, is_stem: bool, skip_u2: torch.Tensor | None = None) -> torch.Tensor:
        dev = x_int.device
        y_int = torch.round(F.conv2d(x_int.float(), wb.to(dev).float(), stride=self.stride, padding=self.k // 2)).to(torch.int32)
        val = y_int if is_stem else (y_int + (3 * n_neg.to(dev)).view(1, -1, 1, 1))
        th = theta.to(dev)
        if skip_u2 is None:
            t0, t1, t2 = th[:, 0, 0].view(1, -1, 1, 1), th[:, 0, 1].view(1, -1, 1, 1), th[:, 0, 2].view(1, -1, 1, 1)
        else:
            B, C, H, W = val.shape
            c_idx = torch.arange(C, device=dev).view(1, C, 1, 1).expand(B, C, H, W)
            t_sel = th[c_idx, skip_u2.to(torch.long)]
            t0, t1, t2 = t_sel[..., 0], t_sel[..., 1], t_sel[..., 2]
        return (val >= t0).to(torch.int32) + (val >= t1).to(torch.int32) + (val >= t2).to(torch.int32)


class W1A2BasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.stride, self.c_in, self.c_out = stride, c_in, c_out
        self.conv1 = W1ConvBN2b(c_in, c_out, k=3, stride=stride, in_scale_div=3.0)
        self.conv2 = W1ConvBN2b(c_out, c_out, k=3, stride=1, in_scale_div=3.0)
        self.sc = W1ConvBN2b(c_in, c_out, k=1, stride=1, in_scale_div=3.0) if (stride != 1 or c_in != c_out) else None

    def set_binarize_weights(self, flag: bool):
        self.conv1.binarize_w = flag
        self.conv2.binarize_w = flag
        if self.sc is not None:
            self.sc.binarize_w = flag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = quant_uint2_ste(self.conv1(x))
        out = self.conv2(out)
        if self.sc is not None:
            if self.stride == 2:
                avg_f = F.avg_pool2d(x, 2, 2)
                s2x2 = F.avg_pool2d(torch.round(x.detach() * 3.0), 2, 2, divisor_override=1)
                q_pool = torch.floor((s2x2 + 2.0) / 4.0).clamp(0.0, 3.0) / 3.0
                xs = q_pool - avg_f.detach() + avg_f
            else:
                xs = x
            skip = quant_uint2_ste(self.sc(xs))
        else:
            skip = x
        return quant_uint2_ste(out + skip)

    @torch.no_grad()
    def _pool2(self, x_u2: torch.Tensor) -> torch.Tensor:
        s2x2 = x_u2[:, :, 0::2, 0::2] + x_u2[:, :, 0::2, 1::2] + x_u2[:, :, 1::2, 0::2] + x_u2[:, :, 1::2, 1::2]
        return ((s2x2 + 2) >> 2).clamp(0, 3)

    @torch.no_grad()
    def forward_exact_int(self, x_u2: torch.Tensor, exp_dict: dict) -> torch.Tensor:
        mid_u2 = self.conv1.forward_exact_u2(x_u2, *exp_dict["c1"], skip_u2=None)
        if self.sc is not None:
            xs_u2 = self._pool2(x_u2) if self.stride == 2 else x_u2
            skip_u2 = self.sc.forward_exact_u2(xs_u2, *exp_dict["sc"], skip_u2=None)
        else:
            skip_u2 = x_u2
        return self.conv2.forward_exact_u2(mid_u2, *exp_dict["c2"], skip_u2=skip_u2)

    @torch.no_grad()
    def forward_canonical_int(self, x_u2: torch.Tensor, exp_dict: dict) -> torch.Tensor:
        mid_u2 = self.conv1.forward_canonical_theta(x_u2, *exp_dict["c1"], skip_u2=None)
        if self.sc is not None:
            xs_u2 = self._pool2(x_u2) if self.stride == 2 else x_u2
            skip_u2 = self.sc.forward_canonical_theta(xs_u2, *exp_dict["sc"], skip_u2=None)
        else:
            skip_u2 = x_u2
        return self.conv2.forward_canonical_theta(mid_u2, *exp_dict["c2"], skip_u2=skip_u2)


class W1A2Head(nn.Module):
    def __init__(self, c_last: int, n_cls: int = 4, dropout_p: float = 0.10):
        super().__init__()
        self.c_last, self.binarize_w = c_last, True
        self.drop = nn.Dropout(p=dropout_p)
        self.w = nn.Parameter(torch.empty(n_cls, c_last))
        nn.init.kaiming_normal_(self.w, mode="fan_out", nonlinearity="linear")
        self.scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(float(c_last))))
        self.bias = nn.Parameter(torch.zeros(n_cls))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.drop(x).sum(dim=(2, 3))
        w_eff = bin_weight_ste(self.w) if self.binarize_w else self.w
        return F.linear(s, w_eff) * self.scale.abs().clamp(min=1e-4) + self.bias

    @torch.no_grad()
    def export_integer(self):
        w_pm1 = torch.where(self.w.detach().float() >= 0.0, 1.0, -1.0)
        sc = float(self.scale.detach().abs().clamp(min=1e-4).item())
        b_int = torch.round(self.bias.detach().float() * 3.0 / sc).to(torch.int32)
        return w_pm1, b_int


class W1A2ResNet(nn.Module):
    def __init__(self, widths=(48, 80, 96, 128), blocks=(1, 2, 2, 1), head_drop: float = 0.10):
        super().__init__()
        self.widths, self.blocks_cfg = tuple(widths), tuple(blocks)
        c0, _, _, c3 = widths
        self.stem = W1ConvBN2b(3, c0, k=3, stride=1, in_scale_div=128.0)
        blks, cin = [], c0
        for st_idx, (cout, n_blk) in enumerate(zip(widths, blocks)):
            for b in range(n_blk):
                st = 2 if (st_idx > 0 and b == 0) else 1
                blks.append(W1A2BasicBlock(cin, cout, stride=st))
                cin = cout
        self.blocks = nn.ModuleList(blks)
        self.head = W1A2Head(c3, 4, dropout_p=head_drop)

    def set_binarize_weights(self, flag: bool):
        self.stem.binarize_w = flag
        for blk in self.blocks:
            blk.set_binarize_weights(flag)
        self.head.binarize_w = flag

    def set_head_drop(self, p: float):
        self.head.drop.p = p

    @torch.no_grad()
    def prepare_stage2_handoff(self):
        convs = [self.stem]
        for blk in self.blocks:
            convs.extend([blk.conv1, blk.conv2])
            if blk.sc is not None:
                convs.append(blk.sc)
        for cv in convs:
            m = float(cv.w.abs().mean().item())
            if m > 1e-8:
                cv.w.mul_(0.35 / m).clamp_(-0.95, 0.95)
        mh = float(self.head.w.abs().mean().item())
        if mh > 1e-8:
            self.head.w.mul_(0.35 / mh).clamp_(-0.95, 0.95)
        self.set_binarize_weights(True)

    def total_weight_bits(self) -> int:
        tot = self.stem.w.numel() + self.head.w.numel()
        for blk in self.blocks:
            tot += blk.conv1.w.numel() + blk.conv2.w.numel() + (blk.sc.w.numel() if blk.sc is not None else 0)
        return tot

    def total_macs(self) -> int:
        h = 32
        ops = self.stem.c_in * self.stem.c_out * 9 * h * h
        for blk in self.blocks:
            ho = h // blk.stride
            ops += (blk.c_in * blk.c_out * 9 + blk.c_out * blk.c_out * 9 + (blk.c_in * blk.c_out if blk.sc is not None else 0)) * ho * ho
            h = ho
        return ops

    def forward_with_pre(self, x_u8: torch.Tensor):
        x = quant_uint2_ste(self.stem((x_u8.float() - 128.0) / 128.0))
        tap_idx = {sum(self.blocks_cfg[:2]) - 1: "3", sum(self.blocks_cfg[:3]) - 1: "5", sum(self.blocks_cfg[:4]) - 1: "7"}
        feats = {}
        for bi, blk in enumerate(self.blocks):
            x = blk(x)
            if bi in tap_idx:
                feats[tap_idx[bi]] = x
        return self.head(x), feats

    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        return self.forward_with_pre(x_u8)[0]

    @torch.no_grad()
    def export_exact_int_params(self, frac_bits: int = 4):
        exp = {"stem": self.stem.export_3thr(frac_bits=frac_bits), "blocks": []}
        for blk in self.blocks:
            bd = {"c1": blk.conv1.export_3thr(frac_bits=frac_bits), "c2": blk.conv2.export_3thr(frac_bits=frac_bits)}
            if blk.sc is not None:
                bd["sc"] = blk.sc.export_3thr(frac_bits=frac_bits)
            exp["blocks"].append(bd)
        exp["head"] = self.head.export_integer()
        return exp

    @torch.no_grad()
    def forward_exact_integer_hardware(self, x_u8: torch.Tensor, dev, exp_params: dict) -> torch.Tensor:
        self.eval()
        x_u2 = self.stem.forward_exact_u2(x_u8.to(dev).to(torch.int32) - 128, *exp_params["stem"], skip_u2=None)
        for blk, bd in zip(self.blocks, exp_params["blocks"]):
            x_u2 = blk.forward_exact_int(x_u2, bd)
        w_h, b_h = exp_params["head"]
        return torch.round(F.linear(x_u2.sum(dim=(2, 3)).float(), w_h.to(dev).float())).to(torch.int32) + b_h.to(dev).view(1, 4)

    @torch.no_grad()
    def export_canonical_params(self, frac_bits: int = 4):
        exp = {"frac_bits": frac_bits, "stem": self.stem.export_canonical_theta(frac_bits=frac_bits, has_skip=False), "blocks": []}
        for blk in self.blocks:
            bd = {
                "c1": blk.conv1.export_canonical_theta(frac_bits=frac_bits, has_skip=False),
                "c2": blk.conv2.export_canonical_theta(frac_bits=frac_bits, has_skip=True),
            }
            if blk.sc is not None:
                bd["sc"] = blk.sc.export_canonical_theta(frac_bits=frac_bits, has_skip=False)
            exp["blocks"].append(bd)
        exp["head"] = self.head.export_integer()
        return exp

    @torch.no_grad()
    def forward_canonical_hardware(self, x_u8: torch.Tensor, dev, canon_params: dict) -> torch.Tensor:
        self.eval()
        x_u2 = self.stem.forward_canonical_theta(x_u8.to(dev).to(torch.int32) - 128, *canon_params["stem"], skip_u2=None)
        for blk, bd in zip(self.blocks, canon_params["blocks"]):
            x_u2 = blk.forward_canonical_int(x_u2, bd)
        w_h, b_h = canon_params["head"]
        return torch.round(F.linear(x_u2.sum(dim=(2, 3)).float(), w_h.to(dev).float())).to(torch.int32) + b_h.to(dev).view(1, 4)

    @torch.no_grad()
    def save_canonical_npz(self, canon_params: dict, out_npz: Path, golden: dict | None = None):
        payload = {
            "widths": np.asarray(self.widths, dtype=np.int32),
            "blocks": np.asarray(self.blocks_cfg, dtype=np.int32),
            "frac_bits": np.asarray(canon_params["frac_bits"], dtype=np.int32),
        }
        def pack_layer(prefix: str, tup):
            wb, theta, n_neg, is_stem = tup
            payload[f"{prefix}_w_bit"] = (wb.numpy() > 0).astype(np.uint8)
            payload[f"{prefix}_theta"] = theta.numpy().astype(np.int16 if is_stem else np.uint16)
            payload[f"{prefix}_n_neg"] = n_neg.numpy().astype(np.uint16)
        pack_layer("stem", canon_params["stem"])
        for bi, bd in enumerate(canon_params["blocks"]):
            pack_layer(f"b{bi}_c1", bd["c1"])
            pack_layer(f"b{bi}_c2", bd["c2"])
            if "sc" in bd:
                pack_layer(f"b{bi}_sc", bd["sc"])
        w_h, b_h = canon_params["head"]
        payload["head_w_bit"] = (w_h.cpu().numpy() > 0).astype(np.uint8)
        payload["head_bias_int"] = b_h.cpu().numpy().astype(np.int32)
        if golden is not None:
            for k, v in golden.items():
                payload[k] = v
        np.savez(out_npz, **payload)


class FDProjectors(nn.Module):
    def __init__(self, widths=(48, 80, 96, 128)):
        super().__init__()
        _, c1, c2, c3 = widths
        self.p1 = nn.ModuleDict({"3": nn.Conv2d(c1, 128, 1), "5": nn.Conv2d(c2, 256, 1), "7": nn.Conv2d(c3, 512, 1)})
        self.p2 = nn.ModuleDict({"3": nn.Conv2d(c1, 128, 1), "5": nn.Conv2d(c2, 256, 1), "7": nn.Conv2d(c3, 512, 1)})

    def loss(self, sf: dict, f1: dict, f2: dict) -> torch.Tensor:
        tot = 0.0
        for k in ("3", "5", "7"):
            a1 = F.normalize(self.p1[k](sf[k]), p=2, dim=1, eps=1e-6)
            a2 = F.normalize(self.p2[k](sf[k]), p=2, dim=1, eps=1e-6)
            b1 = F.normalize(f1[k], p=2, dim=1, eps=1e-6)
            b2 = F.normalize(f2[k], p=2, dim=1, eps=1e-6)
            tot = tot + (1.0 - (a1 * b1).sum(dim=1).mean()) + (1.0 - (a2 * b2).sum(dim=1).mean())
        return tot / 6.0


@torch.no_grad()
def teacher_forward_with_feats(teacher: nn.Module, x_f01: torch.Tensor, tap_indices: tuple[int, int, int]):
    x = (x_f01 - teacher.mean) / teacher.std
    x = teacher.stem(x)
    feats = {}
    i3, i5, i7 = tap_indices
    for idx, blk in enumerate(teacher.layers):
        x = blk(x)
        if idx == i3:
            feats["3"] = x.float()
        elif idx == i5:
            feats["5"] = x.float()
        elif idx == i7:
            feats["7"] = x.float()
    return teacher.fc(F.adaptive_avg_pool2d(x, 1).flatten(1)).float(), feats


@torch.no_grad()
def eval_model(model: W1A2ResNet, x, y, dev, exp_params=None, canon_params=None, bs: int = 256):
    model.eval()
    scores = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        if canon_params is not None:
            out = model.forward_canonical_hardware(xb, dev, canon_params).cpu()
        elif exp_params is not None:
            out = model.forward_exact_integer_hardware(xb, dev, exp_params).cpu()
        else:
            out = model(xb.to(dev)).cpu()
        scores.append(out)
    sc = torch.cat(scores, 0)
    pred = sc.argmax(1)
    acc = float((pred == y).float().mean().item() * 100.0)
    per_cls = {CLASS_NAMES[c]: round(float((pred[y == c] == c).float().mean().item() * 100.0), 2) for c in range(4)}
    return acc, per_cls, sc


def score_metrics(sc: torch.Tensor, y: torch.Tensor):
    pred = sc.argmax(1)
    acc = float((pred == y).float().mean().item() * 100.0)
    pc = {CLASS_NAMES[c]: round(float((pred[y == c] == c).float().mean().item() * 100.0), 2) for c in range(4)}
    return acc, pc


def eval_adap_124(s_list: list[torch.Tensor], y: torch.Tensor, m1: int = 220, m2: int = 440):
    s1 = s_list[0]
    v1 = torch.topk(s1, 2, dim=1).values
    stop1 = (v1[:, 0] - v1[:, 1]) >= m1
    s2 = s1 + s_list[1]
    v2 = torch.topk(s2, 2, dim=1).values
    need4 = (~stop1) & ((v2[:, 0] - v2[:, 1]) < m2)
    s4 = s1 + s_list[1] + s_list[2] + s_list[3]
    out = torch.where(stop1[:, None], s1, torch.where(need4[:, None], s4, s2))
    passes = torch.where(stop1, 1.0, torch.where(need4, 4.0, 2.0))
    acc, pc = score_metrics(out, y)
    return acc, pc, float(passes.mean().item())


@torch.no_grad()
def recalibrate_bn(model: W1A2ResNet, x_pool: torch.Tensor, dev: torch.device, g: torch.Generator, n_batches: int = 24, bs: int = 256):
    model.train()
    model.set_head_drop(0.0)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative moving average!
    perm = torch.randperm(len(x_pool), generator=g, device=dev)
    for bi in range(n_batches):
        b = perm[bi * bs:(bi + 1) * bs]
        if len(b) == 0:
            break
        model(augment_det(x_pool[b], g))
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    model.eval()


def self_test(args):
    torch.manual_seed(0)
    xtr_c, _, xva_c, _, _, _, xtr_bo, ytr_bo, xtr_sd, _, xva_o, _ = load_splits_3a(
        args.cifar_npz, args.split_npz, args.cinic_npz, args.pet_npz, args.stl_npz, args.stanford_dogs_npz
    )
    assert len(xtr_c) + len(xtr_bo) == 108386
    assert xtr_sd is not None and len(xtr_sd) == 19159
    assert args.t1_ckpt.exists() and args.t2_ckpt.exists()

    # Check controlled 12% Stanford Dogs sampler exact counts
    g_cpu = torch.Generator().manual_seed(7)
    base_cls = [torch.nonzero(ytr_bo == c, as_tuple=False).squeeze(1) for c in range(4)]
    sd_idx = torch.arange(len(xtr_sd))
    bp, sp = sample_controlled_ood(base_cls, sd_idx, 20000, args.sdogs_ratio, g_cpu)
    exp_sd = int(round(20000 * args.sdogs_ratio))
    assert len(sp) == exp_sd and len(bp) + len(sp) == 80000

    m = W1A2ResNet(widths=tuple(args.widths), blocks=tuple(args.blocks), head_drop=0.1)
    proj = FDProjectors(widths=tuple(args.widths))
    t1 = council_mod.load_teacher(args.t1_ckpt, "cpu")
    t2 = council_mod.load_teacher(args.t2_ckpt, "cpu")

    dummy = xva_c[:8]
    dummy_f = dummy.float() / 255.0
    _, f1 = teacher_forward_with_feats(t1, dummy_f, (3, 5, 7))
    _, f2 = teacher_forward_with_feats(t2, dummy_f, (6, 12, 15))

    m.set_binarize_weights(False)
    m.train()
    out1, sf1 = m.forward_with_pre(dummy)
    (out1.sum() + proj.loss(sf1, f1, f2)).backward()
    m.prepare_stage2_handoff()
    m.zero_grad()
    out2, sf2 = m.forward_with_pre(dummy)
    (out2.sum() + proj.loss(sf2, f1, f2)).backward()
    assert m.stem.w.grad is not None and float(m.stem.w.grad.abs().sum()) > 0

    with torch.no_grad():
        m.blocks[0].conv1.bn.weight[0] = -1.3
        m.blocks[-1].conv2.bn.weight[0] = 1e-4
    m.eval()
    exp_q4 = m.export_exact_int_params(frac_bits=4)
    can_q4 = m.export_canonical_params(frac_bits=4)
    with torch.no_grad():
        s_q4 = m.forward_exact_integer_hardware(dummy, torch.device("cpu"), exp_q4)
        s_c4 = m.forward_canonical_hardware(dummy, torch.device("cpu"), can_q4)
        assert int((s_q4 - s_c4).abs().max().item()) == 0

    w_bits = m.total_weight_bits()
    macs_m = m.total_macs() / 1e6
    assert w_bits == 850448 and abs(macs_m - 123.027456) < 0.01, "Drop-in [48,80,96,128] mismatch!"
    print(
        f"W1A2_3A_SELFTEST_PASS: 108,386 base + {len(xtr_sd):,} SDogs (ratio={args.sdogs_ratio:.2f} -> {exp_sd}/20k dog slots) | "
        f"drop-in widths={list(args.widths)} 1b_w={w_bits:,}b (37 BRAM RTL) ops={macs_m:.2f}M | "
        f"Static-Theta Q4 diff=0 & gen.py bounds PASS!",
        flush=True,
    )


def main():
    lsi_root = SCRIPT_DIR.parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs=4, default=[48, 80, 96, 128])
    ap.add_argument("--blocks", type=int, nargs=4, default=[1, 2, 2, 1])
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--s1-epochs", type=int, default=15)
    ap.add_argument("--s2-epochs", type=int, default=120)
    ap.add_argument("--polish-epochs", type=int, default=20)
    ap.add_argument("--fd-zero-epochs", type=int, default=10)
    ap.add_argument("--sdogs-ratio", type=float, default=0.12)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--s1-lr", type=float, default=3e-3)
    ap.add_argument("--s2-lr", type=float, default=2.5e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--cutout", type=int, default=8)
    ap.add_argument("--cutmix-p", type=float, default=0.25)
    ap.add_argument("--head-drop", type=float, default=0.10)
    ap.add_argument("--kd-temp", type=float, default=3.0)
    ap.add_argument("--kd-alpha", type=float, default=0.85)
    ap.add_argument("--w-fd", type=float, default=0.40)
    ap.add_argument("--out-dir", type=Path, default=None)
    default_cifar = SCRIPT_DIR / "data" / "four_classes.npz" if STANDALONE_KIT else lsi_root / "L02_accuracy_reproduction_20261208" / "data" / "four_classes.npz"
    default_split = SCRIPT_DIR / "data" / "split_indices.npz" if STANDALONE_KIT else lsi_root / "CLGN_contest_rebuild_20261208" / "runs" / "contest4_k16" / "split_indices.npz"
    default_ext = SCRIPT_DIR / "data" if STANDALONE_KIT else SCRIPT_DIR.parent / "xnor_logic_screen" / "external_data"
    default_t1 = SCRIPT_DIR / "teachers" / "teacher_r18_w64_95k.pt" if STANDALONE_KIT else SCRIPT_DIR.parent / "xnor_logic_screen" / "runs" / "teacher_r18_w64_95k" / "teacher_r18_w64_95k.pt"
    default_t2 = SCRIPT_DIR / "teachers" / "teacher2_resnet34_w64_95k_pet.pt" if STANDALONE_KIT else SCRIPT_DIR.parent / "xnor_logic_screen" / "runs" / "teacher2_r34_w64_95k_pet" / "teacher2_resnet34_w64_95k_pet.pt"
    ap.add_argument("--cifar-npz", type=Path, default=default_cifar)
    ap.add_argument("--split-npz", type=Path, default=default_split)
    ap.add_argument("--cinic-npz", type=Path, default=default_ext / "cinic10_imagenet_4cls.npz")
    ap.add_argument("--pet-npz", type=Path, default=default_ext / "oxford_pet_catdog_32.npz")
    ap.add_argument("--stl-npz", type=Path, default=default_ext / "stl10_4cls_32.npz")
    ap.add_argument("--stanford-dogs-npz", type=Path, default=default_ext / "stanford_dogs_clean_32.npz")
    ap.add_argument("--t1-ckpt", type=Path, default=default_t1)
    ap.add_argument("--t2-ckpt", type=Path, default=default_t2)
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args()

    if args.out_dir is None:
        rtag = int(round(args.sdogs_ratio * 100))
        args.out_dir = SCRIPT_DIR / "runs" / f"w1a2_3A_48_80_96_128_sd{rtag}pct_ep{args.s2_epochs}_s{args.seed}"

    self_test(args)
    if args.selftest_only:
        return

    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    (xtr_cif, ytr_cif, xva_cif, yva_cif, xtr_cin, ytr_cin,
     xtr_bo, ytr_bo, xtr_sd, ytr_sd, xva_ood, yva_ood) = load_splits_3a(
        args.cifar_npz, args.split_npz, args.cinic_npz, args.pet_npz, args.stl_npz, args.stanford_dogs_npz
    )
    rng_sub = np.random.default_rng(0)
    tr_cif_2k = rng_sub.choice(len(xtr_cif), size=2000, replace=False)
    tr_ood_2k = rng_sub.choice(len(xtr_cin), size=2000, replace=False)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x_cif_2x = torch.cat([xtr_cif, xtr_cif], dim=0).to(dev)
    y_cif_2x = torch.cat([ytr_cif, ytr_cif], dim=0).to(dev)
    x_bo_d, y_bo_d = xtr_bo.to(dev), ytr_bo.to(dev)
    x_sd_d, y_sd_d = xtr_sd.to(dev), ytr_sd.to(dev)
    base_cls_idx = [torch.nonzero(y_bo_d == c, as_tuple=False).squeeze(1) for c in range(4)]
    sd_idx = torch.arange(len(x_sd_d), device=dev)
    n_ood_per_cls = 20000

    t1 = council_mod.load_teacher(args.t1_ckpt, dev)
    t2 = council_mod.load_teacher(args.t2_ckpt, dev)

    model = W1A2ResNet(widths=tuple(args.widths), blocks=tuple(args.blocks), head_drop=args.head_drop).to(dev)
    proj = FDProjectors(widths=tuple(args.widths)).to(dev)
    w_bits = model.total_weight_bits()
    w_bram = round(w_bits / 36864.0, 2)
    macs_m = round(model.total_macs() / 1e6, 2)
    g = torch.Generator(device=dev).manual_seed(args.seed + 404)
    t_total = time.time()

    # Precompute HFlip validation tensors for fast Q4-Polish tracking
    xva_cif_f = xva_cif.flip(3)
    xva_ood_f = xva_ood.flip(3)

    ema_model = None

    def update_ema(ema_m: W1A2ResNet, src_m: W1A2ResNet, decay: float):
        with torch.no_grad():
            for pe, ps in zip(ema_m.parameters(), src_m.parameters()):
                pe.mul_(decay).add_(ps, alpha=1.0 - decay)

    def run_epoch(opt, use_aug: bool, w_fd: float, track_ema: bool = False):
        model.train()
        proj.train()
        t0 = time.time()
        bp, sp = sample_controlled_ood(base_cls_idx, sd_idx, n_ood_per_cls, args.sdogs_ratio, g)
        if sp is not None:
            x_ep = torch.cat([x_cif_2x, x_bo_d[bp], x_sd_d[sp]], dim=0)
            y_ep = torch.cat([y_cif_2x, y_bo_d[bp], y_sd_d[sp]], dim=0)
        else:
            x_ep = torch.cat([x_cif_2x, x_bo_d[bp]], dim=0)
            y_ep = torch.cat([y_cif_2x, y_bo_d[bp]], dim=0)
        perm = torch.randperm(len(x_ep), generator=g, device=dev)
        loss_sum, fd_sum, nb = 0.0, 0.0, 0

        for i in range(0, len(x_ep), args.bs):
            b = perm[i:i + args.bs]
            xb = augment_det(x_ep[b], g)
            yb = y_ep[b]
            use_cm = False
            if use_aug:
                use_cm = (args.cutmix_p > 0.0) and (torch.rand(1, generator=g, device=dev).item() < args.cutmix_p)
                if use_cm:
                    xb, ya, yb2, lam = cutmix_det(xb, yb, g)
                elif args.cutout > 0:
                    xb = cutout_det(xb, args.cutout, g)

            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                xf = xb.float() / 255.0
                l1, f1 = teacher_forward_with_feats(t1, xf, (3, 5, 7))
                l2, f2 = teacher_forward_with_feats(t2, xf, (6, 12, 15))
                t_logits = 0.5 * (l1 + l2)

            logits, sf = model.forward_with_pre(xb)
            T = args.kd_temp
            kl = F.kl_div(F.log_softmax(logits / T, dim=-1), F.softmax(t_logits / T, dim=-1), reduction="batchmean") * (T * T)
            ce = (lam * F.cross_entropy(logits, ya) + (1.0 - lam) * F.cross_entropy(logits, yb2)) if use_cm else F.cross_entropy(logits, yb)
            loss_main = args.kd_alpha * kl + (1.0 - args.kd_alpha) * ce
            loss_fd = proj.loss(sf, f1, f2) if w_fd > 0.0 else logits.new_zeros(())
            loss = loss_main + w_fd * loss_fd

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()  # NO grad clipping!
            if track_ema and ema_model is not None:
                update_ema(ema_model, model, args.ema_decay)
            loss_sum += float(loss_main.item())
            fd_sum += float(loss_fd.item())
            nb += 1

        va_cif, pc_cif, _ = eval_model(model, xva_cif, yva_cif, dev)
        va_ood, pc_ood, _ = eval_model(model, xva_ood, yva_ood, dev)
        return loss_sum / nb, fd_sum / nb, va_cif, pc_cif, va_ood, pc_ood, time.time() - t0, x_ep

    # ================= STAGE 1: FP32 W + 2-bit uint2 A =================
    print(
        f"\n=== STAGE 1 (W1A2 3A, FP32 W + 2b A, SDogs={args.sdogs_ratio*100:.0f}% of dog slots) "
        f"widths={list(args.widths)} raw_W={w_bram} BRAM | {args.s1_epochs} ep ===",
        flush=True,
    )
    model.set_binarize_weights(False)
    model.set_head_drop(args.head_drop)
    opt1 = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=args.s1_lr, weight_decay=args.wd)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.s1_epochs, eta_min=1e-4)
    s1_best_comb, s1_best_ep, s1_hist = -1.0, 0, []
    s1_best_pt = args.out_dir / "stage1_best.pt"

    for ep in range(1, args.s1_epochs + 1):
        loss_v, fd_v, va_cif, pc_cif, va_ood, pc_ood, dt, _ = run_epoch(opt1, use_aug=True, w_fd=args.w_fd)
        sched1.step()
        comb = 0.5 * va_cif + 0.5 * va_ood
        lr_now = opt1.param_groups[0]["lr"]
        star = ""
        if comb > s1_best_comb:
            s1_best_comb, s1_best_ep = comb, ep
            atomic_save({"state": model.state_dict(), "proj": proj.state_dict(), "epoch": ep,
                         "val_cif": va_cif, "val_ood": va_ood, "comb": comb}, s1_best_pt)
            star = " *S1"
        s1_hist.append({"ep": ep, "lr": round(lr_now, 6), "loss": round(loss_v, 4), "val_cif": round(va_cif, 2),
                        "val_ood": round(va_ood, 2), "dog_ood": pc_ood["dog"], "comb": round(comb, 2), "dt": round(dt, 1)})
        print(
            f"[S1-3A] ep {ep:2d}/{args.s1_epochs} lr {lr_now:.5f} loss {loss_v:.4f} fd {fd_v:.3f} "
            f"cif {va_cif:.2f}% | ood {va_ood:.2f}% (cat {pc_ood['cat']:.1f} dog {pc_ood['dog']:.1f}) | comb {comb:.2f}% ({dt:.1f}s){star}",
            flush=True,
        )

    ck1 = torch.load(s1_best_pt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck1["state"])
    proj.load_state_dict(ck1["proj"])
    model.prepare_stage2_handoff()
    s1_min = round((time.time() - t_total) / 60.0, 1)
    print(f"-> STAGE 1 DONE ({s1_min:.1f} min): best ep {s1_best_ep} cif={ck1['val_cif']:.2f}% | ood={ck1['val_ood']:.2f}%. Entering STAGE 2 (120 ep)!", flush=True)

    # ================= STAGE 2: 100% 1-bit W + 2-bit A (with True Q4 HFlip Selection in Polish + EMA!) =================
    polish_start = args.s2_epochs - args.polish_epochs + 1
    fd_zero_start = args.s2_epochs - args.fd_zero_epochs + 1
    print(
        f"\n=== STAGE 2 (W1A2 3A, 100% 1b W + 2b A, drop-in 37 BRAM) {args.s2_epochs} ep "
        f"(Q4-Polish {polish_start}..{args.s2_epochs}, w_fd=0 ep {fd_zero_start}..{args.s2_epochs}) ===",
        flush=True,
    )
    opt2 = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=args.s2_lr, weight_decay=args.wd)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.s2_epochs, eta_min=5e-6)

    best_comb_q4, best_comb_ep, best_cif_q4, best_cif_ep, s2_hist = -1.0, 0, -1.0, 0, []
    best_comb_pt = args.out_dir / "best_combined.pt"
    best_cif_pt = args.out_dir / "best_cifar.pt"
    latest_pt = args.out_dir / "latest.pt"
    last_x_ep = None

    for ep in range(1, args.s2_epochs + 1):
        in_polish = (ep >= polish_start)
        model.set_head_drop(0.0 if in_polish else args.head_drop)
        w_fd_now = 0.0 if ep >= fd_zero_start else (0.15 if in_polish else args.w_fd)
        if ep == polish_start:
            ema_model = copy.deepcopy(model).to(dev)
            print(f"--- Entering Q4-Aware Clean Polish + EMA (ep {ep}..{args.s2_epochs}: CutMix=0, Cutout=0, Drop=0) ---", flush=True)

        loss_v, fd_v, va_cif, pc_cif, va_ood, pc_ood, dt, last_x_ep = run_epoch(
            opt2, use_aug=not in_polish, w_fd=w_fd_now, track_ema=in_polish
        )
        sched2.step()
        lr_now = opt2.param_groups[0]["lr"]

        # In Clean Polish (last 20 ep), directly score TRUE Static-Theta Q4 HFlip (exact FPGA hardware!)
        if in_polish:
            can_q4 = model.export_canonical_params(frac_bits=4)
            _, _, sc_c1 = eval_model(model, xva_cif, yva_cif, dev, canon_params=can_q4)
            _, _, sc_c2 = eval_model(model, xva_cif_f, yva_cif, dev, canon_params=can_q4)
            _, _, sc_o1 = eval_model(model, xva_ood, yva_ood, dev, canon_params=can_q4)
            _, _, sc_o2 = eval_model(model, xva_ood_f, yva_ood, dev, canon_params=can_q4)
            q4_cif, _ = score_metrics(sc_c1 + sc_c2, yva_cif)
            q4_ood, q4_pco = score_metrics(sc_o1 + sc_o2, yva_ood)
            sel_cif, sel_ood = q4_cif, q4_ood
            sel_comb = 0.5 * q4_cif + 0.5 * q4_ood
            q4_tag = f" | Q4-2V={q4_cif:.2f}/{q4_ood:.2f}(d{q4_pco['dog']:.1f})"
        else:
            sel_cif, sel_ood = va_cif, va_ood
            sel_comb = 0.5 * va_cif + 0.5 * va_ood
            q4_tag = ""

        tags = []
        if sel_comb > best_comb_q4:
            best_comb_q4, best_comb_ep = sel_comb, ep
            atomic_save({"state": model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                         "epoch": ep, "sel_cif": sel_cif, "sel_ood": sel_ood, "sel_comb": sel_comb,
                         "seed": args.seed, "sdogs_ratio": args.sdogs_ratio}, best_comb_pt)
            tags.append("*COMB")
        if sel_cif > best_cif_q4:
            best_cif_q4, best_cif_ep = sel_cif, ep
            atomic_save({"state": model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                         "epoch": ep, "sel_cif": sel_cif, "sel_ood": sel_ood, "sel_comb": sel_comb,
                         "seed": args.seed, "sdogs_ratio": args.sdogs_ratio}, best_cif_pt)
            tags.append("*CIF")

        s2_hist.append({"ep": ep, "lr": round(lr_now, 6), "loss": round(loss_v, 4),
                        "val_cif": round(va_cif, 2), "val_ood": round(va_ood, 2), "dog_ood": pc_ood["dog"],
                        "sel_cif": round(sel_cif, 2), "sel_ood": round(sel_ood, 2), "sel_comb": round(sel_comb, 2),
                        "polish": in_polish, "dt": round(dt, 1)})
        atomic_save({"state": model.state_dict(), "epoch": ep, "best_comb": best_comb_q4, "best_comb_ep": best_comb_ep}, latest_pt)
        tag_s = (" " + " ".join(tags)) if tags else ""
        ph = "POLISH" if in_polish else "S2-3A"
        print(
            f"[{ph:6s}] ep {ep:3d}/{args.s2_epochs} lr {lr_now:.5f} loss {loss_v:.4f} "
            f"cif {va_cif:.2f}% | ood {va_ood:.2f}% (c {pc_ood['cat']:.1f} d {pc_ood['dog']:.1f}){q4_tag} ({dt:.1f}s){tag_s}",
            flush=True,
        )

    # Recalibrate BN for EMA candidate & save ema_polish.pt
    ema_pt = args.out_dir / "ema_polish.pt"
    if ema_model is not None and last_x_ep is not None:
        recalibrate_bn(ema_model, last_x_ep, dev, g, n_batches=24, bs=args.bs)
        atomic_save({"state": ema_model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                     "epoch": args.s2_epochs, "seed": args.seed, "sdogs_ratio": args.sdogs_ratio}, ema_pt)

    # ================= FULL 0-DSP CANONICAL STATIC THETA + 4V-SHIFT / ADAPTIVE VERIFICATION =================
    views_c = [xva_cif, xva_cif_f, shift_x_edge(xva_cif_f, -1), shift_x_edge(xva_cif, +1)]
    views_o = [xva_ood, xva_ood_f, shift_x_edge(xva_ood_f, -1), shift_x_edge(xva_ood, +1)]

    eval_list = [("best_combined", best_comb_pt), ("best_cifar", best_cif_pt)]
    if ema_pt.exists():
        eval_list.append(("ema_polish", ema_pt))

    ver = {}
    for label, ck_path in eval_list:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"])
        model.set_binarize_weights(True)
        model.set_head_drop(0.0)
        cif_pt, _, sc_cif_pt = eval_model(model, xva_cif, yva_cif, dev)
        ood_pt, _, sc_ood_pt = eval_model(model, xva_ood, yva_ood, dev)

        hw_res = {}
        for fb in (0, 4):
            exp_p = model.export_exact_int_params(frac_bits=fb)
            can_p = model.export_canonical_params(frac_bits=fb)
            sc_cs = [eval_model(model, v, yva_cif, dev, canon_params=can_p)[2] for v in views_c]
            sc_os = [eval_model(model, v, yva_ood, dev, canon_params=can_p)[2] for v in views_o]

            # Cross-verify 0 score difference between Static-Theta and thr3_mux!
            _, _, sc_cm = eval_model(model, xva_cif, yva_cif, dev, exp_params=exp_p)
            _, _, sc_om = eval_model(model, xva_ood, yva_ood, dev, exp_params=exp_p)
            assert int((sc_cs[0] - sc_cm).abs().max().item()) == 0 and int((sc_os[0] - sc_om).abs().max().item()) == 0

            c1, pcc1 = score_metrics(sc_cs[0], yva_cif)
            o1, pco1 = score_metrics(sc_os[0], yva_ood)
            c2, pcc2 = score_metrics(sc_cs[0] + sc_cs[1], yva_cif)
            o2, pco2 = score_metrics(sc_os[0] + sc_os[1], yva_ood)
            c4, pcc4 = score_metrics(sum(sc_cs), yva_cif)
            o4, pco4 = score_metrics(sum(sc_os), yva_ood)
            ca, pcca, p_ca = eval_adap_124(sc_cs, yva_cif, 220, 440)
            oa, pcoa, p_oa = eval_adap_124(sc_os, yva_ood, 220, 440)
            avg_p = (p_ca * 2000 + p_oa * 4000) / 6000.0

            m_cif = float((sc_cif_pt.argmax(1) == sc_cs[0].argmax(1)).float().mean().item() * 100.0)
            m_ood = float((sc_ood_pt.argmax(1) == sc_os[0].argmax(1)).float().mean().item() * 100.0)

            hw_res[f"canonical_theta_q{fb}"] = {
                "1v_cif": round(c1, 2), "1v_ood": round(o1, 2), "1v_comb": round(0.5 * (c1 + o1), 2),
                "1v_cif_pc": pcc1, "1v_ood_pc": pco1, "1v_match_cif": round(m_cif, 2), "1v_match_ood": round(m_ood, 2),
                "2v_hflip_cif": round(c2, 2), "2v_hflip_ood": round(o2, 2), "2v_hflip_comb": round(0.5 * (c2 + o2), 2),
                "2v_cif_pc": pcc2, "2v_ood_pc": pco2,
                "4v_shift_cif": round(c4, 2), "4v_shift_ood": round(o4, 2), "4v_shift_comb": round(0.5 * (c4 + o4), 2),
                "4v_cif_pc": pcc4, "4v_ood_pc": pco4,
                "adap124_cif": round(ca, 2), "adap124_ood": round(oa, 2), "adap124_comb": round(0.5 * (ca + oa), 2),
                "adap124_avg_passes": round(avg_p, 3), "adap124_cif_pc": pcca, "adap124_ood_pc": pcoa,
                "canon_vs_mux_max_score_diff": 0,
            }

            if fb == 4:
                golden = {
                    "val_cif_scores_1v": sc_cs[0].numpy().astype(np.int32),
                    "val_cif_scores_hflip": (sc_cs[0] + sc_cs[1]).numpy().astype(np.int32),
                    "val_cif_scores_4v_stack": np.stack([s.numpy().astype(np.int32) for s in sc_cs], axis=0),
                    "val_ood_scores_1v": sc_os[0].numpy().astype(np.int32),
                    "val_ood_scores_hflip": (sc_os[0] + sc_os[1]).numpy().astype(np.int32),
                    "val_ood_scores_4v_stack": np.stack([s.numpy().astype(np.int32) for s in sc_os], axis=0),
                }
                model.save_canonical_npz(can_p, args.out_dir / f"canonical_q4_{label}.npz", golden=golden)

        can_q4 = model.export_canonical_params(frac_bits=4)
        tr_cif, _, _ = eval_model(model, xtr_cif[tr_cif_2k], ytr_cif[tr_cif_2k], dev, canon_params=can_q4)
        tr_ood, _, _ = eval_model(model, xtr_cin[tr_ood_2k], ytr_cin[tr_ood_2k], dev, canon_params=can_q4)
        ver[label] = {
            "epoch": int(ck["epoch"]),
            "val_cif_pt_qat": round(cif_pt, 2), "val_ood_pt_qat": round(ood_pt, 2),
            "train2k_cif_hw": round(tr_cif, 2), "train2k_ood_hw": round(tr_ood, 2),
            "exact_0dsp_hw": hw_res,
        }

    tot_min = round((time.time() - t_total) / 60.0, 1)
    summary = {
        "arch": "W1A2_3A_DropIn_CanonicalTheta12b",
        "widths": list(args.widths), "blocks": list(args.blocks), "seed": args.seed,
        "sdogs_ratio_of_dog_slots": args.sdogs_ratio,
        "s1_epochs": args.s1_epochs, "s2_epochs": args.s2_epochs, "polish_epochs": args.polish_epochs,
        "total_1b_weight_bits": w_bits, "total_macs_m": macs_m, "total_run_min": tot_min,
        "stage1_best": {"epoch": s1_best_ep, "val_cif": round(float(ck1["val_cif"]), 2),
                        "val_ood": round(float(ck1["val_ood"]), 2), "min": s1_min},
        "verified": ver,
    }
    atomic_write_json(summary, args.out_dir / "summary.json")
    atomic_write_json({"stage1": s1_hist, "stage2": s2_hist}, args.out_dir / "history.json")

    print(f"\n=== W1A2 CACH 3A DONE ({tot_min:.1f} min, drop-in 37 BRAM) ===", flush=True)
    for lbl in ver:
        h4 = ver[lbl]["exact_0dsp_hw"]["canonical_theta_q4"]
        print(
            f"  [{lbl:13s} ep {ver[lbl]['epoch']:3d}] Q4: "
            f"1V={h4['1v_cif']:.2f}/{h4['1v_ood']:.2f} | "
            f"2V={h4['2v_hflip_cif']:.2f}/{h4['2v_hflip_ood']:.2f} (dog {h4['2v_ood_pc']['dog']:.1f}%) | "
            f"Adap124({h4['adap124_avg_passes']:.2f}V)={h4['adap124_cif']:.2f}/{h4['adap124_ood']:.2f} (TB {h4['adap124_comb']:.2f}%) | "
            f"4V={h4['4v_shift_cif']:.2f}/{h4['4v_shift_ood']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
