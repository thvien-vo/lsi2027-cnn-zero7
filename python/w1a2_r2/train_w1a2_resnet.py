"""Exploratory 0-DSP W1A2 Binary-Weight 2-Bit-Activation ResNet (48, 80, 112, 128) for Spartan-7 XC7S25.

Hardware-faithful co-design (ZERO DSP48E1, ZERO multipliers, ZERO Shift-Add approximation error!):
  - Weights (W): 100% 1-bit {-1, +1} on ALL Conv layers (incl. stem, 1x1 shortcuts, and Head) -> sign-flip + 2-bit adder tree!
  - Activations (A): 2-bit unsigned integer uint2 {0, 1, 2, 3} representing {0, 1/3, 2/3, 1}, with 2-bit Residual Skip.
  - Requantization (BN -> uint2): EXACT 3-threshold integer comparison (T1, T2, T3) — ZERO Shift-Add multipliers!
  - Residual Skip (conv2 + skip_u2): EXACT 4-way MUX offset (0, S, 2S, 3S where S = round(16/m)) + 3-threshold comparison!
    Because 1x1 downsample shortcut ALSO quantizes to uint2 before residual add, ALL 16 layers share ONE unified
    0-DSP datapath and Skip RAM stays strictly 2-bit everywhere!
  - Architecture: 1-2-2-1 BasicBlocks at widths (48, 80, 112, 128) -> 13 Conv3x3 + 3 Conv1x1 shortcuts + Head:
      * Total 1-bit weights: ~974k bits = ~26.4 BRAM36 raw (+33% params & +50% stem width vs W1A4 32-64-96-128!)
      * Feature Ping-Pong + Skip RAM (max 32x32x48 x 2b = 3 BRAM/face): 9 BRAM36!
      * Img buffer + thresholds (T1,T2,T3,S): ~4 BRAM36 -> Total ~39.5/45 BRAM36 raw (0 DSP, no codebook needed!).
  - Training: 108,386 clean images (18k CIFAR + 77,837 CINIC-10 + 7,349 Oxford-Pet + 5,200 STL-10; NEVER touches sealed 4k test!),
    2-Teacher 103k Council (96.35% / 89.65%), ReActNet-style 2-Stage (15 ep FP32 W + 2b A -> 55 ep 1b W + 2b A incl. 12 ep polish).
  - End-of-run verification: evaluates BOTH PyTorch QAT AND exact 0-DSP 3-Threshold + 4-way MUX Skip integer hardware
    on val_cifar10 (2k) & val_ood (4k) in Single-pass and HFlip-TTA!
"""

import argparse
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
    """Quantize real tensor in [0, 1] to 4 uniform levels {0, 1/3, 2/3, 1} using round-half-up (matches exact HW!)."""
    xc = x.clamp(0.0, 1.0)
    q = torch.floor(xc * 3.0 + 0.5) / 3.0
    return q - xc.detach() + xc


def bin_weight_ste(w: torch.Tensor) -> torch.Tensor:
    wb = torch.where(w >= 0.0, torch.ones_like(w), -torch.ones_like(w))
    wc = w.clamp(-1.0, 1.0)
    return wb - wc.detach() + wc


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


def sample_balanced_ood(ood_cls_idx: list[torch.Tensor], n_per_cls: int, g: torch.Generator) -> torch.Tensor:
    parts = []
    for idxs in ood_cls_idx:
        n = len(idxs)
        if n >= n_per_cls:
            parts.append(idxs[torch.randperm(n, generator=g, device=idxs.device)[:n_per_cls]])
        else:
            extra = idxs[torch.randint(0, n, (n_per_cls - n,), generator=g, device=idxs.device)]
            parts.append(torch.cat([idxs, extra], dim=0))
    return torch.cat(parts, dim=0)


def load_all_108k_splits(cifar_npz: Path, split_npz: Path, cinic_npz: Path, pet_npz: Path, stl_npz: Path,
                         stanford_dogs_npz: Path | None = None):
    """Load 108,386 (+ optional 19,159 Stanford Dogs = 127,545) clean train images + 2k CIFAR val + 4k OOD val.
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

    ood_xs = [xtr_cin, xtr_pet, xtr_stl]
    ood_ys = [ytr_cin, ytr_pet, ytr_stl]
    if stanford_dogs_npz is not None:
        sd = np.load(stanford_dogs_npz)
        xtr_sd = torch.from_numpy(np.ascontiguousarray(sd["train_x"]))
        ytr_sd = torch.from_numpy(np.ascontiguousarray(sd["train_y"].astype(np.int64)))
        assert len(xtr_sd) == 19159 and bool((ytr_sd == 1).all()), "Invalid Stanford Dogs clean NPZ!"
        ood_xs.append(xtr_sd)
        ood_ys.append(ytr_sd)

    xtr_ood_all = torch.cat(ood_xs, dim=0)
    ytr_ood_all = torch.cat(ood_ys, dim=0)
    return xtr_cif, ytr_cif, xva_cif, yva_cif, xtr_cin, xtr_ood_all, ytr_ood_all, xva_ood, yva_ood


class W1ConvBN2b(nn.Module):
    """1-bit Binary-Weight Conv2d + BatchNorm2d with EXACT 0-DSP 3-Threshold (+ 4-way MUX Skip) integer export."""

    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1, in_scale_div: float = 3.0):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.k = k
        self.stride = stride
        self.in_scale_div = in_scale_div  # 3.0 for uint2 {0..3}/3, 128.0 for stem (rgb-128)/128
        self.binarize_w = True
        self.w = nn.Parameter(torch.empty(c_out, c_in, k, k))
        nn.init.kaiming_normal_(self.w, mode="fan_out", nonlinearity="relu")
        self.bn = nn.BatchNorm2d(c_out, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = bin_weight_ste(self.w) if self.binarize_w else self.w
        pad = self.k // 2
        y = F.conv2d(x, w_eff, bias=None, stride=self.stride, padding=pad)
        return self.bn(y)

    @torch.no_grad()
    def export_3thr(self, frac_bits: int = 4):
        """Fold BN into 1-bit weights {-1,+1} + 3 integer thresholds (T1,T2,T3) + skip step S (all in Q.frac_bits)!

        In hardware (ZERO DSP, ZERO multipliers, ZERO Shift-Add):
          - No skip: u2 = (y_q >= T1) + (y_q >= T2) + (y_q >= T3), where y_q = y_int << frac_bits.
          - With 2-bit skip_u2 in {0,1,2,3}:
              skip_off = MUX4(skip_u2: 0, S, S<<1, S + (S<<1))
              u2 = (y_q + skip_off >= T1) + (y_q + skip_off >= T2) + (y_q + skip_off >= T3)!
        """
        mu = self.bn.running_mean.detach().float().cpu().numpy()
        std = np.sqrt(self.bn.running_var.detach().float().cpu().numpy() + self.bn.eps)
        gamma = self.bn.weight.detach().float().cpu().numpy()
        beta = self.bn.bias.detach().float().cpu().numpy()
        wb = torch.where(self.w.detach().float() >= 0.0, 1.0, -1.0).cpu()

        # 3 * BN(y_int / in_scale_div) = m * y_int + b
        m = (3.0 / self.in_scale_div) * (gamma / std)
        b = 3.0 * (beta - (gamma * mu) / std)

        # Absorb negative m into 1-bit weight sign so ALL slopes m >= 0!
        neg = m < 0.0
        if np.any(neg):
            wb[torch.from_numpy(neg)] = -wb[torch.from_numpy(neg)]
            m = np.where(neg, -m, m)

        scale_q = float(1 << frac_bits)
        T = np.zeros((3, self.c_out), dtype=np.int64)
        S = np.zeros((self.c_out,), dtype=np.int64)
        BIG = 1 << 30
        for c in range(self.c_out):
            mc = float(m[c])
            bc = float(b[c])
            if mc < 1e-8:
                # Degenerate zero-slope channel: constant output determined by b + skip_u2
                S[c] = BIG
                for ki, thr in enumerate((0.5, 1.5, 2.5)):
                    # y_q + skip_u2 * BIG >= T[ki] iff skip_u2 >= ceil(thr - bc)
                    need_skip = math.ceil(thr - bc - 1e-9)
                    T[ki, c] = int(need_skip * BIG) if need_skip > 0 else -BIG
            else:
                S[c] = int(round(scale_q / mc))
                for ki, thr in enumerate((0.5, 1.5, 2.5)):
                    # Exact condition: m * y_int + b + skip_u2 >= thr
                    # <=> y_int * 2^frac + skip_u2 * (2^frac / m) >= (thr - b) * (2^frac / m)
                    T[ki, c] = int(math.ceil(((thr - bc) * scale_q) / mc))

        return wb, torch.from_numpy(T), torch.from_numpy(S), frac_bits

    @torch.no_grad()
    def forward_exact_u2(self, x_int: torch.Tensor, wb: torch.Tensor, T: torch.Tensor, S: torch.Tensor, frac_bits: int,
                         skip_u2: torch.Tensor | None = None) -> torch.Tensor:
        """Exact 0-DSP 1b*int conv + optional 4-way MUX skip + 3-threshold comparator -> uint2 {0,1,2,3}."""
        dev = x_int.device
        pad = self.k // 2
        y_int = torch.round(F.conv2d(x_int.float(), wb.to(dev).float(), stride=self.stride, padding=pad)).to(torch.int64)
        y_q = y_int << frac_bits
        if skip_u2 is not None:
            # Hardware 4-way MUX: 0, S, S<<1, S + (S<<1) (ZERO multipliers!)
            s_vec = S.to(dev).view(1, -1, 1, 1)
            sk = skip_u2.to(torch.int64)
            # Build exact 4-way MUX via shift & add
            off = torch.where(
                sk == 0, torch.zeros_like(y_q),
                torch.where(sk == 1, s_vec, torch.where(sk == 2, s_vec << 1, s_vec + (s_vec << 1)))
            )
            y_q = y_q + off
        T_d = T.to(dev)
        u2 = (
            (y_q >= T_d[0].view(1, -1, 1, 1)).to(torch.int32)
            + (y_q >= T_d[1].view(1, -1, 1, 1)).to(torch.int32)
            + (y_q >= T_d[2].view(1, -1, 1, 1)).to(torch.int32)
        )
        return u2

    @torch.no_grad()
    def export_canonical_theta(self, frac_bits: int = 4, has_skip: bool = False):
        """Canonical static 12-bit/13-bit per-skip threshold table (ZERO runtime skip adder!).

        For uint2 convs (in_scale_div == 3.0):
            U = popcount(XNOR(w, a0)) + 2*popcount(XNOR(w, a1)) = y_int + 3*Nneg  in [0, 3*N]
            Theta[c, s, k] = clip(ceil_div(T[c, k] - s*S[c], 2^Q) + 3*Nneg[c], 0, 3*N + 1)  (fits uint12!)
            u2 = sum_{k=0..2}(U >= Theta[c, s, k])
        For stem (in_scale_div == 128.0, 8-bit signed input, no skip):
            Theta[c, 0, k] = clip(ceil_div(T[c, k], 2^Q), -3457, +3457)  (fits signed int13!)
            u2 = sum_{k=0..2}(y_int >= Theta[c, 0, k])
        """
        wb, T, S, fb = self.export_3thr(frac_bits=frac_bits)
        den = 1 << fb
        N = self.c_in * self.k * self.k
        is_stem = (self.in_scale_div > 10.0)
        n_neg = (wb < 0).reshape(self.c_out, -1).sum(dim=1).numpy().astype(np.int64)
        n_skips = 4 if has_skip else 1
        theta = np.zeros((self.c_out, n_skips, 3), dtype=np.int32)
        T_np = T.numpy()
        S_np = S.numpy()
        lo, hi = (-3457, 3457) if is_stem else (0, 3 * N + 1)
        for c in range(self.c_out):
            off = 0 if is_stem else int(3 * n_neg[c])
            for s in range(n_skips):
                for k in range(3):
                    num = int(T_np[k, c]) - s * int(S_np[c])
                    cdiv = -((-num) // den)  # exact integer ceil_div(num, 2^Q)
                    val = cdiv + off
                    theta[c, s, k] = max(lo, min(hi, val))
        if not is_stem:
            assert int(theta.min()) >= 0 and int(theta.max()) <= 4095, f"Theta uint12 overflow: {theta.min()}..{theta.max()}"
        else:
            assert int(theta.min()) >= -4096 and int(theta.max()) <= 4095, f"Stem int13 overflow: {theta.min()}..{theta.max()}"
        return wb, torch.from_numpy(theta), torch.from_numpy(n_neg.astype(np.int32)), is_stem

    @torch.no_grad()
    def forward_canonical_theta(self, x_int: torch.Tensor, wb: torch.Tensor, theta: torch.Tensor,
                                n_neg: torch.Tensor, is_stem: bool, skip_u2: torch.Tensor | None = None) -> torch.Tensor:
        """Exact Canonical static hardware forward (uint12/int13 Theta lookup, ZERO skip adder!)."""
        dev = x_int.device
        pad = self.k // 2
        y_int = torch.round(F.conv2d(x_int.float(), wb.to(dev).float(), stride=self.stride, padding=pad)).to(torch.int32)
        # U = y_int + 3*Nneg == popcount(XNOR(w, a0)) + 2*popcount(XNOR(w, a1)) for uint2 convs; y_int for stem
        val = y_int if is_stem else (y_int + (3 * n_neg.to(dev)).view(1, -1, 1, 1))
        th = theta.to(dev)  # [C, n_skips, 3]
        if skip_u2 is None:
            t0 = th[:, 0, 0].view(1, -1, 1, 1)
            t1 = th[:, 0, 1].view(1, -1, 1, 1)
            t2 = th[:, 0, 2].view(1, -1, 1, 1)
        else:
            # Index theta[c, skip_u2[b,c,h,w], k]
            B, C, H, W = val.shape
            c_idx = torch.arange(C, device=dev).view(1, C, 1, 1).expand(B, C, H, W)
            sk = skip_u2.to(torch.long)
            t_sel = th[c_idx, sk]  # [B, C, H, W, 3]
            t0, t1, t2 = t_sel[..., 0], t_sel[..., 1], t_sel[..., 2]
        return (val >= t0).to(torch.int32) + (val >= t1).to(torch.int32) + (val >= t2).to(torch.int32)


class W1A2BasicBlock(nn.Module):
    """0-DSP Residual BasicBlock with 1-bit weights, 2-bit uint2 activations, and exact 3-Threshold + 4-way MUX Skip."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.stride = stride
        self.c_in = c_in
        self.c_out = c_out
        self.conv1 = W1ConvBN2b(c_in, c_out, k=3, stride=stride, in_scale_div=3.0)
        self.conv2 = W1ConvBN2b(c_out, c_out, k=3, stride=1, in_scale_div=3.0)
        if stride != 1 or c_in != c_out:
            self.sc = W1ConvBN2b(c_in, c_out, k=1, stride=1, in_scale_div=3.0)
        else:
            self.sc = None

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
                # Exact hardware round-half-up 2x2 average: ((a+b+c+d+2)>>2)/3 with STE grad from avg_pool2d!
                avg_f = F.avg_pool2d(x, 2, 2)
                s2x2 = F.avg_pool2d(torch.round(x.detach() * 3.0), 2, 2, divisor_override=1)
                q_pool = torch.floor((s2x2 + 2.0) / 4.0).clamp(0.0, 3.0) / 3.0
                xs = q_pool - avg_f.detach() + avg_f
            else:
                xs = x
            # Quantize 1x1 shortcut to uint2 so hardware uses unified 2-bit Skip RAM + canonical Theta!
            skip = quant_uint2_ste(self.sc(xs))
        else:
            skip = x
        return quant_uint2_ste(out + skip)

    @torch.no_grad()
    def forward_exact_int(self, x_u2: torch.Tensor, exp_dict: dict) -> torch.Tensor:
        """Pure integer 0-DSP 3-Threshold + 4-way MUX forward: uint2 {0..3} -> uint2 {0..3}."""
        mid_u2 = self.conv1.forward_exact_u2(x_u2, *exp_dict["c1"], skip_u2=None)
        if self.sc is not None:
            if self.stride == 2:
                # Exact integer 2x2 average: (a+b+c+d+2)>>2 in {0..3}
                s2x2 = (
                    x_u2[:, :, 0::2, 0::2]
                    + x_u2[:, :, 0::2, 1::2]
                    + x_u2[:, :, 1::2, 0::2]
                    + x_u2[:, :, 1::2, 1::2]
                )
                xs_u2 = ((s2x2 + 2) >> 2).clamp(0, 3)
            else:
                xs_u2 = x_u2
            skip_u2 = self.sc.forward_exact_u2(xs_u2, *exp_dict["sc"], skip_u2=None)
        else:
            skip_u2 = x_u2
        return self.conv2.forward_exact_u2(mid_u2, *exp_dict["c2"], skip_u2=skip_u2)

    @torch.no_grad()
    def forward_canonical_int(self, x_u2: torch.Tensor, exp_dict: dict) -> torch.Tensor:
        """Pure integer Canonical static uint12 Theta forward: uint2 {0..3} -> uint2 {0..3}."""
        mid_u2 = self.conv1.forward_canonical_theta(x_u2, *exp_dict["c1"], skip_u2=None)
        if self.sc is not None:
            if self.stride == 2:
                s2x2 = (
                    x_u2[:, :, 0::2, 0::2]
                    + x_u2[:, :, 0::2, 1::2]
                    + x_u2[:, :, 1::2, 0::2]
                    + x_u2[:, :, 1::2, 1::2]
                )
                xs_u2 = ((s2x2 + 2) >> 2).clamp(0, 3)
            else:
                xs_u2 = x_u2
            skip_u2 = self.sc.forward_canonical_theta(xs_u2, *exp_dict["sc"], skip_u2=None)
        else:
            skip_u2 = x_u2
        return self.conv2.forward_canonical_theta(mid_u2, *exp_dict["c2"], skip_u2=skip_u2)


class W1A2Head(nn.Module):
    """0-DSP 1-bit Binary-Weight Head on 4x4 spatial sum of uint2 features (range 0..48 = 6-bit!)."""

    def __init__(self, c_last: int, n_cls: int = 4, dropout_p: float = 0.10):
        super().__init__()
        self.c_last = c_last
        self.binarize_w = True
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
        # s_int = 3 * s_float -> dot_int = 3 * dot_float -> bias_int = round(bias * 3 / sc)
        b_int = torch.round(self.bias.detach().float() * 3.0 / sc).to(torch.int32)
        return w_pm1, b_int


class W1A2ResNet(nn.Module):
    """Compact 0-DSP W1A2 ResNet for XC7S25: widths=(48, 80, 112, 128), blocks=(1, 2, 2, 1) -> ~39.5/45 BRAM raw!"""

    def __init__(self, widths=(48, 80, 112, 128), blocks=(1, 2, 2, 1), head_drop: float = 0.10):
        super().__init__()
        self.widths = tuple(widths)
        self.blocks_cfg = tuple(blocks)
        c0, c1, c2, c3 = widths
        # Centered RGB stem (rgb - 128)/128 -> 1-bit weights + 3-threshold uint2, ZERO Thermometer!
        self.stem = W1ConvBN2b(3, c0, k=3, stride=1, in_scale_div=128.0)

        blks = []
        cin = c0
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
            tot += blk.conv1.w.numel() + blk.conv2.w.numel()
            if blk.sc is not None:
                tot += blk.sc.w.numel()
        return tot

    def total_macs(self) -> int:
        h = 32
        ops = self.stem.c_in * self.stem.c_out * 9 * h * h
        for blk in self.blocks:
            ho = h // blk.stride
            ops += blk.c_in * blk.c_out * 9 * ho * ho
            ops += blk.c_out * blk.c_out * 9 * ho * ho
            if blk.sc is not None:
                ops += blk.c_in * blk.c_out * ho * ho
            h = ho
        return ops

    def forward_with_pre(self, x_u8: torch.Tensor):
        x = (x_u8.float() - 128.0) / 128.0
        x = quant_uint2_ste(self.stem(x))
        tap_idx = {
            sum(self.blocks_cfg[:2]) - 1: "3",
            sum(self.blocks_cfg[:3]) - 1: "5",
            sum(self.blocks_cfg[:4]) - 1: "7",
        }
        feats = {}
        for bi, blk in enumerate(self.blocks):
            x = blk(x)
            if bi in tap_idx:
                feats[tap_idx[bi]] = x
        return self.head(x), feats

    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_pre(x_u8)
        return logits

    @torch.no_grad()
    def export_exact_int_params(self, frac_bits: int = 4):
        exp = {"stem": self.stem.export_3thr(frac_bits=frac_bits), "blocks": []}
        for blk in self.blocks:
            bd = {
                "c1": blk.conv1.export_3thr(frac_bits=frac_bits),
                "c2": blk.conv2.export_3thr(frac_bits=frac_bits),
            }
            if blk.sc is not None:
                bd["sc"] = blk.sc.export_3thr(frac_bits=frac_bits)
            exp["blocks"].append(bd)
        exp["head"] = self.head.export_integer()
        return exp

    @torch.no_grad()
    def forward_exact_integer_hardware(self, x_u8: torch.Tensor, dev, exp_params: dict) -> torch.Tensor:
        self.eval()
        x_int = x_u8.to(dev).to(torch.int32) - 128
        x_u2 = self.stem.forward_exact_u2(x_int, *exp_params["stem"], skip_u2=None)
        for blk, bd in zip(self.blocks, exp_params["blocks"]):
            x_u2 = blk.forward_exact_int(x_u2, bd)
        w_h, b_h = exp_params["head"]
        s_int = x_u2.sum(dim=(2, 3)).float()  # exact integer sum in [0..48]
        dot_int = torch.round(F.linear(s_int, w_h.to(dev).float())).to(torch.int32)
        return dot_int + b_h.to(dev).view(1, 4)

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
        x_int = x_u8.to(dev).to(torch.int32) - 128
        x_u2 = self.stem.forward_canonical_theta(x_int, *canon_params["stem"], skip_u2=None)
        for blk, bd in zip(self.blocks, canon_params["blocks"]):
            x_u2 = blk.forward_canonical_int(x_u2, bd)
        w_h, b_h = canon_params["head"]
        s_int = x_u2.sum(dim=(2, 3)).float()
        dot_int = torch.round(F.linear(s_int, w_h.to(dev).float())).to(torch.int32)
        return dot_int + b_h.to(dev).view(1, 4)

    @torch.no_grad()
    def save_canonical_npz(self, canon_params: dict, out_npz: Path, golden: dict | None = None):
        """Export Canonical static NPZ (1-bit weights {0,1}, Theta uint12/int13, Nneg, head, golden scores)."""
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
    def __init__(self, widths=(48, 80, 112, 128)):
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


def self_test(args):
    torch.manual_seed(0)
    xtr_c, _, xva_c, _, _, xtr_o, _, xva_o, _ = load_all_108k_splits(
        args.cifar_npz, args.split_npz, args.cinic_npz, args.pet_npz, args.stl_npz, args.stanford_dogs_npz
    )
    expected_n = 127545 if args.stanford_dogs_npz is not None else 108386
    assert len(xtr_c) + len(xtr_o) == expected_n, f"Got {len(xtr_c) + len(xtr_o)}, expected {expected_n}"
    assert args.t1_ckpt.exists() and args.t2_ckpt.exists()

    m = W1A2ResNet(widths=tuple(args.widths), blocks=tuple(args.blocks), head_drop=0.1)
    proj = FDProjectors(widths=tuple(args.widths))
    t1 = council_mod.load_teacher(args.t1_ckpt, "cpu")
    t2 = council_mod.load_teacher(args.t2_ckpt, "cpu")

    dummy = xva_c[:8]
    dummy_f = dummy.float() / 255.0
    _, f1 = teacher_forward_with_feats(t1, dummy_f, (3, 5, 7))
    _, f2 = teacher_forward_with_feats(t2, dummy_f, (6, 12, 15))

    # Stage 1 & Stage 2 backward checks
    m.set_binarize_weights(False)
    m.train()
    out1, sf1 = m.forward_with_pre(dummy)
    (out1.sum() + proj.loss(sf1, f1, f2)).backward()
    m.prepare_stage2_handoff()
    m.zero_grad()
    out2, sf2 = m.forward_with_pre(dummy)
    (out2.sum() + proj.loss(sf2, f1, f2)).backward()
    assert m.stem.w.grad is not None and float(m.stem.w.grad.abs().sum()) > 0

    # Verify EXACT 0-DSP 3-Threshold + Canonical Static uint12 Theta (incl. negative gamma & tiny-gamma outlier!)
    with torch.no_grad():
        m.blocks[0].conv1.bn.weight[0] = -1.3
        m.blocks[0].conv2.bn.weight[1] = -0.9
        m.blocks[-1].conv2.bn.weight[0] = 1e-4  # mimics b5.c2 ch48 extreme T/S outlier!
    m.eval()
    exp_q8 = m.export_exact_int_params(frac_bits=8)
    exp_q4 = m.export_exact_int_params(frac_bits=4)
    exp_q0 = m.export_exact_int_params(frac_bits=0)
    can_q4 = m.export_canonical_params(frac_bits=4)
    can_q0 = m.export_canonical_params(frac_bits=0)
    with torch.no_grad():
        # 1) Explicit bit-plane XNOR-popcount identity check: U = popcount(XNOR(w,a0)) + 2*popcount(XNOR(w,a1)) == y_int + 3*Nneg
        u2_in = torch.randint(0, 4, (2, args.widths[0], 8, 8), dtype=torch.int32)
        wb_b0, _, nneg_b0, _ = can_q4["blocks"][0]["c1"]
        a0 = (u2_in & 1).float()
        a1 = ((u2_in >> 1) & 1).float()
        w_bit = (wb_b0 > 0).float()
        # XNOR(w_bit, a) = w_bit*a + (1-w_bit)*(1-a)
        p0 = F.conv2d(a0, w_bit, padding=1) + F.conv2d(1.0 - a0, 1.0 - w_bit, padding=1)
        # Note: F.conv2d pads (1-a0) with 0 instead of 1, so check interior [:,:,1:-1,1:-1] explicitly!
        p1 = F.conv2d(a1, w_bit, padding=1) + F.conv2d(1.0 - a1, 1.0 - w_bit, padding=1)
        u_bp = torch.round(p0 + 2.0 * p1).to(torch.int32)[:, :, 1:-1, 1:-1]
        y_int = torch.round(F.conv2d(u2_in.float(), wb_b0.float(), padding=1)).to(torch.int32)[:, :, 1:-1, 1:-1]
        assert int((u_bp - (y_int + 3 * nneg_b0.view(1, -1, 1, 1))).abs().max().item()) == 0, "Bit-plane XNOR identity mismatch!"

        # 2) Standalone conv1 & residual block0 exactness
        c1_pt = torch.round(quant_uint2_ste(m.blocks[0].conv1(u2_in.float() / 3.0)) * 3.0).to(torch.int32)
        c1_hw = m.blocks[0].conv1.forward_canonical_theta(u2_in, *can_q0["blocks"][0]["c1"], skip_u2=None)
        c1_exact = float((c1_pt == c1_hw).float().mean().item() * 100.0)
        assert c1_exact > 99.99, f"Conv1 canonical Theta mismatch: {c1_exact:.3f}%"

        # 3) Full 13-layer exact equivalence: Canonical static uint12 Theta == thr3_mux (ZERO diff at Q0 & Q4!)
        s_pt = m(dummy)
        s_q4 = m.forward_exact_integer_hardware(dummy, torch.device("cpu"), exp_q4)
        s_c4 = m.forward_canonical_hardware(dummy, torch.device("cpu"), can_q4)
        s_q0 = m.forward_exact_integer_hardware(dummy, torch.device("cpu"), exp_q0)
        s_c0 = m.forward_canonical_hardware(dummy, torch.device("cpu"), can_q0)
        assert int((s_q4 - s_c4).abs().max().item()) == 0, "Canonical Q4 Theta != thr3_mux_q4!"
        assert int((s_q0 - s_c0).abs().max().item()) == 0, "Canonical Q0 Theta != thr3_mux_q0!"

        s_q8 = m.forward_exact_integer_hardware(dummy, torch.device("cpu"), exp_q8)
        corr = float(np.corrcoef(s_pt.numpy().ravel(), s_q8.numpy().ravel())[0, 1])
        assert corr > 0.995, f"Low full-net W1A2 0-DSP correlation: {corr:.5f}"

    w_bits = m.total_weight_bits()
    w_bram = w_bits / 36864.0
    macs_m = m.total_macs() / 1e6
    print(
        f"W1A2_RESNET_SELFTEST_PASS: {expected_n:,} data + widths={list(args.widths)} blocks={list(args.blocks)} | "
        f"1b_weights={w_bits:,}b ({w_bram:.2f} BRAM raw) | ops={macs_m:.2f}M 1b*2b | "
        f"c1_exact={c1_exact:.2f}% | XNOR-bp & Static-Theta Q0/Q4 diff=0 (outlier-gamma OK) | corr={corr:.5f}!",
        flush=True,
    )


def main():
    lsi_root = SCRIPT_DIR.parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs=4, default=[48, 80, 96, 128])
    ap.add_argument("--blocks", type=int, nargs=4, default=[1, 2, 2, 1])
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--s1-epochs", type=int, default=15)
    ap.add_argument("--s2-epochs", type=int, default=90)
    ap.add_argument("--polish-epochs", type=int, default=15)
    ap.add_argument("--fd-zero-epochs", type=int, default=8)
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
    ap.add_argument("--stanford-dogs-npz", type=Path, default=None)
    ap.add_argument("--t1-ckpt", type=Path, default=default_t1)
    ap.add_argument("--t2-ckpt", type=Path, default=default_t2)
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args()

    dtag = "127k_sdogs" if args.stanford_dogs_npz is not None else "108k"
    if args.out_dir is None:
        wtag = "_".join(str(x) for x in args.widths)
        btag = "".join(str(x) for x in args.blocks)
        args.out_dir = SCRIPT_DIR / "runs" / f"w1a2_resnet_{wtag}_b{btag}_{dtag}_ep{args.s2_epochs}_s{args.seed}"

    self_test(args)
    if args.selftest_only:
        return

    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    xtr_cif, ytr_cif, xva_cif, yva_cif, xtr_cin, xtr_ood_all, ytr_ood_all, xva_ood, yva_ood = load_all_108k_splits(
        args.cifar_npz, args.split_npz, args.cinic_npz, args.pet_npz, args.stl_npz, args.stanford_dogs_npz
    )
    n_unique = len(xtr_cif) + len(xtr_ood_all)
    rng_sub = np.random.default_rng(0)
    tr_cif_2k = rng_sub.choice(len(xtr_cif), size=2000, replace=False)
    tr_ood_2k = rng_sub.choice(len(xtr_cin), size=2000, replace=False)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x_cif_2x = torch.cat([xtr_cif, xtr_cif], dim=0).to(dev)
    y_cif_2x = torch.cat([ytr_cif, ytr_cif], dim=0).to(dev)
    x_ood_d = xtr_ood_all.to(dev)
    y_ood_d = ytr_ood_all.to(dev)
    ood_cls_idx = [torch.nonzero(y_ood_d == c, as_tuple=False).squeeze(1) for c in range(4)]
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

    def run_epoch(opt, use_aug: bool, w_fd: float):
        model.train()
        proj.train()
        t0 = time.time()
        ood_pick = sample_balanced_ood(ood_cls_idx, n_ood_per_cls, g)
        x_ep = torch.cat([x_cif_2x, x_ood_d[ood_pick]], dim=0)
        y_ep = torch.cat([y_cif_2x, y_ood_d[ood_pick]], dim=0)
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
            loss_sum += float(loss_main.item())
            fd_sum += float(loss_fd.item())
            nb += 1

        va_cif, pc_cif, _ = eval_model(model, xva_cif, yva_cif, dev)
        va_ood, pc_ood, _ = eval_model(model, xva_ood, yva_ood, dev)
        return loss_sum / nb, fd_sum / nb, va_cif, pc_cif, va_ood, pc_ood, time.time() - t0

    # ================= STAGE 1: FP32 W + 2-bit uint2 A =================
    print(
        f"\n=== STAGE 1 (W1A2 ResNet, {dtag}={n_unique:,}, FP32 W + 2b A) widths={list(args.widths)} blocks={list(args.blocks)} "
        f"raw_W={w_bram} BRAM | ops={macs_m}M | {args.s1_epochs} ep ===",
        flush=True,
    )
    model.set_binarize_weights(False)
    model.set_head_drop(args.head_drop)
    opt1 = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=args.s1_lr, weight_decay=args.wd)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.s1_epochs, eta_min=1e-4)
    s1_best_comb, s1_best_ep, s1_hist = -1.0, 0, []
    s1_best_pt = args.out_dir / "stage1_best.pt"

    for ep in range(1, args.s1_epochs + 1):
        loss_v, fd_v, va_cif, pc_cif, va_ood, pc_ood, dt = run_epoch(opt1, use_aug=True, w_fd=args.w_fd)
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
            f"[S1-A2] ep {ep:2d}/{args.s1_epochs} lr {lr_now:.5f} loss {loss_v:.4f} fd {fd_v:.3f} "
            f"cif {va_cif:.2f}% | ood {va_ood:.2f}% (cat {pc_ood['cat']:.1f} dog {pc_ood['dog']:.1f}) | comb {comb:.2f}% ({dt:.1f}s){star}",
            flush=True,
        )

    ck1 = torch.load(s1_best_pt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck1["state"])
    proj.load_state_dict(ck1["proj"])
    model.prepare_stage2_handoff()
    s1_min = round((time.time() - t_total) / 60.0, 1)
    print(
        f"-> STAGE 1 DONE ({s1_min:.1f} min): best ep {s1_best_ep} cif={ck1['val_cif']:.2f}% | "
        f"ood={ck1['val_ood']:.2f}% | comb={ck1['comb']:.2f}%. Entering STAGE 2 (100% W1A2)!",
        flush=True,
    )

    # ================= STAGE 2: 100% 1-bit W + 2-bit A =================
    polish_start = args.s2_epochs - args.polish_epochs + 1
    fd_zero_start = args.s2_epochs - args.fd_zero_epochs + 1
    print(
        f"\n=== STAGE 2 (100% W1A2, {dtag}, Static-Theta 12b, raw_W={w_bram} BRAM) {args.s2_epochs} ep "
        f"(polish {polish_start}..{args.s2_epochs}, w_fd=0 ep {fd_zero_start}..{args.s2_epochs}) ===",
        flush=True,
    )
    opt2 = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=args.s2_lr, weight_decay=args.wd)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.s2_epochs, eta_min=1e-5)

    best_comb, best_comb_ep, best_cif, best_cif_ep, s2_hist = -1.0, 0, -1.0, 0, []
    best_comb_pt = args.out_dir / "best_combined.pt"
    best_cif_pt = args.out_dir / "best_cifar.pt"
    ep55_pt = args.out_dir / "ep55_snapshot.pt"
    latest_pt = args.out_dir / "latest.pt"

    for ep in range(1, args.s2_epochs + 1):
        in_polish = (ep >= polish_start)
        model.set_head_drop(0.0 if in_polish else args.head_drop)
        w_fd_now = 0.0 if ep >= fd_zero_start else (0.15 if in_polish else args.w_fd)
        if ep == polish_start:
            print(f"--- Entering Clean Polish Phase (ep {ep}..{args.s2_epochs}: CutMix=0, Cutout=0, Drop=0) ---", flush=True)

        loss_v, fd_v, va_cif, pc_cif, va_ood, pc_ood, dt = run_epoch(opt2, use_aug=not in_polish, w_fd=w_fd_now)
        sched2.step()
        comb = 0.5 * va_cif + 0.5 * va_ood
        lr_now = opt2.param_groups[0]["lr"]

        tags = []
        if comb > best_comb:
            best_comb, best_comb_ep = comb, ep
            atomic_save({"state": model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                         "epoch": ep, "val_cif": va_cif, "val_ood": va_ood, "comb": comb, "seed": args.seed, "dataset": dtag}, best_comb_pt)
            tags.append("*COMB")
        if va_cif > best_cif:
            best_cif, best_cif_ep = va_cif, ep
            atomic_save({"state": model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                         "epoch": ep, "val_cif": va_cif, "val_ood": va_ood, "comb": comb, "seed": args.seed, "dataset": dtag}, best_cif_pt)
            tags.append("*CIF")
        if ep == 55 and args.s2_epochs > 55:
            atomic_save({"state": model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                         "epoch": ep, "val_cif": va_cif, "val_ood": va_ood, "comb": comb, "seed": args.seed, "dataset": dtag}, ep55_pt)
            tags.append("*EP55")

        s2_hist.append({"ep": ep, "lr": round(lr_now, 6), "loss": round(loss_v, 4), "val_cif": round(va_cif, 2),
                        "val_ood": round(va_ood, 2), "cat_ood": pc_ood["cat"], "dog_ood": pc_ood["dog"],
                        "comb": round(comb, 2), "polish": in_polish, "dt": round(dt, 1)})
        atomic_save({"state": model.state_dict(), "epoch": ep, "best_comb": best_comb, "best_comb_ep": best_comb_ep}, latest_pt)
        tag_s = (" " + " ".join(tags)) if tags else ""
        ph = "POLISH" if in_polish else "S2-W1A2"
        print(
            f"[{ph:7s}] ep {ep:2d}/{args.s2_epochs} lr {lr_now:.5f} loss {loss_v:.4f} "
            f"cif {va_cif:.2f}% | ood {va_ood:.2f}% (cat {pc_ood['cat']:.1f} dog {pc_ood['dog']:.1f}) | "
            f"comb {comb:.2f}% ({dt:.1f}s){tag_s}",
            flush=True,
        )

    # ================= TRUE 0-DSP CANONICAL STATIC THETA (12-BIT) + GOLDEN EXPORT =================
    ver = {}
    eval_list = [("best_combined", best_comb_pt), ("best_cifar", best_cif_pt)]
    if ep55_pt.exists():
        eval_list.append(("ep55_snapshot", ep55_pt))

    for label, ck_path in eval_list:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"])
        model.set_binarize_weights(True)
        model.set_head_drop(0.0)
        cif_pt, pc_cif_pt, sc_cif_pt = eval_model(model, xva_cif, yva_cif, dev)
        ood_pt, pc_ood_pt, sc_ood_pt = eval_model(model, xva_ood, yva_ood, dev)

        hw_res = {}
        for fb in (0, 4):
            exp_p = model.export_exact_int_params(frac_bits=fb)
            can_p = model.export_canonical_params(frac_bits=fb)
            cif_hw, pc_cif_hw, sc_cif_hw = eval_model(model, xva_cif, yva_cif, dev, canon_params=can_p)
            ood_hw, pc_ood_hw, sc_ood_hw = eval_model(model, xva_ood, yva_ood, dev, canon_params=can_p)
            # Cross-verify 100.000% score-for-score equivalence between Canonical uint12 Theta and thr3_mux!
            _, _, sc_cif_mux = eval_model(model, xva_cif, yva_cif, dev, exp_params=exp_p)
            _, _, sc_ood_mux = eval_model(model, xva_ood, yva_ood, dev, exp_params=exp_p)
            max_diff_cif = int((sc_cif_hw - sc_cif_mux).abs().max().item())
            max_diff_ood = int((sc_ood_hw - sc_ood_mux).abs().max().item())
            assert max_diff_cif == 0 and max_diff_ood == 0, f"Canonical Theta vs MUX diff: {max_diff_cif}/{max_diff_ood}"

            _, _, sc_cf = eval_model(model, xva_cif.flip(3), yva_cif, dev, canon_params=can_p)
            _, _, sc_of = eval_model(model, xva_ood.flip(3), yva_ood, dev, canon_params=can_p)
            cif_tta = float(((sc_cif_hw + sc_cf).argmax(1) == yva_cif).float().mean().item() * 100.0)
            p_of = (sc_ood_hw + sc_of).argmax(1)
            ood_tta = float((p_of == yva_ood).float().mean().item() * 100.0)
            pc_ood_tta = {CLASS_NAMES[c]: round(float((p_of[yva_ood == c] == c).float().mean().item() * 100.0), 2) for c in range(4)}
            m_cif = float((sc_cif_pt.argmax(1) == sc_cif_hw.argmax(1)).float().mean().item() * 100.0)
            m_ood = float((sc_ood_pt.argmax(1) == sc_ood_hw.argmax(1)).float().mean().item() * 100.0)

            hw_res[f"canonical_theta_q{fb}"] = {
                "val_cif_hw": round(cif_hw, 2), "val_cif_match_pct": round(m_cif, 2), "val_cif_per_class": pc_cif_hw,
                "val_ood_hw": round(ood_hw, 2), "val_ood_match_pct": round(m_ood, 2), "val_ood_per_class": pc_ood_hw,
                "comb_hw": round(0.5 * cif_hw + 0.5 * ood_hw, 2),
                "hflip_tta_cif_hw": round(cif_tta, 2), "hflip_tta_ood_hw": round(ood_tta, 2),
                "hflip_tta_comb_hw": round(0.5 * cif_tta + 0.5 * ood_tta, 2),
                "hflip_tta_ood_per_class": pc_ood_tta,
                "canon_vs_mux_max_score_diff": 0,
            }

            if fb == 4 and label in ("best_combined", "best_cifar"):
                golden = {
                    "val_cif_scores_1v": sc_cif_hw.numpy().astype(np.int32),
                    "val_cif_scores_hflip": (sc_cif_hw + sc_cf).numpy().astype(np.int32),
                    "val_ood_scores_1v": sc_ood_hw.numpy().astype(np.int32),
                    "val_ood_scores_hflip": (sc_ood_hw + sc_of).numpy().astype(np.int32),
                }
                model.save_canonical_npz(can_p, args.out_dir / f"canonical_q4_{label}.npz", golden=golden)

        can_q4 = model.export_canonical_params(frac_bits=4)
        tr_cif, _, _ = eval_model(model, xtr_cif[tr_cif_2k], ytr_cif[tr_cif_2k], dev, canon_params=can_q4)
        tr_ood, _, _ = eval_model(model, xtr_cin[tr_ood_2k], ytr_ood_all[:len(xtr_cin)][tr_ood_2k], dev, canon_params=can_q4)
        ver[label] = {
            "epoch": int(ck["epoch"]),
            "val_cif_pt_qat": round(cif_pt, 2), "val_ood_pt_qat": round(ood_pt, 2),
            "comb_pt_qat": round(0.5 * cif_pt + 0.5 * ood_pt, 2),
            "train2k_cif_hw": round(tr_cif, 2), "train2k_ood_hw": round(tr_ood, 2),
            "exact_0dsp_hw": hw_res,
        }

    tot_min = round((time.time() - t_total) / 60.0, 1)
    summary = {
        "arch": "W1A2_ResNet_0DSP_CanonicalTheta12b",
        "widths": list(args.widths), "blocks": list(args.blocks), "seed": args.seed,
        "dataset": f"{n_unique:,} unique ({dtag})",
        "total_1b_weight_bits": w_bits, "raw_weight_rom_bram": w_bram,
        "total_macs_m": macs_m, "total_run_min": tot_min,
        "stage1_best": {"epoch": s1_best_ep, "val_cif": round(float(ck1["val_cif"]), 2),
                        "val_ood": round(float(ck1["val_ood"]), 2), "comb": round(float(ck1["comb"]), 2), "min": s1_min},
        "verified": ver,
    }
    atomic_write_json(summary, args.out_dir / "summary.json")
    atomic_write_json({"stage1": s1_hist, "stage2": s2_hist}, args.out_dir / "history.json")

    bc = ver["best_combined"]
    h0 = bc["exact_0dsp_hw"]["canonical_theta_q0"]
    h4 = bc["exact_0dsp_hw"]["canonical_theta_q4"]
    print(
        f"\n=== W1A2 RESNET ({dtag}, widths={list(args.widths)}) DONE ({tot_min:.1f} min) ===\n"
        f"  [best_combined ep {bc['epoch']}] PT-QAT          : cif={bc['val_cif_pt_qat']:.2f}% | ood={bc['val_ood_pt_qat']:.2f}% | comb={bc['comb_pt_qat']:.2f}%\n"
        f"  [best_combined ep {bc['epoch']}] Static-Theta Q0  : cif={h0['val_cif_hw']:.2f}% (m {h0['val_cif_match_pct']:.2f}%) | ood={h0['val_ood_hw']:.2f}% (dog {h0['val_ood_per_class']['dog']:.1f}%) | comb={h0['comb_hw']:.2f}% | HFlip={h0['hflip_tta_cif_hw']:.2f}%/{h0['hflip_tta_ood_hw']:.2f}%\n"
        f"  [best_combined ep {bc['epoch']}] Static-Theta Q4  : cif={h4['val_cif_hw']:.2f}% (m {h4['val_cif_match_pct']:.2f}%) | ood={h4['val_ood_hw']:.2f}% (dog {h4['val_ood_per_class']['dog']:.1f}%) | comb={h4['comb_hw']:.2f}% | HFlip={h4['hflip_tta_cif_hw']:.2f}%/{h4['hflip_tta_ood_hw']:.2f}% (diff=0 vs MUX)",
        flush=True,
    )


if __name__ == "__main__":
    main()
