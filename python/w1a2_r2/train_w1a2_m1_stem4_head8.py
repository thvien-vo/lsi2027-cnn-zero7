"""W1A2 M1 — Clean A/B Upgrade over 3A: 4-Plane XNOR INT4 Stem + INT8 Head (0 DSP, 37/45 BRAM).

100% Controlled A/B comparison against Phong's 3A (seed=2028, 12% Stanford Dogs, 15+120 ep, EMA):
  - ONLY two tiny endpoint layers (0.21% of params, 1.09% of MACs, +0 BRAM36!) upgraded from 1-bit:
      1. Stem (3 -> 48, 3x3 = 1,296 weights): 4-bit Odd-Symmetric Binary-Plane weights:
            w_int = 8*w3 + 4*w2 + 2*w1 + 1*w0,  w_b in {-1, +1}  -> 16 uniform levels {-15,-13,..,-1,+1,..,15}!
         * Hardware genius: EVERY plane w_b is pure {-1, +1} -> reuses w1a2_pe.v CARRY4 XNOR engine UNMODIFIED!
         * Total stem weight memory: 5,184 bits (0 BRAM, tiny LUTROM); latency overhead: ~+0.30 ms @ 120 MHz!
         * BN + stem scale fold cleanly into 3 exact integer thresholds (T1, T2, T3) -> 0 Shift-Add, 0 DSP!
      2. Head (128 -> 4, FC = 512 weights): Symmetric Signed INT8 weights w_int in {-127..+127}:
         * Total head weight memory: 512 bytes = 4,096 bits (0 BRAM, LUTROM); 0 DSP (6-bit x 8-bit shift-add
           executed on-the-fly during layer-15 STORE -> +0 clock cycles!).
  - All 15 internal conv layers (99.79% of params) remain IDENTICAL to W1A2-R2: 1-bit W, uint2 A,
    Static-Theta uint12 (0 Shift-Add, 0 DSP, 24 ROM BRAM + 9 Act BRAM + 3 Thr BRAM + 1 Img BRAM = 37/45 BRAM!).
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
import train_w1a2_resnet_3a as base  # reuse exact data loaders, augmentations, FDProjectors, W1A2BasicBlock!

CLASS_NAMES = base.CLASS_NAMES


def quant_odd_int4_planes_ste(w: torch.Tensor):
    """Quantize per-output-channel weights to 16 uniform odd levels {-15,-13,..,-1,+1,..,15} * scale_c (4 pure {-1,+1} planes!)."""
    # w: [Cout, Cin, k, k]
    max_abs = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    scale = max_abs / 15.0  # [Cout, 1, 1, 1]
    # Map real ratio w/scale in [-15, +15] to nearest odd integer 2*round((r-1)/2) + 1 clamped to [-15, +15]
    r = (w / scale).clamp(-15.0, 15.0)
    q_int = (torch.round((r - 1.0) * 0.5) * 2.0 + 1.0).clamp(-15.0, 15.0)
    w_q = q_int * scale
    return (w_q - w.detach() + w), q_int.detach(), scale.detach().squeeze()


def decompose_odd_int4_to_4planes(w_int: np.ndarray) -> np.ndarray:
    """Exact decomposition of odd int in {-15,-13,..,-1,+1,..,15} into 4 binary {-1,+1} planes [4, ...]:
       w_int == 8*p[3] + 4*p[2] + 2*p[1] + 1*p[0].
       Proof: (w_int + 15) / 2 is an integer u in {0..15}, and bit b of u is (p[b] + 1) / 2!
    """
    u = ((w_int.astype(np.int32) + 15) // 2)
    assert np.all((u >= 0) & (u <= 15)) and np.all(2 * u - 15 == w_int), "Input not odd int4!"
    planes = np.stack([((u >> b) & 1) * 2 - 1 for b in range(4)], axis=0).astype(np.int8)
    recon = 8 * planes[3] + 4 * planes[2] + 2 * planes[1] + planes[0]
    assert np.array_equal(recon, w_int), "4-plane odd-int4 decomposition mismatch!"
    return planes


def quant_sym_int8_ste(w: torch.Tensor):
    """Per-tensor symmetric signed INT8 quantization w_int in {-127..+127}."""
    max_abs = w.detach().abs().amax().clamp(min=1e-6)
    scale = max_abs / 127.0
    q_int = torch.round((w / scale).clamp(-127.0, 127.0))
    w_q = q_int * scale
    return (w_q - w.detach() + w), q_int.detach(), float(scale.item())


class W1A2StemOddINT4(nn.Module):
    """0-DSP 4-Plane XNOR Odd-INT4 Stem (3 -> c_out, 3x3) + BN folded into 3 exact integer thresholds!"""

    def __init__(self, c_in: int = 3, c_out: int = 48, k: int = 3):
        super().__init__()
        self.c_in, self.c_out, self.k = c_in, c_out, k
        self.quantize_w = False  # False in Stage 1 (FP32 W + 2b A), True in Stage 2 (Odd-INT4 W + 2b A)
        self.w = nn.Parameter(torch.empty(c_out, c_in, k, k))
        nn.init.kaiming_normal_(self.w, mode="fan_out", nonlinearity="relu")
        self.bn = nn.BatchNorm2d(c_out, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = quant_odd_int4_planes_ste(self.w)[0] if self.quantize_w else self.w
        return self.bn(F.conv2d(x, w_eff, bias=None, stride=1, padding=self.k // 2))

    @torch.no_grad()
    def export_canonical_stem4(self, frac_bits: int = 4):
        """Fold per-channel stem scale + BN into 4 pure {-1,+1} XNOR planes + 3 exact integer thresholds (T1,T2,T3)!"""
        _, q_int_t, scale_t = quant_odd_int4_planes_ste(self.w.detach().float())
        w_int = q_int_t.cpu().numpy().astype(np.int32)  # [Cout, 3, 3, 3] in {-15,-13,..,+15}
        scale = scale_t.cpu().numpy().astype(np.float64)  # [Cout]

        mu = self.bn.running_mean.detach().float().cpu().numpy().astype(np.float64)
        std = np.sqrt(self.bn.running_var.detach().float().cpu().numpy().astype(np.float64) + self.bn.eps)
        gamma = self.bn.weight.detach().float().cpu().numpy().astype(np.float64)
        beta = self.bn.bias.detach().float().cpu().numpy().astype(np.float64)

        # x = (rgb - 128) / 128 -> conv(x, w_int * scale) = (scale / 128) * conv(x_int, w_int)
        # 3 * BN(conv) = (3 * scale / 128) * (gamma / std) * y_int + 3 * (beta - gamma * mu / std)
        m = (3.0 * scale / 128.0) * (gamma / std)
        b = 3.0 * (beta - (gamma * mu) / std)

        # Absorb negative m into w_int sign (negating an odd int in [-15..+15] stays odd int in [-15..+15]!)
        neg = m < 0.0
        if np.any(neg):
            w_int[neg] = -w_int[neg]
            m = np.where(neg, -m, m)

        # Max |y_int| = 27 * 15 * 128 = 51,840 -> clip thresholds safely to [-51841, +51841] (int32 / 17-bit signed)
        LO, HI = -51841, 51841
        theta = np.zeros((self.c_out, 1, 3), dtype=np.int32)
        for c in range(self.c_out):
            mc, bc = float(m[c]), float(b[c])
            for k, thr in enumerate((0.5, 1.5, 2.5)):
                if mc < 1e-10:
                    theta[c, 0, k] = LO if bc >= thr else HI
                else:
                    val = int(math.ceil((thr - bc) / mc))
                    theta[c, 0, k] = max(LO, min(HI, val))
        assert (np.diff(theta, axis=2) >= 0).all(), "Stem INT4 non-monotonic thresholds!"
        planes = decompose_odd_int4_to_4planes(w_int)  # [4, Cout, 3, 3, 3] in {-1, +1}
        n_neg_planes = (planes < 0).reshape(4, self.c_out, -1).sum(axis=2).astype(np.int32)  # [4, Cout]
        return torch.from_numpy(w_int), torch.from_numpy(planes), torch.from_numpy(theta), torch.from_numpy(n_neg_planes)

    @torch.no_grad()
    def forward_exact_stem4(self, x_int: torch.Tensor, w_int: torch.Tensor, planes: torch.Tensor,
                            theta: torch.Tensor, n_neg_planes: torch.Tensor) -> torch.Tensor:
        """Exact 0-DSP 4-plane XNOR stem forward: x_int in [-128..127] -> uint2 {0,1,2,3}."""
        dev = x_int.device
        # Compute via explicit 4 binary {-1,+1} planes: y_int = sum_{b=0..3} (1<<b) * conv(x_int, plane[b])
        y_int = torch.zeros((x_int.shape[0], self.c_out, x_int.shape[2], x_int.shape[3]), dtype=torch.int32, device=dev)
        xf = x_int.float()
        for b in range(4):
            pb = planes[b].to(dev).float()
            yb = torch.round(F.conv2d(xf, pb, stride=1, padding=self.k // 2)).to(torch.int32)
            y_int = y_int + (yb << b)
        th = theta.to(dev)
        return (
            (y_int >= th[:, 0, 0].view(1, -1, 1, 1)).to(torch.int32)
            + (y_int >= th[:, 0, 1].view(1, -1, 1, 1)).to(torch.int32)
            + (y_int >= th[:, 0, 2].view(1, -1, 1, 1)).to(torch.int32)
        )


class W1A2HeadINT8(nn.Module):
    """0-DSP Symmetric Signed INT8 Head (128 -> 4 = 512 bytes LUTROM, 0 BRAM, 0 extra cycles!)."""

    def __init__(self, c_last: int, n_cls: int = 4, dropout_p: float = 0.10):
        super().__init__()
        self.c_last, self.quantize_w = c_last, False
        self.drop = nn.Dropout(p=dropout_p)
        self.w = nn.Parameter(torch.empty(n_cls, c_last))
        # Match W1A2Head exact logit variance for 4x4 spatial sum (range 0..16)!
        nn.init.kaiming_normal_(self.w, mode="fan_in", nonlinearity="linear")
        self.scale = nn.Parameter(torch.tensor(1.0 / 16.0))
        self.bias = nn.Parameter(torch.zeros(n_cls))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.drop(x).sum(dim=(2, 3))
        w_eff = quant_sym_int8_ste(self.w)[0] if self.quantize_w else self.w
        return F.linear(s, w_eff) * self.scale.abs().clamp(min=1e-4) + self.bias

    @torch.no_grad()
    def export_integer_int8(self):
        _, q_int, sw = quant_sym_int8_ste(self.w.detach().float())
        sc = float(self.scale.detach().abs().clamp(min=1e-4).item())
        w_i8 = q_int.cpu().to(torch.int32)  # exact int in [-127..+127]
        # s_int = 3 * s_float -> logit = (s_int / 3) * (w_i8 * sw) * sc + bias
        # -> dot_int = s_int @ w_i8^T + round(3 * bias / (sw * sc))
        b_int = torch.round(self.bias.detach().float().cpu() * 3.0 / max(sw * sc, 1e-8)).to(torch.int32)
        return w_i8, b_int


class W1A2ResNetM1(nn.Module):
    """W1A2 M1: 4-Plane XNOR INT4 Stem + 15x W1A2 Internal Convs (Static-Theta uint12) + INT8 Head (0 DSP, 37 BRAM)."""

    def __init__(self, widths=(48, 80, 96, 128), blocks=(1, 2, 2, 1), head_drop: float = 0.10):
        super().__init__()
        self.widths, self.blocks_cfg = tuple(widths), tuple(blocks)
        c0, _, _, c3 = widths
        self.stem = W1A2StemOddINT4(3, c0, k=3)
        blks, cin = [], c0
        for st_idx, (cout, n_blk) in enumerate(zip(widths, blocks)):
            for b in range(n_blk):
                st = 2 if (st_idx > 0 and b == 0) else 1
                blks.append(base.W1A2BasicBlock(cin, cout, stride=st))
                cin = cout
        self.blocks = nn.ModuleList(blks)
        self.head = W1A2HeadINT8(c3, 4, dropout_p=head_drop)

    def set_quantize_weights(self, flag: bool):
        self.stem.quantize_w = flag
        for blk in self.blocks:
            blk.set_binarize_weights(flag)
        self.head.quantize_w = flag

    def set_head_drop(self, p: float):
        self.head.drop.p = p

    @torch.no_grad()
    def prepare_stage2_handoff(self):
        # Rescale 1-bit internal conv weights to mean |w| = 0.35 (keep stem INT4 & head INT8 natural!)
        for blk in self.blocks:
            for cv in ([blk.conv1, blk.conv2] + ([blk.sc] if blk.sc is not None else [])):
                m = float(cv.w.abs().mean().item())
                if m > 1e-8:
                    cv.w.mul_(0.35 / m).clamp_(-0.95, 0.95)
        self.set_quantize_weights(True)

    def total_internal_1b_bits(self) -> int:
        tot = 0
        for blk in self.blocks:
            tot += blk.conv1.w.numel() + blk.conv2.w.numel() + (blk.sc.w.numel() if blk.sc is not None else 0)
        return tot

    def forward_with_pre(self, x_u8: torch.Tensor):
        x = base.quant_uint2_ste(self.stem((x_u8.float() - 128.0) / 128.0))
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
    def export_canonical_params(self, frac_bits: int = 4):
        exp = {"frac_bits": frac_bits, "stem4": self.stem.export_canonical_stem4(frac_bits=frac_bits), "blocks": []}
        for blk in self.blocks:
            bd = {
                "c1": blk.conv1.export_canonical_theta(frac_bits=frac_bits, has_skip=False),
                "c2": blk.conv2.export_canonical_theta(frac_bits=frac_bits, has_skip=True),
            }
            if blk.sc is not None:
                bd["sc"] = blk.sc.export_canonical_theta(frac_bits=frac_bits, has_skip=False)
            exp["blocks"].append(bd)
        exp["head_i8"] = self.head.export_integer_int8()
        return exp

    @torch.no_grad()
    def forward_canonical_hardware(self, x_u8: torch.Tensor, dev, canon_params: dict) -> torch.Tensor:
        self.eval()
        x_u2 = self.stem.forward_exact_stem4(x_u8.to(dev).to(torch.int32) - 128, *canon_params["stem4"])
        for blk, bd in zip(self.blocks, canon_params["blocks"]):
            x_u2 = blk.forward_canonical_int(x_u2, bd)
        w_i8, b_int = canon_params["head_i8"]
        s_int = x_u2.sum(dim=(2, 3)).cpu().to(torch.int64)  # exact integer in [0..48]
        # Exact 64-bit integer matmul on CPU (avoids addmm_cuda Long limitation & zero rounding!)
        dot_int = (s_int @ w_i8.cpu().to(torch.int64).T) + b_int.cpu().to(torch.int64).view(1, 4)
        return dot_int.to(torch.int32).to(dev)

    @torch.no_grad()
    def save_canonical_npz(self, canon_params: dict, out_npz: Path, golden: dict | None = None):
        w_int, planes, th_s, nneg_s = canon_params["stem4"]
        payload = {
            "arch": np.asarray("W1A2_M1_Stem4XNOR_HeadINT8"),
            "widths": np.asarray(self.widths, dtype=np.int32),
            "blocks": np.asarray(self.blocks_cfg, dtype=np.int32),
            "frac_bits": np.asarray(canon_params["frac_bits"], dtype=np.int32),
            "stem_w_odd_int4": w_int.numpy().astype(np.int8),
            "stem_w_planes_bit": (planes.numpy() > 0).astype(np.uint8),  # [4, 48, 3, 3, 3]
            "stem_theta_int32": th_s.numpy().astype(np.int32),           # [48, 1, 3]
            "stem_n_neg_planes": nneg_s.numpy().astype(np.uint16),       # [4, 48]
        }
        def pack_layer(prefix: str, tup):
            wb, theta, n_neg, _ = tup
            payload[f"{prefix}_w_bit"] = (wb.numpy() > 0).astype(np.uint8)
            payload[f"{prefix}_theta"] = theta.numpy().astype(np.uint16)
            payload[f"{prefix}_n_neg"] = n_neg.numpy().astype(np.uint16)
        for bi, bd in enumerate(canon_params["blocks"]):
            pack_layer(f"b{bi}_c1", bd["c1"])
            pack_layer(f"b{bi}_c2", bd["c2"])
            if "sc" in bd:
                pack_layer(f"b{bi}_sc", bd["sc"])
        w_i8, b_int = canon_params["head_i8"]
        payload["head_w_int8"] = w_i8.numpy().astype(np.int8)
        payload["head_bias_int32"] = b_int.numpy().astype(np.int32)
        if golden is not None:
            for k, v in golden.items():
                payload[k] = v
        np.savez(out_npz, **payload)


@torch.no_grad()
def eval_m1(model: W1A2ResNetM1, x, y, dev, canon_params=None, bs: int = 256):
    model.eval()
    scores = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        out = model.forward_canonical_hardware(xb, dev, canon_params).cpu() if canon_params is not None else model(xb.to(dev)).cpu()
        scores.append(out)
    sc = torch.cat(scores, 0)
    acc, pc = base.score_metrics(sc, y)
    return acc, pc, sc


def sweep_adaptive_margins(sc_cs: list[torch.Tensor], y_c: torch.Tensor, sc_os: list[torch.Tensor], y_o: torch.Tensor):
    """Auto-calibrate M1/M2 thresholds on INT8-head score scale targeting ~1.4V, ~1.6V, ~1.85V."""
    # Compute margin distribution after view 0 on combined 6,000 validation
    s0_all = torch.cat([sc_cs[0], sc_os[0]], dim=0)
    v0 = torch.topk(s0_all, 2, dim=1).values
    mg0 = (v0[:, 0] - v0[:, 1]).numpy()
    out = {}
    for pct_tag, q_pct in [("fast_p20", 20), ("mid_p28", 28), ("strong_p36", 36)]:
        m1 = int(round(float(np.percentile(mg0, q_pct))))
        m2 = 2 * m1
        ca, pcca, p_ca = base.eval_adap_124(sc_cs, y_c, m1, m2)
        oa, pcoa, p_oa = base.eval_adap_124(sc_os, y_o, m1, m2)
        avg_p = (p_ca * 2000 + p_oa * 4000) / 6000.0
        out[pct_tag] = {
            "m1": m1, "m2": m2, "avg_passes": round(avg_p, 3),
            "cif": round(ca, 2), "ood": round(oa, 2), "comb": round(0.5 * (ca + oa), 2),
            "cif_pc": pcca, "ood_pc": pcoa,
        }
    return out


def self_test(args):
    torch.manual_seed(0)
    xtr_c, _, xva_c, _, _, _, xtr_bo, _, xtr_sd, _, _, _ = base.load_splits_3a(
        args.cifar_npz, args.split_npz, args.cinic_npz, args.pet_npz, args.stl_npz, args.stanford_dogs_npz
    )
    assert len(xtr_c) + len(xtr_bo) == 108386 and len(xtr_sd) == 19159
    m = W1A2ResNetM1(widths=tuple(args.widths), blocks=tuple(args.blocks), head_drop=0.1)
    proj = base.FDProjectors(widths=tuple(args.widths))
    t1 = base.council_mod.load_teacher(args.t1_ckpt, "cpu")
    t2 = base.council_mod.load_teacher(args.t2_ckpt, "cpu")

    dummy = xva_c[:8]
    dummy_f = dummy.float() / 255.0
    _, f1 = base.teacher_forward_with_feats(t1, dummy_f, (3, 5, 7))
    _, f2 = base.teacher_forward_with_feats(t2, dummy_f, (6, 12, 15))

    # Stage 1 & Stage 2 gradient checks
    m.set_quantize_weights(False)
    m.train()
    out1, sf1 = m.forward_with_pre(dummy)
    (out1.sum() + proj.loss(sf1, f1, f2)).backward()
    m.prepare_stage2_handoff()
    m.zero_grad()
    out2, sf2 = m.forward_with_pre(dummy)
    (out2.sum() + proj.loss(sf2, f1, f2)).backward()
    assert m.stem.w.grad is not None and float(m.stem.w.grad.abs().sum()) > 0
    assert m.head.w.grad is not None and float(m.head.w.grad.abs().sum()) > 0

    # BIT-EXACTNESS CHECKS:
    # 1) Stem 4-plane XNOR vs FP32 QAT (incl. negative gamma!) MUST match 100.00%!
    with torch.no_grad():
        m.stem.bn.weight[0] = -1.4
        m.blocks[0].conv1.bn.weight[0] = -1.3
    m.eval()
    can_q4 = m.export_canonical_params(frac_bits=4)
    can_q8 = m.export_canonical_params(frac_bits=8)
    with torch.no_grad():
        st_pt = torch.round(base.quant_uint2_ste(m.stem((dummy.float() - 128.0) / 128.0)) * 3.0).to(torch.int32)
        st_hw = m.stem.forward_exact_stem4(dummy.to(torch.int32) - 128, *can_q4["stem4"])
        st_exact = float((st_pt == st_hw).float().mean().item() * 100.0)
        assert st_exact > 99.99, f"Stem 4-plane XNOR mismatch: {st_exact:.3f}%"

        # 2) Head INT8 exactness & initial logit scale sanity check (prevents exploding logits!)
        u2_last = torch.randint(0, 4, (8, args.widths[-1], 4, 4), dtype=torch.int32)
        h_pt = m.head(u2_last.float() / 3.0)
        init_std = float(h_pt.std().item())
        assert init_std < 3.0, f"Initial head logit std too large: {init_std:.2f}"
        w_i8, b_int = can_q4["head_i8"]
        h_hw = (u2_last.sum(dim=(2, 3)).to(torch.int64) @ w_i8.to(torch.int64).T) + b_int.to(torch.int64).view(1, 4)
        h_corr = float(np.corrcoef(h_pt.numpy().ravel(), h_hw.numpy().ravel())[0, 1])
        assert h_corr > 0.99999, f"Head INT8 mismatch: corr={h_corr:.6f}"

        # 3) Full 16-layer correlation check (Q8 exactness > 0.995; Q4 > 0.96 on random weights)
        s_pt = m(dummy)
        s_hw8 = m.forward_canonical_hardware(dummy, torch.device("cpu"), can_q8)
        s_hw4 = m.forward_canonical_hardware(dummy, torch.device("cpu"), can_q4)
        full_corr = float(np.corrcoef(s_pt.numpy().ravel(), s_hw8.numpy().ravel())[0, 1])
        q4_corr = float(np.corrcoef(s_pt.numpy().ravel(), s_hw4.numpy().ravel())[0, 1])
        assert full_corr > 0.99 and q4_corr > 0.96, f"Full net correlation low: q8={full_corr:.5f}, q4={q4_corr:.5f}"

    int_bits = m.total_internal_1b_bits()
    print(
        f"W1A2_M1_SELFTEST_PASS: widths={list(args.widths)} | internal_1b={int_bits:,}b (24 BRAM ROM) + "
        f"stem_4plane=5,184b (0 BRAM) + head_int8=4,096b (0 BRAM) => 37/45 BRAM, 0 DSP | "
        f"stem_exact={st_exact:.2f}% (neg-gamma OK) | head_corr={h_corr:.6f} | q8_corr={full_corr:.5f} q4_corr={q4_corr:.5f}!",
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
    ext = SCRIPT_DIR.parent / "xnor_logic_screen" / "external_data"
    ap.add_argument("--cifar-npz", type=Path, default=lsi_root / "L02_accuracy_reproduction_20261208/data/four_classes.npz")
    ap.add_argument("--split-npz", type=Path, default=lsi_root / "CLGN_contest_rebuild_20261208/runs/contest4_k16/split_indices.npz")
    ap.add_argument("--cinic-npz", type=Path, default=ext / "cinic10_imagenet_4cls.npz")
    ap.add_argument("--pet-npz", type=Path, default=ext / "oxford_pet_catdog_32.npz")
    ap.add_argument("--stl-npz", type=Path, default=ext / "stl10_4cls_32.npz")
    ap.add_argument("--stanford-dogs-npz", type=Path, default=ext / "stanford_dogs_clean_32.npz")
    ap.add_argument("--t1-ckpt", type=Path, default=SCRIPT_DIR.parent / "xnor_logic_screen/runs/teacher_r18_w64_95k/teacher_r18_w64_95k.pt")
    ap.add_argument("--t2-ckpt", type=Path, default=SCRIPT_DIR.parent / "xnor_logic_screen/runs/teacher2_r34_w64_95k_pet/teacher2_resnet34_w64_95k_pet.pt")
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args()

    if args.out_dir is None:
        args.out_dir = SCRIPT_DIR / "runs" / f"w1a2_M1_stem4_head8_48_80_96_128_sd12_ep{args.s2_epochs}_s{args.seed}"

    self_test(args)
    if args.selftest_only:
        return

    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    (xtr_cif, ytr_cif, xva_cif, yva_cif, xtr_cin, ytr_cin,
     xtr_bo, ytr_bo, xtr_sd, ytr_sd, xva_ood, yva_ood) = base.load_splits_3a(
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

    t1 = base.council_mod.load_teacher(args.t1_ckpt, dev)
    t2 = base.council_mod.load_teacher(args.t2_ckpt, dev)

    model = W1A2ResNetM1(widths=tuple(args.widths), blocks=tuple(args.blocks), head_drop=args.head_drop).to(dev)
    proj = base.FDProjectors(widths=tuple(args.widths)).to(dev)
    g = torch.Generator(device=dev).manual_seed(args.seed + 404)
    t_total = time.time()

    xva_cif_f = xva_cif.flip(3)
    xva_ood_f = xva_ood.flip(3)
    ema_model = None

    def update_ema(ema_m, src_m, decay):
        with torch.no_grad():
            for pe, ps in zip(ema_m.parameters(), src_m.parameters()):
                pe.mul_(decay).add_(ps, alpha=1.0 - decay)

    def run_epoch(opt, use_aug: bool, w_fd: float, track_ema: bool = False):
        model.train()
        proj.train()
        t0 = time.time()
        bp, sp = base.sample_controlled_ood(base_cls_idx, sd_idx, n_ood_per_cls, args.sdogs_ratio, g)
        x_ep = torch.cat([x_cif_2x, x_bo_d[bp], x_sd_d[sp]], dim=0)
        y_ep = torch.cat([y_cif_2x, y_bo_d[bp], y_sd_d[sp]], dim=0)
        perm = torch.randperm(len(x_ep), generator=g, device=dev)
        loss_sum, fd_sum, nb = 0.0, 0.0, 0

        for i in range(0, len(x_ep), args.bs):
            b = perm[i:i + args.bs]
            xb = base.augment_det(x_ep[b], g)
            yb = y_ep[b]
            use_cm = False
            if use_aug:
                use_cm = (args.cutmix_p > 0.0) and (torch.rand(1, generator=g, device=dev).item() < args.cutmix_p)
                if use_cm:
                    xb, ya, yb2, lam = base.cutmix_det(xb, yb, g)
                elif args.cutout > 0:
                    xb = base.cutout_det(xb, args.cutout, g)

            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                xf = xb.float() / 255.0
                l1, f1 = base.teacher_forward_with_feats(t1, xf, (3, 5, 7))
                l2, f2 = base.teacher_forward_with_feats(t2, xf, (6, 12, 15))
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

        va_cif, pc_cif, _ = eval_m1(model, xva_cif, yva_cif, dev)
        va_ood, pc_ood, _ = eval_m1(model, xva_ood, yva_ood, dev)
        return loss_sum / nb, fd_sum / nb, va_cif, pc_cif, va_ood, pc_ood, time.time() - t0, x_ep

    # ================= STAGE 1: FP32 W + 2-bit uint2 A =================
    print(f"\n=== STAGE 1 (W1A2 M1: INT4-XNOR Stem + INT8 Head, 37 BRAM, 0 DSP) {args.s1_epochs} ep ===", flush=True)
    model.set_quantize_weights(False)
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
            base.atomic_save({"state": model.state_dict(), "proj": proj.state_dict(), "epoch": ep,
                              "val_cif": va_cif, "val_ood": va_ood, "comb": comb}, s1_best_pt)
            star = " *S1"
        s1_hist.append({"ep": ep, "lr": round(lr_now, 6), "loss": round(loss_v, 4), "val_cif": round(va_cif, 2),
                        "val_ood": round(va_ood, 2), "dog_ood": pc_ood["dog"], "comb": round(comb, 2), "dt": round(dt, 1)})
        print(
            f"[S1-M1] ep {ep:2d}/{args.s1_epochs} lr {lr_now:.5f} loss {loss_v:.4f} fd {fd_v:.3f} "
            f"cif {va_cif:.2f}% | ood {va_ood:.2f}% (c {pc_ood['cat']:.1f} d {pc_ood['dog']:.1f}) | comb {comb:.2f}% ({dt:.1f}s){star}",
            flush=True,
        )

    ck1 = torch.load(s1_best_pt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck1["state"])
    proj.load_state_dict(ck1["proj"])
    model.prepare_stage2_handoff()
    s1_min = round((time.time() - t_total) / 60.0, 1)
    print(f"-> STAGE 1 DONE ({s1_min:.1f} min): best ep {s1_best_ep} cif={ck1['val_cif']:.2f}% | ood={ck1['val_ood']:.2f}%. Entering STAGE 2!", flush=True)

    # ================= STAGE 2: INT4-XNOR Stem + 1b Internal + INT8 Head =================
    polish_start = args.s2_epochs - args.polish_epochs + 1
    fd_zero_start = args.s2_epochs - args.fd_zero_epochs + 1
    print(f"\n=== STAGE 2 (W1A2 M1: Stem4+Internal1b+Head8, 0 DSP, 37 BRAM) {args.s2_epochs} ep (Q4-Polish {polish_start}..{args.s2_epochs}) ===", flush=True)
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
            print(f"--- Entering Q4-Aware Clean Polish + EMA (ep {ep}..{args.s2_epochs}) ---", flush=True)

        loss_v, fd_v, va_cif, pc_cif, va_ood, pc_ood, dt, last_x_ep = run_epoch(
            opt2, use_aug=not in_polish, w_fd=w_fd_now, track_ema=in_polish
        )
        sched2.step()
        lr_now = opt2.param_groups[0]["lr"]

        if in_polish:
            can_q4 = model.export_canonical_params(frac_bits=4)
            _, _, sc_c1 = eval_m1(model, xva_cif, yva_cif, dev, canon_params=can_q4)
            _, _, sc_c2 = eval_m1(model, xva_cif_f, yva_cif, dev, canon_params=can_q4)
            _, _, sc_o1 = eval_m1(model, xva_ood, yva_ood, dev, canon_params=can_q4)
            _, _, sc_o2 = eval_m1(model, xva_ood_f, yva_ood, dev, canon_params=can_q4)
            q4_cif, _ = base.score_metrics(sc_c1 + sc_c2, yva_cif)
            q4_ood, q4_pco = base.score_metrics(sc_o1 + sc_o2, yva_ood)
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
            base.atomic_save({"state": model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                              "epoch": ep, "sel_cif": sel_cif, "sel_ood": sel_ood, "sel_comb": sel_comb, "seed": args.seed}, best_comb_pt)
            tags.append("*COMB")
        if sel_cif > best_cif_q4:
            best_cif_q4, best_cif_ep = sel_cif, ep
            base.atomic_save({"state": model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                              "epoch": ep, "sel_cif": sel_cif, "sel_ood": sel_ood, "sel_comb": sel_comb, "seed": args.seed}, best_cif_pt)
            tags.append("*CIF")

        s2_hist.append({"ep": ep, "lr": round(lr_now, 6), "loss": round(loss_v, 4),
                        "val_cif": round(va_cif, 2), "val_ood": round(va_ood, 2), "dog_ood": pc_ood["dog"],
                        "sel_cif": round(sel_cif, 2), "sel_ood": round(sel_ood, 2), "sel_comb": round(sel_comb, 2),
                        "polish": in_polish, "dt": round(dt, 1)})
        base.atomic_save({"state": model.state_dict(), "epoch": ep, "best_comb": best_comb_q4, "best_comb_ep": best_comb_ep}, latest_pt)
        tag_s = (" " + " ".join(tags)) if tags else ""
        ph = "POLISH" if in_polish else "S2-M1"
        print(
            f"[{ph:6s}] ep {ep:3d}/{args.s2_epochs} lr {lr_now:.5f} loss {loss_v:.4f} "
            f"cif {va_cif:.2f}% | ood {va_ood:.2f}% (c {pc_ood['cat']:.1f} d {pc_ood['dog']:.1f}){q4_tag} ({dt:.1f}s){tag_s}",
            flush=True,
        )

    ema_pt = args.out_dir / "ema_polish.pt"
    if ema_model is not None and last_x_ep is not None:
        base.recalibrate_bn(ema_model, last_x_ep, dev, g, n_batches=24, bs=args.bs)
        base.atomic_save({"state": ema_model.state_dict(), "widths": list(args.widths), "blocks": list(args.blocks),
                          "epoch": args.s2_epochs, "seed": args.seed}, ema_pt)

    # ================= FULL 0-DSP EXACT INTEGER VERIFICATION =================
    views_c = [xva_cif, xva_cif_f, base.shift_x_edge(xva_cif_f, -1), base.shift_x_edge(xva_cif, +1)]
    views_o = [xva_ood, xva_ood_f, base.shift_x_edge(xva_ood_f, -1), base.shift_x_edge(xva_ood, +1)]
    eval_list = [("best_combined", best_comb_pt), ("best_cifar", best_cif_pt)]
    if ema_pt.exists():
        eval_list.append(("ema_polish", ema_pt))

    ver = {}
    for label, ck_path in eval_list:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"])
        model.set_quantize_weights(True)
        model.set_head_drop(0.0)
        cif_pt, _, sc_cif_pt = eval_m1(model, xva_cif, yva_cif, dev)
        ood_pt, _, sc_ood_pt = eval_m1(model, xva_ood, yva_ood, dev)

        can_q4 = model.export_canonical_params(frac_bits=4)
        sc_cs = [eval_m1(model, v, yva_cif, dev, canon_params=can_q4)[2] for v in views_c]
        sc_os = [eval_m1(model, v, yva_ood, dev, canon_params=can_q4)[2] for v in views_o]

        c1, pcc1 = base.score_metrics(sc_cs[0], yva_cif)
        o1, pco1 = base.score_metrics(sc_os[0], yva_ood)
        c2, pcc2 = base.score_metrics(sc_cs[0] + sc_cs[1], yva_cif)
        o2, pco2 = base.score_metrics(sc_os[0] + sc_os[1], yva_ood)
        c4, pcc4 = base.score_metrics(sum(sc_cs), yva_cif)
        o4, pco4 = base.score_metrics(sum(sc_os), yva_ood)
        adap = sweep_adaptive_margins(sc_cs, yva_cif, sc_os, yva_ood)

        m_cif = float((sc_cif_pt.argmax(1) == sc_cs[0].argmax(1)).float().mean().item() * 100.0)
        m_ood = float((sc_ood_pt.argmax(1) == sc_os[0].argmax(1)).float().mean().item() * 100.0)
        tr_cif, _, _ = eval_m1(model, xtr_cif[tr_cif_2k], ytr_cif[tr_cif_2k], dev, canon_params=can_q4)
        tr_ood, _, _ = eval_m1(model, xtr_cin[tr_ood_2k], ytr_cin[tr_ood_2k], dev, canon_params=can_q4)

        golden = {
            "val_cif_scores_1v": sc_cs[0].numpy().astype(np.int32),
            "val_cif_scores_hflip": (sc_cs[0] + sc_cs[1]).numpy().astype(np.int32),
            "val_cif_scores_4v_stack": np.stack([s.numpy().astype(np.int32) for s in sc_cs], axis=0),
            "val_ood_scores_1v": sc_os[0].numpy().astype(np.int32),
            "val_ood_scores_hflip": (sc_os[0] + sc_os[1]).numpy().astype(np.int32),
            "val_ood_scores_4v_stack": np.stack([s.numpy().astype(np.int32) for s in sc_os], axis=0),
        }
        model.save_canonical_npz(can_q4, args.out_dir / f"canonical_m1_q4_{label}.npz", golden=golden)

        ver[label] = {
            "epoch": int(ck["epoch"]),
            "val_cif_pt_qat": round(cif_pt, 2), "val_ood_pt_qat": round(ood_pt, 2),
            "train2k_cif_hw": round(tr_cif, 2), "train2k_ood_hw": round(tr_ood, 2),
            "q4_exact_0dsp": {
                "1v_cif": round(c1, 2), "1v_ood": round(o1, 2), "1v_comb": round(0.5 * (c1 + o1), 2),
                "1v_cif_pc": pcc1, "1v_ood_pc": pco1, "1v_match_cif": round(m_cif, 2), "1v_match_ood": round(m_ood, 2),
                "2v_cif": round(c2, 2), "2v_ood": round(o2, 2), "2v_comb": round(0.5 * (c2 + o2), 2),
                "2v_cif_pc": pcc2, "2v_ood_pc": pco2,
                "4v_cif": round(c4, 2), "4v_ood": round(o4, 2), "4v_comb": round(0.5 * (c4 + o4), 2),
                "4v_cif_pc": pcc4, "4v_ood_pc": pco4,
                "adaptive_sweeps": adap,
            },
        }

    tot_min = round((time.time() - t_total) / 60.0, 1)
    summary = {
        "arch": "W1A2_M1_Stem4XNOR_HeadINT8_0DSP_37BRAM",
        "widths": list(args.widths), "blocks": list(args.blocks), "seed": args.seed,
        "sdogs_ratio": args.sdogs_ratio, "s1_epochs": args.s1_epochs, "s2_epochs": args.s2_epochs,
        "total_run_min": tot_min,
        "stage1_best": {"epoch": s1_best_ep, "val_cif": round(float(ck1["val_cif"]), 2),
                        "val_ood": round(float(ck1["val_ood"]), 2), "min": s1_min},
        "verified": ver,
    }
    base.atomic_write_json(summary, args.out_dir / "summary.json")
    base.atomic_write_json({"stage1": s1_hist, "stage2": s2_hist}, args.out_dir / "history.json")

    print(f"\n=== W1A2 MUI #1 (INT4-XNOR Stem + INT8 Head, 0 DSP, 37 BRAM) DONE ({tot_min:.1f} min) ===", flush=True)
    for lbl in ver:
        h = ver[lbl]["q4_exact_0dsp"]
        ad = h["adaptive_sweeps"]["strong_p36"]
        print(
            f"  [{lbl:13s} ep {ver[lbl]['epoch']:3d}] Q4: "
            f"1V={h['1v_cif']:.2f}/{h['1v_ood']:.2f} | "
            f"2V={h['2v_cif']:.2f}/{h['2v_ood']:.2f} (dog {h['2v_ood_pc']['dog']:.1f}%) | "
            f"Adap({ad['avg_passes']:.2f}V, m={ad['m1']}/{ad['m2']})={ad['cif']:.2f}/{ad['ood']:.2f} (dog {ad['ood_pc']['dog']:.1f}%, TB {ad['comb']:.2f}%) | "
            f"4V={h['4v_cif']:.2f}/{h['4v_ood']:.2f} (TB {h['4v_comb']:.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
