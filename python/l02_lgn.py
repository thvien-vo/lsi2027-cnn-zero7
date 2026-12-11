"""L02 - Convolutional differentiable logic gate network (no int8, no MAC) for the 4-class task.

Method: Petersen et al., "Convolutional Differentiable Logic Gate Networks", NeurIPS 2024
(arXiv 2411.04732): logic gate tree kernels, logical OR pooling, residual initialization,
group-sum head. Node relaxation: Petersen et al., NeurIPS 2022 (arXiv 2210.08277), Table 1.

Network (no padding, so the stream sizes are the ones of the M04 CNN and rtl/window3x3.v
can be reused):
  input 32x32x3 uint8 -> thermometer, T thresholds per colour -> 32x32x(3T) bits
  block 1: K1 trees (depth 3, 8 leaves from a 3x3 window) -> 30x30xK1 -> OR pool -> 15x15
  block 2: K2 trees -> 13x13xK2 -> OR pool (last row/column dropped) -> 6x6
  block 3: K3 trees -> 4x4xK3 -> OR pool -> 2x2xK3 -> flatten (pixel-major: p*K3 + k)
  head   : 2-input gate layers -> 4 groups of G bits -> popcount per class -> argmax

v2 training options (all of them only change training; the exported hard network has the
same format, so python/l02_golden.py and python/l02_gen_rtl.py are unchanged):
  --param raw|light    node relaxation. raw = softmax over the 16 gates (difflogic);
                       light = one sigmoid per truth-table entry (LightLUT, Ruttgers et al.
                       arXiv 2510.03250; best node type in BitLogic, arXiv 2602.07400 Table 1)
  --sampling soft|gumbel|hard
                       soft = expected gate; gumbel = Gumbel noise + straight-through hard
                       gate (Yousefi et al., NeurIPS 2025, arXiv 2506.07500); hard = straight-
                       through hard gate without noise (Hard-ST, arXiv 2603.14157)
  --conn-cand M        learnable wiring: every gate input chooses 1 of M candidate wires
                       (softmax during training, argmax at export), as the Top-K interconnect
                       of LILogicNet (arXiv 2511.12340) and torchlogix LearnableConnections.
                       M = 1 is the fixed random wiring of the paper.
  --teacher CKPT       knowledge distillation from a float CNN (python/model.py Cnn4 or
                       python/l02_teacher.py); the paper uses a teacher for its larger
                       CIFAR-10 models (arXiv 2411.04732 appendix A.2)
  --kd-extra F         also distil on F x batch images of the 6 other CIFAR-10 classes
                       (unlabelled for this task; teacher scores only, no test images)

Usage:
  python python/l02_lgn.py train [--epochs 200] [--device cuda] [--k 64 128 256] ...
  python python/l02_lgn.py export  (checkpoint -> rtl/mem/l02/lgn.json)
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "python", "out")
CKPT = os.path.join(OUT, "l02_lgn.pt")
EXPORT = os.path.join(ROOT, "rtl", "mem", "l02", "lgn.json")

# 16 two-input functions in difflogic order (i = 0..15), written as c0 + c1*a + c2*b + c3*a*b.
# Same order as GATE_EXPR in python/gen_logic_tree.py (L01) and python/l02_golden.py.
GATE_COEF = torch.tensor([
    [0, 0, 0, 0],    # 0  false
    [0, 0, 0, 1],    # 1  a & b
    [0, 1, 0, -1],   # 2  a & ~b
    [0, 1, 0, 0],    # 3  a
    [0, 0, 1, -1],   # 4  ~a & b
    [0, 0, 1, 0],    # 5  b
    [0, 1, 1, -2],   # 6  a ^ b
    [0, 1, 1, -1],   # 7  a | b
    [1, -1, -1, 1],  # 8  ~(a | b)
    [1, -1, -1, 2],  # 9  ~(a ^ b)
    [1, 0, -1, 0],   # 10 ~b
    [1, 0, -1, 1],   # 11 a | ~b
    [1, -1, 0, 0],   # 12 ~a
    [1, -1, 0, 1],   # 13 ~a | b
    [1, 0, 0, -1],   # 14 ~(a & b)
    [1, 0, 0, 0],    # 15 true
], dtype=torch.float32)
OP_A = 3          # residual initialization: gate "a" (pass-through)
RES_Z = 5.0       # raw: z_A = 5, other z = 0 -> p(a) ~ 0.9 (arXiv 2411.04732 sec. 3.2)
RES_L = 3.0       # light: truth table of "a" (0,0,1,1) with logits -3/+3 (torchlogix default)
# light truth table order (a,b) = 00, 01, 10, 11; difflogic id = 8*t00 + 4*t01 + 2*t10 + t11
LIGHT_TO_COEF = torch.tensor([      # coef = t @ LIGHT_TO_COEF  (t: (...,4) entry values)
    [1, -1, -1, 1],                 # t00 * (1-a)(1-b)
    [0, 0, 1, -1],                  # t01 * (1-a) b
    [0, 1, 0, -1],                  # t10 * a (1-b)
    [0, 0, 0, 1],                   # t11 * a b
], dtype=torch.float32)


class GateFn:
    """Turns gate parameters into the coefficients (c0, c1, c2, c3) of c0 + c1 a + c2 b + c3 ab."""

    def __init__(self, param="raw", sampling="soft", gtemp=1.0, res=None):
        self.param, self.sampling, self.gtemp = param, sampling, gtemp
        self.res = res if res is not None else (RES_Z if param == "raw" else RES_L)
        self.n = 16 if param == "raw" else 4

    def init(self, *shape):
        if self.param == "raw":
            z = torch.zeros(*shape, 16)
            z[..., OP_A] = self.res
        else:
            z = torch.randn(*shape, 4) * 0.5 + torch.tensor([-1.0, -1.0, 1.0, 1.0]) * self.res
        return z

    def coef(self, z, hard):
        if self.param == "raw":
            basis = GATE_COEF.to(z.device, z.dtype)
            if hard:
                return basis[z.argmax(-1)]
            if self.sampling == "soft":
                p = torch.softmax(z, -1)
            elif self.sampling == "gumbel":
                p = F.gumbel_softmax(z, tau=self.gtemp, hard=True, dim=-1)
            else:                                                   # hard straight-through
                s = torch.softmax(z / self.gtemp, -1)
                p = F.one_hot(z.argmax(-1), 16).to(z.dtype) - s.detach() + s
            return p @ basis
        basis = LIGHT_TO_COEF.to(z.device, z.dtype)
        if hard:
            return (z > 0).to(z.dtype) @ basis
        if self.sampling == "soft":
            t = torch.sigmoid(z)
        elif self.sampling == "gumbel":
            u = torch.rand_like(z).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((z + torch.log(u) - torch.log1p(-u)) / self.gtemp)
            t = (s > 0.5).to(z.dtype) - s.detach() + s
        else:
            s = torch.sigmoid(z / self.gtemp)
            t = (z > 0).to(z.dtype) - s.detach() + s
        return t @ basis

    def ids(self, z):
        """Exported gate id (difflogic order)."""
        if self.param == "raw":
            return z.argmax(-1)
        t = (z > 0).long()
        return 8 * t[..., 0] + 4 * t[..., 1] + 2 * t[..., 2] + t[..., 3]

    def passthrough(self, z):
        i = self.ids(z)
        return ((i == 3) | (i == 5)).float().mean().item()


def gate(a, b, w):
    w = w.to(a.dtype)
    return w[..., 0] + w[..., 1] * a + w[..., 2] * b + w[..., 3] * a * b


def thresholds(t):
    """T equally spaced thresholds on uint8: bit = x >= round(256 * i / (T + 1)), i = 1..T."""
    return [int(round(256 * i / (t + 1))) for i in range(1, t + 1)]


def ycocg(x):
    """Integer YCoCg-R colour transform (adders and shifts only), uint8 N,3,H,W -> uint8 [Y, Co', Cg'].
    co = r - b; t = b + (co >> 1); cg = g - t; y = t + (cg >> 1); Co' = (co + 256) >> 1, Cg' likewise."""
    if isinstance(x, np.ndarray):
        v = x.astype(np.int32)
        r, g, b = v[:, 0], v[:, 1], v[:, 2]
        co = r - b
        t = b + (co >> 1)
        cg = g - t
        y = t + (cg >> 1)
        return np.stack([y, (co + 256) >> 1, (cg + 256) >> 1], 1).astype(np.uint8)
    v = x.to(torch.int32)
    r, g, b = v[:, 0], v[:, 1], v[:, 2]
    co = r - b
    t = b + (co >> 1)
    cg = g - t
    y = t + (cg >> 1)
    return torch.stack([y, (co + 256) >> 1, (cg + 256) >> 1], 1).to(torch.uint8)


def quantile_thresholds(x_u8, t, color="rgb"):
    """Per colour channel, T thresholds at the quantiles i/(T+1) of the training pixels
    (distributive thermometer, DWN, Bacellar et al. ICML 2024); strictly increasing in 1..255."""
    v = x_u8.numpy() if isinstance(x_u8, torch.Tensor) else x_u8
    if color == "ycocg":
        v = ycocg(v)
    out = []
    for c in range(3):
        q = np.quantile(v[:, c].reshape(-1)[::7], [i / (t + 1) for i in range(1, t + 1)])
        th, last = [], 0
        for val in q:
            val = int(np.ceil(val)) if np.ceil(val) > val else int(val) + 1   # bit = x >= th
            val = max(val, last + 1)
            th.append(min(val, 255 - (t - len(th) - 1)))
            last = th[-1]
        out.append(th)
    return out


class LearnThr(nn.Module):
    """Learnable thermometer thresholds (WARP logic networks, arXiv 2602.03527): per colour channel,
    Omega_i = sum_{j<=i} softplus(delta_j) (increasing), bit = x >= ceil(Omega_i) in the forward pass,
    gradient of sigmoid((x - Omega_i) / rho) (straight-through). Inference uses the integer ceil(Omega)."""

    def __init__(self, thr, rho=4.0):
        super().__init__()
        th = torch.tensor(thr, dtype=torch.float32)
        th = th.view(1, -1).repeat(3, 1) if th.dim() == 1 else th
        th = th - 0.5                                                # ceil(th - 0.5) = th: same bits at start
        d = torch.cat([th[:, :1], th[:, 1:] - th[:, :-1]], 1).clamp(min=0.5)
        self.delta = nn.Parameter(d + torch.log(-torch.expm1(-d)))   # softplus^-1
        self.rho = rho

    def omega(self):
        return torch.cumsum(F.softplus(self.delta), 1)               # 3,T

    def int_thr(self):
        return torch.ceil(self.omega()).clamp(1, 255).long().tolist()

    def forward(self, x_u8, color):
        if color == "ycocg":
            x_u8 = ycocg(x_u8)
        x = x_u8.float().unsqueeze(2)                                 # N,3,1,H,W
        om = self.omega().view(1, 3, -1, 1, 1)
        hard = (x >= torch.ceil(om).clamp(1, 255)).float()
        if not self.training:
            return hard.flatten(1, 2)
        soft = torch.sigmoid((x - om) / self.rho)
        return (hard + soft - soft.detach()).flatten(1, 2)


def encode(x_u8, thr, color="rgb"):
    """uint8 (N,3,H,W) -> float bits (N, 3*T, H, W); channel c*T + i = (x_c >= thr[c][i]).
    thr: T shared thresholds or 3 lists (one per colour channel); color 'ycocg' transforms first."""
    if color == "ycocg":
        x_u8 = ycocg(x_u8)
    th = torch.tensor(thr, dtype=torch.int16, device=x_u8.device)
    th = th.view(1, 1, -1, 1, 1) if th.dim() == 1 else th.view(1, 3, -1, 1, 1)
    bits = (x_u8.to(torch.int16).unsqueeze(2) >= th)              # N,3,T,H,W
    return bits.flatten(1, 2).float()


def pick(src, idx, c, hard, cand_w):
    """src (N, S, ...) ; idx (..., M) candidate source indices; c (..., M) logits or None.
    Returns (N, ..., ...) mixture of the candidates (or the argmax one when hard)."""
    if c is None:
        return src.index_select(1, idx[..., 0].reshape(-1))
    if hard:
        j = c.argmax(-1, keepdim=True)
        return src.index_select(1, idx.gather(-1, j).reshape(-1))
    m = idx.shape[-1]
    v = src.index_select(1, idx.reshape(-1))                       # N, (L*M), ...
    v = v.reshape(v.shape[0], -1, m, *v.shape[2:])                 # N, L, M, ...
    w = cand_w(c).to(v.dtype).reshape(1, -1, m, *([1] * (v.dim() - 3)))
    return (v * w).sum(2)


class TreeConv(nn.Module):
    """K depth-3 logic trees on a 3x3 window, no padding.

    Leaf j of tree k reads channel ch[k, j, m] at window position pos[k, j, m] = ky * 3 + kx,
    m = 0 .. M-1 candidates (M = 1: fixed wiring). With two_ch, the leaves of one tree come
    from 2 channels (paper sec. 3.4).
    Gates: 0..3 combine leaves (0,1) (2,3) (4,5) (6,7); 4 = (g0, g1); 5 = (g2, g3); 6 = (g4, g5).
    """

    def __init__(self, c_in, k, rng, gfn, cand=1, two_ch=True, share=1):
        super().__init__()
        assert k % share == 0
        ch = np.zeros((k, 8, cand), dtype=np.int64)
        pos = np.zeros((k, 8, cand), dtype=np.int64)
        for t in range(0, k, share):
            pool_ch = rng.choice(c_in, size=2, replace=False) if two_ch else np.arange(c_in)
            opts = [(c, p) for c in pool_ch for p in range(9)]
            for j in range(8):
                sel = rng.choice(len(opts), size=min(cand, len(opts)), replace=False)
                sel = np.resize(sel, cand)
                for m, s in enumerate(sel):
                    ch[t, j, m], pos[t, j, m] = opts[s]
            # share > 1: trees t .. t+share-1 read the same leaves (one wiring, several gate
            # sets); a time-multiplexed core can evaluate them on one physical tree
            ch[t:t + share], pos[t:t + share] = ch[t], pos[t]
        self.c_in, self.k, self.gfn, self.cand = c_in, k, gfn, cand
        self.register_buffer("ch", torch.from_numpy(ch))
        self.register_buffer("pos", torch.from_numpy(pos))
        z = gfn.init(k, 7)
        if share > 1:                         # break the symmetry of trees with one wiring
            z = z + torch.randn_like(z) * 0.5
        self.z = nn.Parameter(z)
        self.c = nn.Parameter(torch.randn(k // share, 8, cand) * 0.1) if cand > 1 else None
        self.share = share
        self.cand_w = lambda c: torch.softmax(c, -1)

    def leaves(self):
        """Exported (ch, pos) per leaf, shape (K, 8)."""
        if self.c is None:
            return self.ch[..., 0], self.pos[..., 0]
        j = self._c().argmax(-1, keepdim=True)
        return self.ch.gather(-1, j)[..., 0], self.pos.gather(-1, j)[..., 0]

    def _c(self):
        return None if self.c is None else self.c.repeat_interleave(self.share, 0)

    def forward(self, x, hard=False):
        n, c, h, w = x.shape
        ho, wo = h - 2, w - 2
        win = torch.stack([x[:, :, ky:ky + ho, kx:kx + wo] for ky in range(3) for kx in range(3)], 1)
        win = win.reshape(n, 9 * c, ho, wo)                       # index pos * C + ch
        idx = self.pos * c + self.ch                               # K,8,M
        leaf = pick(win, idx, self._c(), hard, self.cand_w).reshape(n, self.k, 8, ho, wo)
        wz = self.gfn.coef(self.z, hard).view(1, self.k, 7, 1, 1, 4)
        g1 = gate(leaf[:, :, 0::2], leaf[:, :, 1::2], wz[:, :, 0:4])    # N,K,4,ho,wo
        g2 = gate(g1[:, :, 0::2], g1[:, :, 1::2], wz[:, :, 4:6])        # N,K,2
        g3 = gate(g2[:, :, 0:1], g2[:, :, 1:2], wz[:, :, 6:7])          # N,K,1
        return g3[:, :, 0]


class LutFD(torch.autograd.Function):
    """Exact table lookup forward on the rounded leaves (output = table bit, straight-through);
    backward: table gradient by scatter, leaf gradient by finite difference
    p[idx with bit i = 1] - p[idx with bit i = 0] (DWN, Bacellar et al. ICML 2024). Uses
    O(N*K*H*W) memory instead of the O(N*K*2^n*H*W) of multilinear interpolation."""

    @staticmethod
    def forward(ctx, leaf, p):
        # leaf N,K,n,H,W in [0,1]; p K,2^n in [0,1]
        n = leaf.shape[2]
        k = p.shape[0]
        idx = torch.zeros(leaf.shape[0], k, *leaf.shape[3:], dtype=torch.int64, device=leaf.device)
        for i in range(n):
            idx |= (leaf[:, :, i] > 0.5).long() << i
        idx += (torch.arange(k, device=leaf.device) * (1 << n)).view(1, k, 1, 1)
        pf = p.reshape(-1)
        ctx.save_for_backward(idx.to(torch.int32), pf)
        ctx.n, ctx.shape, ctx.dtype = n, p.shape, leaf.dtype
        return (pf[idx] > 0.5).to(leaf.dtype)

    @staticmethod
    def backward(ctx, g):
        idx, pf = ctx.saved_tensors
        idx = idx.long()
        gp = torch.zeros_like(pf).index_add_(0, idx.reshape(-1), g.reshape(-1).to(pf.dtype))
        gl = torch.stack([g * (pf[idx | (1 << i)] - pf[idx & ~(1 << i)]).to(g.dtype)
                          for i in range(ctx.n)], 2)
        return gl, gp.view(ctx.shape)


class LutConv(nn.Module):
    """K kernels on a 3x3 window, no padding; kernel = 2 learnable n-input LUT nodes (n leaves each)
    combined by one 2-input gate. A LUT node is one FPGA LUT6 (n = 6), so the kernel costs about
    the 3 LUTs of a depth-3 gate tree but each node can be any n-input Boolean function
    (DWN, Bacellar et al. ICML 2024; LUT nodes in BitLogic, arXiv 2602.07400).
    Node relaxation: multilinear interpolation of sigmoid(truth table) (exact for 0/1 inputs).
    Leaves: 2n distinct (channel, position) pairs from 2 channels (two_ch) or from all channels."""

    def __init__(self, c_in, k, rng, gfn, n=6, two_ch=True, res=3.0, mode="fd"):
        super().__init__()
        ch = np.zeros((k, 2 * n), dtype=np.int64)
        pos = np.zeros((k, 2 * n), dtype=np.int64)
        for t in range(k):
            pool_ch = rng.choice(c_in, size=2, replace=False) if two_ch else np.arange(c_in)
            opts = [(c, p) for c in pool_ch for p in range(9)]
            sel = rng.choice(len(opts), size=2 * n, replace=len(opts) < 2 * n)
            for j, sidx in enumerate(sel):
                ch[t, j], pos[t, j] = opts[sidx]
        self.c_in, self.k, self.n, self.gfn, self.mode = c_in, k, n, gfn, mode
        self.register_buffer("ch", torch.from_numpy(ch))
        self.register_buffer("pos", torch.from_numpy(pos))
        bit0 = (torch.arange(2 ** n) & 1).float() * 2 - 1           # init: node = its leaf 0
        if mode == "fd":                                            # table values in [-1, 1]
            self.tt = nn.Parameter(bit0.view(1, 1, -1) * 0.5 + (torch.rand(k, 2, 2 ** n) - 0.5) * 0.5)
        else:                                                       # sigmoid logits
            self.tt = nn.Parameter(bit0.view(1, 1, -1) * res + torch.randn(k, 2, 2 ** n) * 0.5)
        self.z = nn.Parameter(gfn.init(k))                          # root gate (init: node 0)

    def _node(self, leaf, p):
        """leaf N,K,n,H,W in [0,1]; p K,2^n (entry e = sum bit_i << i) -> N,K,H,W."""
        t = p.to(leaf.dtype).view(1, self.k, -1, 1, 1)
        for i in range(self.n - 1, -1, -1):                         # contract the top bit first
            h = t.shape[2] // 2
            x = leaf[:, :, i:i + 1]
            t = t[:, :, :h] * (1 - x) + t[:, :, h:] * x
        return t[:, :, 0]

    def forward(self, x, hard=False):
        nb, c, h, w = x.shape
        ho, wo = h - 2, w - 2
        win = torch.stack([x[:, :, ky:ky + ho, kx:kx + wo] for ky in range(3) for kx in range(3)], 1)
        win = win.reshape(nb, 9 * c, ho, wo)
        leaf = win.index_select(1, (self.pos * c + self.ch).reshape(-1)).reshape(nb, self.k, 2, self.n, ho, wo)
        if hard:
            idx = sum(leaf[:, :, :, i].long() << i for i in range(self.n))          # N,K,2,H,W
            tab = (self.tt > 0).to(x.dtype)                                         # K,2,2^n
            a = tab[:, 0].view(1, self.k, -1, 1, 1).expand(nb, -1, -1, ho, wo).gather(2, idx[:, :, 0:1])[:, :, 0]
            b = tab[:, 1].view(1, self.k, -1, 1, 1).expand(nb, -1, -1, ho, wo).gather(2, idx[:, :, 1:2])[:, :, 0]
        elif self.mode == "fd":
            if self.training:
                with torch.no_grad():
                    self.tt.clamp_(-1, 1)
            p = (self.tt.float().clamp(-1, 1) + 1) / 2
            a = LutFD.apply(leaf[:, :, 0], p[:, 0])
            b = LutFD.apply(leaf[:, :, 1], p[:, 1])
        else:
            p = torch.sigmoid(self.tt)
            a = self._node(leaf[:, :, 0], p[:, 0])
            b = self._node(leaf[:, :, 1], p[:, 1])
        wz = self.gfn.coef(self.z, hard).view(1, self.k, 1, 1, 4)
        return gate(a, b, wz)


class GateLayer(nn.Module):
    """n_out 2-input gates on n_in inputs. Input a/b of gate i chooses 1 of M candidates;
    candidate 0 is the fixed random wiring of difflogic (every input used).

    phases = P > 1 (head sharing): the layer has P x n_out logical gates; gate (p, i) of every
    phase p uses the same wires a_i, b_i and its own gate type. The first head layer reads the
    flattened features (same for all phases), a later layer reads the outputs of its own phase,
    so the P phases form P sub-heads with one wiring: a time-multiplexed core can evaluate them
    one after the other on n_out physical gates and add their class counts."""

    def __init__(self, n_in, n_out, rng, gfn, cand=1, phases=1):
        super().__init__()
        assert cand == 1 or phases == 1, "learnable head wiring and head sharing are not combined"
        perm = np.concatenate([rng.permutation(n_in) for _ in range(math.ceil(2 * n_out / n_in))])
        ia = np.zeros((n_out, cand), dtype=np.int64)
        ib = np.zeros((n_out, cand), dtype=np.int64)
        ia[:, 0], ib[:, 0] = perm[:n_out], perm[n_out:2 * n_out]
        if cand > 1:
            ia[:, 1:] = rng.integers(0, n_in, (n_out, cand - 1))
            ib[:, 1:] = rng.integers(0, n_in, (n_out, cand - 1))
        self.gfn, self.cand, self.phases, self.n_in, self.n_out = gfn, cand, phases, n_in, n_out
        self.register_buffer("ia", torch.from_numpy(ia))
        self.register_buffer("ib", torch.from_numpy(ib))
        if phases == 1:
            self.z = nn.Parameter(gfn.init(n_out))
        else:
            z = gfn.init(phases, n_out)
            self.z = nn.Parameter(z + torch.randn_like(z) * 0.5)   # break the symmetry of the phases
        if cand > 1:
            c = torch.randn(n_out, 2, cand) * 0.1
            c[:, :, 0] += 1.0                                       # prefer the difflogic wire
            self.c = nn.Parameter(c)
        else:
            self.c = None
        self.cand_w = lambda c: torch.softmax(c, -1)

    def wires(self):
        if self.c is None:
            return self.ia[:, 0], self.ib[:, 0]
        j = self.c.argmax(-1)
        return self.ia.gather(1, j[:, :1])[:, 0], self.ib.gather(1, j[:, 1:])[:, 0]

    def forward(self, x, hard=False):
        if self.phases == 1:
            ca = None if self.c is None else self.c[:, 0]
            cb = None if self.c is None else self.c[:, 1]
            a = pick(x, self.ia, ca, hard, self.cand_w)
            b = pick(x, self.ib, cb, hard, self.cand_w)
            return gate(a, b, self.gfn.coef(self.z, hard))
        w = self.gfn.coef(self.z, hard).unsqueeze(0)               # 1, P, n_out, 4
        if x.dim() == 2:                                            # first head layer
            a = x.index_select(1, self.ia[:, 0]).unsqueeze(1)       # N, 1, n_out
            b = x.index_select(1, self.ib[:, 0]).unsqueeze(1)
        else:                                                       # N, P, n_in: own phase
            a = x.index_select(2, self.ia[:, 0])
            b = x.index_select(2, self.ib[:, 0])
        return gate(a, b, w)                                        # N, P, n_out


class LGN(nn.Module):
    def __init__(self, t=7, ks=(64, 128, 256), head=(2048, 1024), tau=10.0, seed=2027,
                 param="raw", sampling="soft", gtemp=1.0, cand_conv=1, cand_head=1, two_ch=True,
                 res=None, share=1, head_share=1, color="rgb", thr=None, node="tree", lut_n=6, lut_mode="fd", pad=False, thr_learn=False, wire="random"):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.thr = thr if thr is not None else thresholds(t)
        self.color = color
        self.learn_thr = LearnThr(self.thr) if thr_learn else None
        self.cfg = {"t": t, "ks": list(ks), "head": list(head), "tau": tau, "seed": seed,
                    "param": param, "sampling": sampling, "gtemp": gtemp,
                    "cand_conv": cand_conv, "cand_head": cand_head, "two_ch": two_ch, "res": res,
                    "share": share, "head_share": head_share,
                    "color": color, "thr": self.thr, "node": node, "lut_n": lut_n, "lut_mode": lut_mode,
                    "pad": pad, "thr_learn": thr_learn, "wire": wire}
        self.gfn = GateFn(param, sampling, gtemp, res)
        c = 3 * t
        self.convs = nn.ModuleList()
        for k in ks:
            if node == "lut":
                assert share == 1 and cand_conv == 1, "LUT kernels: no shared or learnable wiring yet"
                self.convs.append(LutConv(c, k, rng, self.gfn, lut_n, two_ch, mode=lut_mode))
            else:
                self.convs.append(TreeConv(c, k, rng, self.gfn, cand_conv, two_ch, share))
            c = k
        self.pad = pad
        hw = 32
        for _ in ks:
            hw = (hw + (2 if pad else 0) - 2) // 2                # 3x3 conv (zero padding or none), pool 2x2
        assert hw == 2, f"the head needs 2x2 pixels after the last pool, got {hw}x{hw} (3 blocks, or 4 with --pad)"
        n = 4 * ks[-1]                                            # 2x2 pixels after the last pool
        self.head = nn.ModuleList()
        for m in head:
            self.head.append(GateLayer(n, m, rng, self.gfn, cand_head, head_share))
            n = m
        assert n % 4 == 0
        if wire == "hash":                    # wiring the chip regenerates (python/l02_wire.py)
            import l02_wire
            assert node == "tree" and cand_conv == 1 and cand_head == 1 and share == 1 and head_share == 1
            assert two_ch, "hash wiring: trees read 2 channels"
            for b, conv in enumerate(self.convs):
                ch, pos = l02_wire.tree_wiring(conv.c_in, conv.k, l02_wire.seed16(seed, b))
                conv.ch.copy_(torch.from_numpy(ch)[..., None])
                conv.pos.copy_(torch.from_numpy(pos)[..., None])
            for l, layer in enumerate(self.head):
                a, b = l02_wire.head_wiring(layer.n_in, layer.n_out, l02_wire.seed16(seed, len(ks) + l))
                layer.ia.copy_(torch.from_numpy(a)[:, None])
                layer.ib.copy_(torch.from_numpy(b)[:, None])
        self.head_share = head_share
        self.g = n // 4 * head_share                               # logical bits per class
        self.tau = tau
        self.ckpt_blocks = False
        self.act_dtype = torch.float32           # bf16 halves memory traffic on the GPU
        self.hard_dtype = torch.float32          # hard values are 0/1 and the gate coefficients small
                                                 # integers: bf16 is exact and halves the memory

    @staticmethod
    def from_cfg(cfg):
        keys = ["t", "ks", "head", "tau", "seed", "param", "sampling", "gtemp",
                "cand_conv", "cand_head", "two_ch", "res", "share", "head_share", "color", "thr",
                "node", "lut_n", "lut_mode", "pad", "thr_learn", "wire"]
        return LGN(**{k: cfg[k] for k in keys if k in cfg})

    def load_state(self, state):
        """Load a state dict; v1 checkpoints (wiring without a candidate axis) are reshaped."""
        own = self.state_dict()
        fixed = {}
        for k, v in state.items():
            if k in own and v.dim() + 1 == own[k].dim() and own[k].shape[-1] == 1:
                v = v.unsqueeze(-1)
            fixed[k] = v
        self.load_state_dict(fixed)

    def _block(self, conv, x, hard):
        if self.pad:
            x = F.pad(x, (1, 1, 1, 1))                           # zero padding: output size = input size
        return F.max_pool2d(conv(x, hard), 2)                    # OR pool = max t-conorm

    def forward(self, x_u8, hard=False):
        if self.learn_thr is not None:
            x = self.learn_thr(x_u8, self.color)
        else:
            x = encode(x_u8, self.thr, self.color)
        x = x.to(self.act_dtype if not hard else self.hard_dtype)
        for conv in self.convs:
            if self.ckpt_blocks and self.training and not hard:
                x = checkpoint(self._block, conv, x, hard, use_reentrant=False)
            else:
                x = self._block(conv, x, hard)
        x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)       # pixel-major: p * K3 + k
        for layer in self.head:
            x = layer(x, hard)
        if x.dim() == 3:                                         # head sharing: N, P, n_last
            return x.float().view(x.shape[0], x.shape[1], 4, -1).sum((1, 3))
        return x.float().view(-1, 4, self.g).sum(-1)             # class counts (popcount)

    def stats(self):
        """Fraction of pass-through gates (a or b) per layer, of the hard network."""
        return [round(self.gfn.passthrough(m.z), 3) for m in list(self.convs) + list(self.head)
                if m.z.shape[-1] == self.gfn.n]


def augment(x):
    """Per image: random horizontal flip and random 32x32 crop of the 4-pixel reflect-padded image."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    p = F.pad(x.float(), (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (n,), device=x.device)
    dx = torch.randint(0, 9, (n,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (dy.view(n, 1) + ar.view(1, 32)).view(n, 1, 32, 1).expand(n, 3, 32, 40)
    p = p.gather(2, rows)
    cols = (dx.view(n, 1) + ar.view(1, 32)).view(n, 1, 1, 32).expand(n, 3, 32, 32)
    return p.gather(3, cols).round().to(torch.uint8)


@torch.no_grad()
def accuracy(model, x, y, device, bs=100):
    model.eval()
    ok = 0
    for i in range(0, len(x), bs):
        cnt = model(x[i:i + bs].to(device), hard=True)
        ok += (cnt.argmax(1).cpu() == y[i:i + bs]).sum().item()  # first max = smallest index
    return ok / len(x)


def load_teacher(path, device):
    tk = torch.load(path, map_location="cpu", weights_only=False)
    if tk.get("arch", "cnn4") == "cnn4":
        from model import Cnn4
        t = Cnn4(tk["width_mult"], tk["mean"], tk["std"])
    else:
        from l02_teacher import build
        t = build(tk["arch"], tk.get("width", 64))
    t.load_state_dict(tk["state_dict"])
    t.to(device).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t, tk.get("val_acc", tk.get("val", 0.0))


def extra_images():
    """The 30,000 CIFAR-10 training images of the 6 classes that are not in the task (uint8 NCHW)."""
    from torchvision.datasets import CIFAR10
    from data import ROOT as DROOT, CIFAR_TO_SPEC
    tr = CIFAR10(root=DROOT, train=True, download=True)
    keep = ~np.isin(np.array(tr.targets), list(CIFAR_TO_SPEC))
    return torch.from_numpy(tr.data[keep]).permute(0, 3, 1, 2).contiguous()


def train(args):
    from data import load_splits
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device
    if dev == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    s = load_splits()
    (xtr, ytr), (xva, yva), (xte, yte) = s["train"], s["val"], s["test"]
    if args.subset:
        xtr, ytr = xtr[:args.subset], ytr[:args.subset]
    thr = quantile_thresholds(xtr, args.t, args.color) if args.thr in ("quantile", "learn") else None
    model = LGN(args.t, args.k, args.head, args.tau, args.seed, args.param, args.sampling,
                args.gtemp, args.cand_conv, args.cand_head, not args.any_ch, args.res,
                args.share, args.head_share, args.color, thr, args.node, args.lut_n, args.lut_mode, args.pad, args.thr == "learn", args.wire).to(dev)
    model.ckpt_blocks = args.ckpt_blocks
    model.act_dtype = {"none": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.half]
    if dev.startswith("cuda") and args.half == "bf16":
        model.hard_dtype = torch.bfloat16
    zs = [p for n, p in model.named_parameters() if n.endswith(".z") or n.endswith(".tt")]
    cs = [p for n, p in model.named_parameters() if n.endswith(".c")]
    groups = [{"params": zs, "weight_decay": args.wd}]
    if model.learn_thr is not None:
        groups.append({"params": [model.learn_thr.delta], "weight_decay": 0.0, "lr": args.lr * args.thr_lr})
    if cs:
        groups.append({"params": cs, "weight_decay": 0.0, "lr": args.lr * args.conn_lr})
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps = args.epochs * math.ceil(len(xtr) / args.bs)
    warm = min(steps // 20, 500) if args.cosine else 0
    sched = None
    if args.cosine:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: min(1.0, (i + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    teacher = None
    xex = None
    if args.teacher:
        teacher, tva = load_teacher(args.teacher, dev)
        print(f"teacher {args.teacher} (val {tva:.4f}), alpha {args.kd_alpha}, T {args.kd_t}, "
              f"extra {args.kd_extra}")
        if args.kd_extra > 0:
            xex = extra_images()
    xtr_d, ytr_d = xtr.to(dev), ytr.to(dev)
    xex_d = xex.to(dev) if xex is not None else None
    print(f"L02 config {model.cfg}, gates: conv {sum(7 * k for k in args.k)} per pixel, "
          f"head {sum(args.head)}, device {dev}, params {sum(p.numel() for p in model.parameters())}",
          flush=True)
    if args.pad and args.node == "tree" and len(args.k) == 4:   # will it fit the BRAM-programmed core?
        import l02p_pack
        need = {par: l02p_pack.fit(args.k, args.head, args.t, args.wire, par) for par in (1, 2)}
        print(f"L02-P on the XC7S25 (Vivado-style count, 45 RAMB36): PAR 1 needs {need[1]:g}, PAR 2 {need[2]:g}"
              + ("; hash wiring is not in the L02-P RTL yet" if args.wire == "hash" else "")
              + ("; 3 head layers are not in the L02-P RTL yet" if len(args.head) != 2 else ""), flush=True)
        if need[1] > l02p_pack.XC7S25_BRAM36 and not args.no_fit_check:
            sys.exit(f"L02_TOO_BIG: this network needs {need[1]:g} RAMB36 even with one engine; the XC7S25 has "
                     f"{l02p_pack.XC7S25_BRAM36}. Use a smaller --k / --head, --wire hash, or --no-fit-check.")
    best, hist, start = -1.0, [], 1
    last = args.ckpt.replace(".pt", "_last.pt")                 # state after the last full epoch
    if args.resume and os.path.exists(last):
        lk = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(lk["state"])
        opt.load_state_dict(lk["opt"])
        if sched is not None:
            sched.load_state_dict(lk["sched"])
        best, hist, start = lk["best"], lk["hist"], lk["epoch"] + 1
        torch.set_rng_state(lk["rng"])
        if lk["cuda_rng"] is not None and dev.startswith("cuda"):
            torch.cuda.set_rng_state(lk["cuda_rng"])
        print(f"resumed from {last}: epoch {lk['epoch']} done, best val(hard) {best * 100:.2f}%", flush=True)
    nex = int(args.kd_extra * args.bs)
    for ep in range(start, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr), device=dev)
        loss_sum, nb = 0.0, 0
        for i in range(0, len(xtr), args.bs):
            b = perm[i:i + args.bs]
            xb, yb = xtr_d[b], ytr_d[b]
            if xex_d is not None:
                xb = torch.cat([xb, xex_d[torch.randint(0, len(xex_d), (nex,), device=dev)]])
            if args.aug:
                xb = augment(xb)
            cnt = model(xb)
            logit = cnt / model.tau
            nl = len(yb)
            loss = F.cross_entropy(logit[:nl], yb, label_smoothing=args.ls)
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.startswith("cuda")):
                    tl = teacher(xb.float() / 255.0).float()
                kd = F.kl_div(F.log_softmax(logit / args.kd_t, 1), F.softmax(tl / args.kd_t, 1),
                              reduction="batchmean") * args.kd_t ** 2
                loss = (1 - args.kd_alpha) * loss + args.kd_alpha * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            loss_sum += loss.item()
            nb += 1
        va = accuracy(model, xva, yva, dev, args.eval_bs)
        hist.append({"epoch": ep, "loss": loss_sum / nb, "val_hard": va, "s": time.time() - t0,
                     "pass": model.stats()})
        tag = ""
        if va > best:
            best = va
            torch.save({"cfg": model.cfg, "state": model.state_dict(), "epoch": ep, "val": va}, args.ckpt)
            tag = " *"
        if ep % args.print_every == 0 or tag or ep == args.epochs:
            print(f"epoch {ep:3d} loss {hist[-1]['loss']:.4f} val(hard) {va * 100:.2f}% "
                  f"{hist[-1]['s']:.0f}s pass-through {hist[-1]['pass']}{tag}", flush=True)
        if args.resume:                       # written to a temporary file first: Ctrl+C cannot break it
            torch.save({"state": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict() if sched is not None else None, "epoch": ep,
                        "best": best, "hist": hist, "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if dev.startswith("cuda") else None},
                       last + ".tmp")
            os.replace(last + ".tmp", last)
    ck = torch.load(args.ckpt, map_location=dev)
    model.load_state_dict(ck["state"])
    te = accuracy(model, xte, yte, dev, args.eval_bs)
    print(f"best epoch {ck['epoch']}: val(hard) {ck['val'] * 100:.2f}%, test(hard) {te * 100:.2f}%")
    with open(args.ckpt.replace(".pt", "_hist.json"), "w") as f:
        json.dump({"cfg": model.cfg, "args": vars(args), "hist": hist, "best_epoch": ck["epoch"],
                   "val_hard": ck["val"], "test_hard": te}, f, indent=1)
    if os.path.exists(last):
        os.remove(last)
    print(f"RESULT val {ck['val'] * 100:.2f} test {te * 100:.2f} ckpt {args.ckpt}")
    print("L02_TRAIN_DONE")


def export(args):
    """Hard network -> JSON (thresholds, tree leaves and gates, head connections and gates)."""
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["cfg"]
    model = LGN.from_cfg(cfg)
    model.load_state(ck["state"])
    thr = model.learn_thr.int_thr() if model.learn_thr is not None else model.thr
    d = {"cfg": cfg, "thr": thr, "g": model.g, "convs": [], "head": [],
         "note": "gate order = difflogic (0 false, 1 and, ..., 15 true); see python/l02_golden.py"}
    gfn = model.gfn
    d["color"] = model.color
    d["pad"] = model.pad
    for conv in model.convs:
        if isinstance(conv, LutConv):
            bits = (conv.tt > 0).long()                                       # K,2,2^n
            w = [1 << e for e in range(2 ** conv.n)]                         # Python ints (no int64 overflow)
            tt = [[sum(wi for wi, bi in zip(w, bits[k, j].tolist()) if bi) for j in range(2)]
                  for k in range(conv.k)]
            d["convs"].append({"kind": "lut", "n": conv.n, "c_in": conv.c_in, "k": conv.k,
                               "ch": conv.ch.tolist(), "pos": conv.pos.tolist(), "tt": tt,
                               "op": gfn.ids(conv.z).tolist()})
            continue
        ch, pos = conv.leaves()
        d["convs"].append({"c_in": conv.c_in, "k": conv.k, "ch": ch.tolist(),
                           "pos": pos.tolist(), "op": gfn.ids(conv.z).tolist()})
    P = model.head_share
    prev_m = None
    for li, layer in enumerate(model.head):
        a, b = layer.wires()
        a, b, op = a.tolist(), b.tolist(), gfn.ids(layer.z).reshape(-1).tolist()
        if P > 1:                     # logical gate p*m + j (phase-major), wires inside phase p
            m = layer.n_out
            off = [p * prev_m if li > 0 else 0 for p in range(P)]
            a = [off[p] + a[j] for p in range(P) for j in range(m)]
            b = [off[p] + b[j] for p in range(P) for j in range(m)]
            if li == len(model.head) - 1:          # group sum: class-major blocks of P*m/4 bits
                q = m // 4
                order = [p * m + c * q + r for c in range(4) for p in range(P) for r in range(q)]
                a, b, op = [a[i] for i in order], [b[i] for i in order], [op[i] for i in order]
            prev_m = m
        d["head"].append({"a": a, "b": b, "op": op})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(d, f, separators=(",", ":"))
    print(f"exported epoch {ck['epoch']} (val {ck['val'] * 100:.2f}%) to {args.out}")
    print("L02_EXPORT_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.002)
    ap.add_argument("--t", type=int, default=7, help="thresholds per colour channel")
    ap.add_argument("--k", type=int, nargs="+", default=[64, 128, 256], help="trees per conv block (3 blocks, or 4 with --pad)")
    ap.add_argument("--head", type=int, nargs="+", default=[2048, 1024], help="gate layer widths")
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--no-aug", dest="aug", action="store_false")
    ap.add_argument("--param", choices=["raw", "light"], default="raw")
    ap.add_argument("--sampling", choices=["soft", "gumbel", "hard"], default="soft")
    ap.add_argument("--gtemp", type=float, default=1.0, help="Gumbel / straight-through temperature")
    ap.add_argument("--cand-conv", type=int, default=1, help="candidate wires per tree leaf (1 = fixed)")
    ap.add_argument("--cand-head", type=int, default=1, help="candidate wires per head gate input")
    ap.add_argument("--conn-lr", type=float, default=1.0, help="wiring logits lr = lr * conn_lr")
    ap.add_argument("--res", type=float, default=None,
                    help="residual init strength (raw: z_A, default 5; light: +-logit, default 3)")
    ap.add_argument("--share", type=int, default=1,
                    help="groups of S trees share one wiring (S gate sets per physical tree)")
    ap.add_argument("--head-share", type=int, default=1,
                    help="P sub-heads with one wiring (--head gives the widths of one phase)")
    ap.add_argument("--color", choices=["rgb", "ycocg"], default="rgb", help="colour transform before the thermometer")
    ap.add_argument("--thr", choices=["uniform", "quantile", "learn"], default="uniform",
                    help="thresholds: equally spaced, per channel at the data quantiles, or learned "
                         "from the quantiles (integer at export)")
    ap.add_argument("--thr-lr", type=float, default=10.0, help="learned thresholds: lr = lr * thr_lr")
    ap.add_argument("--node", choices=["tree", "lut"], default="tree",
                    help="conv kernel: depth-3 tree of 2-input gates, or 2 LUT-n nodes + 1 gate")
    ap.add_argument("--lut-n", type=int, default=6, help="LUT node inputs (6 = one FPGA LUT6)")
    ap.add_argument("--lut-mode", choices=["fd", "ml"], default="fd",
                    help="LUT training: fd = exact lookup + finite-difference gradient (DWN, cheap), "
                         "ml = multilinear interpolation (exact relaxation, 2^n x memory)")
    ap.add_argument("--no-fit-check", action="store_true",
                    help="train even if the padded network does not fit L02-P on the XC7S25 (45 RAMB36)")
    ap.add_argument("--resume", action="store_true",
                    help="save the full training state after every epoch (<ckpt>_last.pt) and, if that "
                         "file exists, continue from it: stop with Ctrl+C, run the same command again")
    ap.add_argument("--wire", choices=["random", "hash"], default="random",
                    help="hash: wiring from python/l02_wire.py, which the BRAM-programmed core can "
                         "regenerate instead of storing (head sizes powers of 2)")
    ap.add_argument("--pad", action="store_true",
                    help="zero-padded 3x3 kernels (give 4 blocks with --k: 32 -> 16 -> 8 -> 4 -> 2, as the paper)")
    ap.add_argument("--any-ch", action="store_true", help="tree leaves from any channel (not 2)")
    ap.add_argument("--teacher", default="", help="float CNN checkpoint for distillation")
    ap.add_argument("--kd-alpha", type=float, default=0.7)
    ap.add_argument("--kd-t", type=float, default=4.0)
    ap.add_argument("--kd-extra", type=float, default=0.0, help="extra unlabelled images per batch (x bs)")
    ap.add_argument("--ls", type=float, default=0.0, help="label smoothing")
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--ckpt-blocks", action="store_true", help="recompute conv blocks in backward (less memory)")
    ap.add_argument("--half", choices=["none", "bf16", "fp16"], default="none",
                    help="activation precision during training (evaluation is always exact 0/1)")
    ap.add_argument("--eval-bs", type=int, default=100, help="images per evaluation batch (GPU memory)")
    ap.add_argument("--subset", type=int, default=0, help="use only the first N training images")
    ap.add_argument("--print-every", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default=EXPORT)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else export(args)


if __name__ == "__main__":
    main()
