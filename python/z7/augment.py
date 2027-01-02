"""GPU augmentation for Z7: horizontal flip, small shifts, optional light AugMix.

No RandAugment / CutMix (the task notes that tiny networks lose accuracy with strong augmentation).
All functions take float images in [0, 1], shape N,3,32,32, on any device.
"""

import math

import torch
import torch.nn.functional as F


def flip_shift(x, shift=4):
    """Random horizontal flip and a random translation of up to +-shift pixels (zero border)."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(3), x)
    if shift <= 0:
        return x
    xp = F.pad(x, (shift, shift, shift, shift))
    i = torch.randint(0, 2 * shift + 1, (n,), device=x.device)
    j = torch.randint(0, 2 * shift + 1, (n,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (i.view(n, 1) + ar.view(1, 32)).view(n, 1, 32, 1)
    cols = (j.view(n, 1) + ar.view(1, 32)).view(n, 1, 1, 32)
    return xp[torch.arange(n, device=x.device).view(n, 1, 1, 1),
              torch.arange(3, device=x.device).view(1, 3, 1, 1), rows, cols]


# ---- light AugMix (Hendrycks et al. 2020): mix of short chains of mild ops ---------------------
def _affine(x, theta):
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def _op(x, k, sev):
    n, dev = x.shape[0], x.device
    r = (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * sev       # in [-sev, sev]
    eye = torch.eye(2, 3, device=dev).unsqueeze(0).repeat(n, 1, 1)
    if k == 0:                                                     # brightness
        return (x * (1 + 0.4 * r)).clamp(0, 1)
    if k == 1:                                                     # contrast
        m = x.mean((1, 2, 3), keepdim=True)
        return ((x - m) * (1 + 0.5 * r) + m).clamp(0, 1)
    if k == 2:                                                     # saturation
        g = x.mean(1, keepdim=True)
        return ((x - g) * (1 + 0.6 * r) + g).clamp(0, 1)
    if k == 3:                                                     # posterize to 4..6 bits
        b = 6 - int(round(2 * sev * torch.rand(1).item()))
        q = 2 ** b - 1
        return torch.round(x * q) / q
    if k == 4:                                                     # autocontrast
        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        return ((x - lo) / (hi - lo).clamp_min(1e-3)).clamp(0, 1)
    if k == 5:                                                     # rotate up to 15 deg * sev
        a = r.view(n) * math.radians(15)
        eye[:, 0, 0], eye[:, 0, 1] = torch.cos(a), -torch.sin(a)
        eye[:, 1, 0], eye[:, 1, 1] = torch.sin(a), torch.cos(a)
        return _affine(x, eye)
    if k == 6:                                                     # shear x
        eye[:, 0, 1] = r.view(n) * 0.2
        return _affine(x, eye)
    if k == 7:                                                     # blur (camera defocus)
        w = torch.tensor([1.0, 2.0, 1.0], device=dev)
        w = (w[:, None] * w[None, :]) / 16
        y = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), w.view(1, 1, 3, 3).repeat(3, 1, 1, 1), groups=3)
        return torch.lerp(x, y, (r.abs() * 2).clamp(0, 1))
    raise ValueError(k)


def augmix(x, severity=0.5, width=3, depth=(1, 3), alpha=1.0):
    """Light AugMix: `width` chains of 1..3 random ops, Dirichlet mix, Beta mix with the input."""
    n, dev = x.shape[0], x.device
    ws = torch.distributions.Dirichlet(torch.full((width,), alpha, device=dev)).sample((n,))
    m = torch.distributions.Beta(torch.tensor(alpha, device=dev), torch.tensor(alpha, device=dev)).sample((n,))
    mix = torch.zeros_like(x)
    for i in range(width):
        y = x
        for _ in range(int(torch.randint(depth[0], depth[1] + 1, (1,)).item())):
            y = _op(y, int(torch.randint(0, 8, (1,)).item()), severity)
        mix = mix + ws[:, i].view(n, 1, 1, 1) * y
    m = m.view(n, 1, 1, 1)
    return (m * x + (1 - m) * mix).clamp(0, 1)


def train_view(x, shift=4, augmix_p=0.0, severity=0.5):
    """Training augmentation used by every Z7 stage."""
    x = flip_shift(x, shift)
    if augmix_p > 0:
        sel = torch.rand(x.shape[0], device=x.device) < augmix_p
        if sel.any():
            x = x.clone()
            x[sel] = augmix(x[sel], severity)
    return x
