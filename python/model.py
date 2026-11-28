"""M01 - Baseline CNN following spec section 2 (no padding, pool 2x2 stride 2).

conv1 3->8, pool, conv2 8->16, pool (13->6, last row/column dropped), conv3 16->32, pool,
fc 128->4.  width_mult scales the channel counts (1 or 2).
BatchNorm is placed BEFORE ReLU so it can be folded into the conv layers in M02.  Input
normalization (x/255, subtract mean, divide by std) is a fixed layer inside the model so
it can be folded into the conv1 bias (spec section 3).
"""

import sys

import torch
import torch.nn as nn


class Cnn4(nn.Module):
    def __init__(self, width_mult=1, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)):
        super().__init__()
        c1, c2, c3 = 8 * width_mult, 16 * width_mult, 32 * width_mult
        self.width_mult = width_mult
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.conv1 = nn.Conv2d(3, c1, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, 3, bias=False)
        self.bn3 = nn.BatchNorm2d(c3)
        self.pool = nn.MaxPool2d(2, 2)          # ceil_mode=False: 13 -> 6
        self.fc = nn.Linear(c3 * 2 * 2, 4)

    def forward(self, x, trace=None):
        """x: float [0,1] N,3,32,32. trace: list that records the shape of each layer."""
        def rec(name, t):
            if trace is not None:
                trace.append((name, tuple(t.shape[1:])))
        x = (x - self.mean) / self.std
        x = torch.relu(self.bn1(self.conv1(x))); rec("conv1", x)
        x = self.pool(x); rec("pool1", x)
        x = torch.relu(self.bn2(self.conv2(x))); rec("conv2", x)
        x = self.pool(x); rec("pool2", x)
        x = torch.relu(self.bn3(self.conv3(x))); rec("conv3", x)
        x = self.pool(x); rec("pool3", x)
        x = self.fc(torch.flatten(x, 1)); rec("fc", x)
        return x


def count_weights(m):
    w = sum(p.numel() for n, p in m.named_parameters() if n.endswith("weight")
            and (n.startswith("conv") or n.startswith("fc")))
    b = sum(p.numel() for n, p in m.named_parameters() if n == "fc.bias")
    return w, b


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for wm in (1, 2):
        m = Cnn4(wm).eval()
        tr = []
        with torch.no_grad():
            m(torch.zeros(1, 3, 32, 32), trace=tr)
        print(f"width_mult={wm}")
        for n, s in tr:
            print(f"  {n:6s} -> {s[1]}x{s[2]}x{s[0]}" if len(s) == 3 else f"  {n:6s} -> {s[0]}")
        w, b = count_weights(m)
        print(f"  conv+fc weights = {w:,}; fc bias = {b}; BN: "
              f"{sum(p.numel() for n, p in m.named_parameters() if 'bn' in n):,} parameters (folded into conv in M02)")
    w1, _ = count_weights(Cnn4(1))
    assert w1 == 6488, w1
    print("MODEL_OK: width_mult=1 has 6488 weights")


if __name__ == "__main__":
    main()
