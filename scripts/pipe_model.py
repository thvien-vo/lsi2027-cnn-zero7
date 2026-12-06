"""Cycle model (estimate) of the conv3x3 chain, used for the M04 architecture choice.

conv3x3 follows the RTL timing of rtl/conv3x3.v:
  - a pixel that does not complete a window takes one accept cycle;
  - a window pixel: accept (t), win_valid (t+1), then G*K issue cycles from t+2; a group starts
    only when the output FIFO has >= P free entries (credit), FIFO depth 2P;
  - the P sums of a group reach the FIFO one byte per cycle, 8..8+P-1 cycles after the last issue.
Gather (byte stream -> pixel): one pixel register. maxpool2x2: one output register.
fc_argmax: a fixed 1,024 + 11 cycles per frame (1,035 measured for fc_argmax of branch m04-core).

Usage:
  python scripts/pipe_model.py            # check the model against the 5 M03 measurements, then
                                          # estimate the compute cycles of the streaming chain (A)
Exit code 1 if a single-layer result differs from the M03 measurement.
"""

import sys
from collections import deque

FC_CYCLES = 1035
# (H, W, C_IN, C_OUT, P) -> cycles measured by tb/test_conv3x3.py (reports/sim_conv3x3_*.log)
M03_MEASURED = {
    (32, 32, 3, 16, 8): 50540,
    (15, 15, 16, 32, 8): 97754,
    (6, 6, 32, 64, 8): 36932,
    (32, 32, 3, 16, 1): 390733,
    (6, 6, 32, 64, 32): 9308,
}


class Conv:
    def __init__(self, h, w, cin, cout, p):
        self.w, self.p = w, p
        self.k_len, self.groups = 9 * cin, cout // p
        self.row = self.col = 0
        self.state = "idle"          # idle | acc | winv | run
        self.k = self.g = 0
        self.cred = 2 * p
        self.fifo = 0
        self.pending = deque()       # cycle at which one result byte enters the FIFO
        self.out_total = 0

    def in_ready(self):
        return self.state == "idle"

    def accept(self):
        win = self.row >= 2 and self.col >= 2
        self.col += 1
        if self.col == self.w:
            self.col = 0
            self.row += 1
        if win:
            self.state = "acc"

    def tick(self, t):
        while self.pending and self.pending[0] <= t:
            self.pending.popleft()
            self.fifo += 1
        if self.state == "acc":
            self.state = "winv"
        elif self.state == "winv":
            self.state = "run"
            self.k = self.g = 0
        elif self.state == "run":
            if self.k == 0:
                if self.cred < self.p:
                    return
                self.cred -= self.p
            self.k += 1
            if self.k == self.k_len:
                self.pending.extend(t + 8 + j for j in range(self.p))
                self.k = 0
                self.g += 1
                if self.g == self.groups:
                    self.state = "idle"

    def pop(self):
        self.fifo -= 1
        self.cred += 1
        self.out_total += 1


class Gather:
    def __init__(self, c):
        self.c, self.n, self.full = c, 0, False


class Pool:
    def __init__(self, h, w):
        self.h, self.w = h, w
        self.row = self.col = 0
        self.out = False

    def accept(self):
        emit = (self.col < 2 * (self.w // 2) and self.row < 2 * (self.h // 2)
                and self.col % 2 == 1 and self.row % 2 == 1)
        self.col += 1
        if self.col == self.w:
            self.col = 0
            self.row += 1
        if emit:
            self.out = True


def single_layer(h, w, cin, cout, p):
    """Cycles from the first accepted pixel to the last output byte, inclusive (as the test)."""
    c = Conv(h, w, cin, cout, p)
    left, total, t, last = h * w, (h - 2) * (w - 2) * cout, 0, 0
    while c.out_total < total:
        if c.fifo:
            c.pop()
            last = t
        if left and c.in_ready():
            left -= 1
            c.accept()
        c.tick(t)
        t += 1
    return last + 1


def chain(p=8):
    """Streaming chain (A): image pixels at full rate -> ... -> last pool3 pixel."""
    c1, c2, c3 = Conv(32, 32, 3, 16, p), Conv(15, 15, 16, 32, p), Conv(6, 6, 32, 64, p)
    g1, g2, g3 = Gather(16), Gather(32), Gather(64)
    p1, p2, p3 = Pool(30, 30), Pool(13, 13), Pool(4, 4)
    img_left, fc_in, t, first = 1024, 0, 0, {}

    def gather_step(conv, g):
        if conv.fifo and not g.full:
            conv.pop()
            g.n += 1
            if g.n == g.c:
                g.n, g.full = 0, True

    while fc_in < 4:
        # downstream first: every transfer uses the state at the start of the cycle
        if p3.out:
            p3.out = False
            fc_in += 1
        if g3.full and not p3.out:
            g3.full = False
            p3.accept()
        gather_step(c3, g3)
        if p2.out and c3.in_ready():
            p2.out = False
            c3.accept()
            first.setdefault("conv3", t)
        if g2.full and not p2.out:
            g2.full = False
            p2.accept()
        gather_step(c2, g2)
        if p1.out and c2.in_ready():
            p1.out = False
            c2.accept()
            first.setdefault("conv2", t)
        if g1.full and not p1.out:
            g1.full = False
            p1.accept()
        gather_step(c1, g1)
        if img_left and c1.in_ready():
            img_left -= 1
            c1.accept()
            first.setdefault("conv1", t)
        for c in (c1, c2, c3):
            c.tick(t)
        t += 1
    return t, first


def main():
    ok = True
    for cfg, meas in M03_MEASURED.items():
        model = single_layer(*cfg)
        ok &= model == meas
        print(f"single layer H,W,C_IN,C_OUT,P={cfg}: model {model:,}, measured {meas:,} "
              f"{'MATCH' if model == meas else 'DIFF'}")
    t, first = chain(8)
    print(f"chain (A), P=8: first image pixel -> last pool3 pixel {t:,} cycles; layer starts {first}")
    print(f"chain (A), P=8, with fc_argmax {FC_CYCLES:,}: about {t + FC_CYCLES:,} compute cycles (estimate)")
    print(f"RESULT pipe_model: {'5/5 M03 measurements reproduced' if ok else 'MODEL DIFFERS FROM M03'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
