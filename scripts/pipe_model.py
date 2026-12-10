"""Cycle model (estimate) of the conv3x3 chain, used for the M04 architecture choice.

conv3x3 follows the RTL timing of rtl/conv3x3.v:
  - a pixel that does not complete a window takes one accept cycle;
  - a window pixel: accept (t), win_valid (t+1), then G*K issue cycles from t+2; a group starts
    only when the output FIFO has >= P free entries (credit), FIFO depth 2P;
  - the P sums of a group reach the FIFO one byte per cycle, 8..8+P-1 cycles after the last issue.
Gather (byte stream -> pixel): one pixel register. maxpool2x2: one output register.
fc_argmax (class Fc) follows the FSM of rtl/fc_argmax.v: IDLE (sees in_valid) -> RUN 256 cycles
  (NO*C products of the held pixel) -> ACK (in_ready, pixel accepted); after the 4th pixel
  DRAIN 2 cycles -> ARG -> out_valid visible the next cycle. It must reproduce the 1,035 cycles
  measured by tb/test_fc.py (first input valid -> out_valid, 4 pixels back to back).
Compute cycles of the chain = cycle in which fc out_valid is first high - cycle in which conv1
accepts the first image pixel (the definition used by tb/test_cnn_core.py).

Usage:
  python scripts/pipe_model.py            # check the model against the 5 M03 measurements and
                                          # the fc_argmax measurement, then predict the compute
                                          # cycles of the streaming chain (A)
  python scripts/pipe_model.py --log FILE # also append the prediction to FILE (with date/time)
Exit code 1 if a single-layer or fc result differs from its measurement.
"""

import datetime
import sys
from collections import deque

FC_CYCLES = 1035          # measured, reports/sim_fc.log (M04.2)
FC_PIX, FC_RUN = 4, 4 * 64   # pixels per frame, NO*C products per pixel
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


class Fc:
    """fc_argmax FSM; step() uses the state at the start of the cycle, returns True on accept."""

    def __init__(self):
        self.state, self.cnt, self.pix, self.out_t = "IDLE", 0, 0, None

    def step(self, in_valid, t):
        acc = False
        if self.state == "IDLE":
            if in_valid:
                self.state, self.cnt = "RUN", 0
        elif self.state == "RUN":
            self.cnt += 1
            if self.cnt == FC_RUN:
                self.state = "ACK"
        elif self.state == "ACK":
            acc = True
            self.pix += 1
            self.state, self.cnt = ("DRAIN", 0) if self.pix == FC_PIX else ("IDLE", 0)
        elif self.state == "DRAIN":
            self.cnt += 1
            if self.cnt == 2:
                self.state = "ARG"
        else:                                    # ARG: out_valid set, visible next cycle
            self.state, self.out_t = "IDLE", t + 1
        return acc


def fc_alone():
    """4 pixels back to back, first valid in cycle 0 -> cycle of out_valid (as tb/test_fc.py)."""
    fc, left, t = Fc(), FC_PIX, 0
    while fc.out_t is None:
        if fc.step(left > 0, t):
            left -= 1
        t += 1
    return fc.out_t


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
    fc = Fc()
    img_left, t, first = 1024, 0, {}

    def gather_step(conv, g):
        if conv.fifo and not g.full:
            conv.pop()
            g.n += 1
            if g.n == g.c:
                g.n, g.full = 0, True

    while fc.out_t is None:
        # downstream first: every transfer uses the state at the start of the cycle
        if fc.step(p3.out, t):
            p3.out = False
            first.setdefault("fc_first_accept", t)
            first["fc_last_accept"] = t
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
    return fc.out_t, first


def main():
    ok = True
    for cfg, meas in M03_MEASURED.items():
        model = single_layer(*cfg)
        ok &= model == meas
        print(f"single layer H,W,C_IN,C_OUT,P={cfg}: model {model:,}, measured {meas:,} "
              f"{'MATCH' if model == meas else 'DIFF'}")
    fc_t = fc_alone()
    ok &= fc_t == FC_CYCLES
    print(f"fc_argmax alone, 4 pixels back to back: model {fc_t:,}, measured {FC_CYCLES:,} "
          f"{'MATCH' if fc_t == FC_CYCLES else 'DIFF'}")
    if not ok:
        print("RESULT pipe_model: MODEL DIFFERS FROM A MEASUREMENT, no chain prediction")
        sys.exit(1)
    out_t, first = chain(8)
    pred = out_t - first["conv1"]
    lines = [f"chain (A), P=8: event cycles (conv1 first accept = {first['conv1']}): {first}",
             f"PREDICTION compute cycles (conv1 first accept -> fc out_valid) = {pred:,}; "
             f"accepted range +/-2%: {pred * 0.98:,.0f} .. {pred * 1.02:,.0f}; limit 200,000",
             f"(previous estimate with a fixed 1,035-cycle fc after the last pool3 pixel: 124,463)",
             "RESULT pipe_model: 5/5 M03 measurements and the fc_argmax measurement reproduced"]
    print("\n".join(lines))
    if "--log" in sys.argv:
        path = sys.argv[sys.argv.index("--log") + 1]
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"# {stamp} python scripts/pipe_model.py (written before the RTL simulation)\n")
            f.write("\n".join(lines) + "\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
