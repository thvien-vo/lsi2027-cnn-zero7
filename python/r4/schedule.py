"""Tile order of W1A2-R4: a cycle model of the core and a search for a fast order.

  python python/r4/schedule.py [seconds] [seed] [file]     # search, then write python/r4/order.json

One tile is 16 output pixels: half a row of a 32x32 layer, one row of 16x16, two rows of 8x8 or the
whole 4x4 map. Every layer keeps only ROWS[l] rows in a circular buffer, so the layers must advance
together while the image arrives. An order is legal when every tile comes after the tiles it reads
(deps) and no tile overwrites a row that a later tile still reads (frees).
"""
import json
import math
import random
import sys
import time
from pathlib import Path

# name, source, skip input, kind, stride, output size, words per input pixel, channels, 72-bit words per channel
LAYERS = [("stem", -1, None, "stem", 1, 32, 5, 48, 10),
          ("b0_c1", 0, None, "conv", 1, 32, 3, 48, 6), ("b0_c2", 1, 0, "conv", 1, 32, 3, 48, 6),
          ("b1_sc", 2, None, "sc", 2, 16, 3, 80, 1), ("b1_c1", 2, None, "conv", 2, 16, 3, 80, 6),
          ("b1_c2", 4, 3, "conv", 1, 16, 5, 80, 10),
          ("b2_c1", 5, None, "conv", 1, 16, 5, 80, 10), ("b2_c2", 6, 5, "conv", 1, 16, 5, 80, 10),
          ("b3_sc", 7, None, "sc", 2, 8, 5, 96, 2), ("b3_c1", 7, None, "conv", 2, 8, 5, 96, 10),
          ("b3_c2", 9, 8, "conv", 1, 8, 6, 96, 12),
          ("b4_c1", 10, None, "conv", 1, 8, 6, 96, 12), ("b4_c2", 11, 10, "conv", 1, 8, 6, 96, 12),
          ("b5_sc", 12, None, "sc", 2, 4, 6, 128, 2), ("b5_c1", 12, None, "conv", 2, 4, 6, 128, 12),
          ("b5_c2", 14, 13, "conv", 1, 4, 8, 128, 16)]
ROWS = [4, 4, 4, 4, 4, 4, 4, 8, 2, 8, 8, 8, 8, 4, 4, 4]     # powers of two; 5 BRAM36 in total


def tiles(l):
    return LAYERS[l][5] ** 2 // 16


def rows_out(l, t):
    return {32: (t // 2, t // 2), 16: (t, t), 8: (2 * t, 2 * t + 1), 4: (0, 3)}[LAYERS[l][5]]


def rows_in(l, t):
    a, b = rows_out(l, t)
    _, _, _, kind, stride, size, *_ = LAYERS[l]
    if kind == "sc":
        return 2 * a, 2 * b + 1
    return max(0, a * stride - 1), min(size * stride - 1, b * stride + 1)


def words_per_row(l):
    return LAYERS[l][5] * LAYERS[l][7] // 16


def producers(l, a, b):
    return [(l, t) for t in range(tiles(l)) if rows_out(l, t)[1] >= a and rows_out(l, t)[0] <= b]


def deps(l, t):
    src, skip = LAYERS[l][1:3]
    d = producers(src, *rows_in(l, t)) if src >= 0 else []
    return d + (producers(skip, *rows_out(l, t)) if skip is not None else [])


def load_cycles(l, t):
    _, _, _, kind, stride, size, nwi, *_ = LAYERS[l]
    if kind == "sc":
        return 64 * nwi
    a, b = rows_in(l, t)
    return ((17 if size == 32 else size * stride) * (b - a + 1) + 1) * nwi * (1 if kind == "stem" else 2)


OPS = [(l, t) for l in range(16) for t in range(tiles(l))]
DEPS = {o: deps(*o) for o in OPS}
READERS = {o: [] for o in OPS}
for _o in OPS:
    for _d in DEPS[_o]:
        READERS[_d].append(_o)
# tiles that must be issued before a tile may overwrite the rows ROWS[l] above it
FREES = {(l, t): sorted({x for r in range(rows_out(l, t)[0], rows_out(l, t)[1] + 1) if r >= ROWS[l]
                         for p in producers(l, r - ROWS[l], r - ROWS[l]) for x in READERS[p]}) for l, t in OPS}
LOAD = {o: load_cycles(*o) for o in OPS}
RUN = [max(v[8], 3) * v[7] for v in LAYERS]
SC = [v[3] == "sc" for v in LAYERS]


def check(order):
    seen = set()
    assert sorted(order) == sorted(OPS)
    for o in order:
        assert all(d in seen for d in DEPS[o] + FREES[o]), o
        seen.add(o)


def image_rows(mhz, sclk, gap=1.0):
    """Cycle in which each image row is complete, and the cycle of the last byte."""
    byte = 8 * mhz / sclk * gap
    return [int((96 * r + 95) * byte) for r in range(32)], int(3071 * byte)


def run(order, arrive, bias=None):
    """Cycle of the end of the last run. With bias, choose the order greedily and return it too."""
    stored, issued, out, nxt = {}, set(), [], [0] * 16
    free_ld = 0                                   # first cycle in which the loader can claim a tile
    busy = -1                                     # last cycle of the running tile
    ends = [-9, -9]                               # last cycles of the two tiles before
    for step in range(len(OPS)):
        best = None
        for o in ([order[step]] if bias is None else [(l, nxt[l]) for l in range(16) if nxt[l] < tiles(l)]):
            if bias is not None and not (all(d in stored for d in DEPS[o]) and all(x in issued for x in FREES[o])):
                continue
            l, t = o
            c = max([free_ld, ends[0] + 3] + [stored[d] + 2 for d in DEPS[o]])
            if l == 0:
                c = max(c, arrive[rows_in(0, t)[1]] + 4)
            e = c + 3 + LOAD[o]                   # last load cycle
            s = max(e + (9 if SC[l] else 6), busy + 1)
            k = s + (bias[l] if bias is not None else 0)
            if best is None or k < best[0]:
                best = (k, o, e, s)
        if best is None:
            return None
        _, o, e, s = best
        l = o[0]
        free_ld = e + (12 if SC[l] else 9)
        ends = [ends[1], s + RUN[l] - 1]
        busy = ends[1]
        stored[o] = busy + 26
        issued.add(o)
        nxt[l] += 1
        out.append(o)
    return busy, out


CASES = [image_rows(150, 33.333), image_rows(120, 25.0)]


def cost(order):
    """Mean time in us that the order adds: 150 MHz / SCLK 33.3 MHz counts most, 0.118 is the mean
    number of extra views on the validation set."""
    a, b = (run(order, c[0])[0] - c[1] for c in CASES)
    return a / 150 + 0.3 * b / 120 + 0.118 * run(order, [0] * 32)[0] / 150


def legal_range(order, i):
    """Positions to which tile i can move: after what it needs, before what needs it."""
    o = order[i]
    need = set(DEPS[o] + FREES[o])
    lo = i
    while lo > 0 and order[lo - 1] not in need:
        lo -= 1
    hi = i
    while hi + 1 < len(order) and o not in NEEDS[order[hi + 1]]:
        hi += 1
    return lo, hi


NEEDS = {o: set(DEPS[o] + FREES[o]) for o in OPS}


def main():
    budget, seed = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0, int(sys.argv[2]) if len(sys.argv) > 2 else 1
    random.seed(seed)
    start = time.time()
    # 1. greedy orders: every layer gets a handicap, the tile that can start first (plus handicap) is next
    best = (1e18, None)
    while time.time() < start + 0.3 * budget:
        bias = [random.uniform(0, 600) - 60 * l * random.random() for l in range(16)]
        cur, temp = (1e18, None), 20.0
        for _ in range(250):
            new = bias[:]
            for _ in range(random.choice((0, 1, 1, 2, 3))):
                new[random.randrange(16)] += random.gauss(0, 200)
            r = run(None, CASES[0][0], new)
            s = (cost(r[1]), r[1]) if r else (1e18, None)
            if s[0] < cur[0] or random.random() < math.exp((cur[0] - s[0]) / max(temp, 1e-3)):
                bias, cur = new, s
            temp *= 0.98
            if cur[0] < best[0]:
                best = cur
    print(f"greedy {best[0]:.2f}", flush=True)
    # 2. annealing: move one tile, or a few tiles in a row, to another legal position
    cur, t0, span = best, time.time(), start + budget - time.time()
    while time.time() < t0 + span:
        temp = 1.5 * (1 - (time.time() - t0) / span) ** 2 + 0.01
        new = cur[1][:]
        for _ in range(random.choice((1, 1, 2, 3))):
            i = random.randrange(len(new))
            lo, hi = legal_range(new, i)
            if hi > lo:
                j = max(lo, min(hi, i + random.choice((-1, 1)) * random.randint(1, 12)))
                new.insert(j, new.pop(i))
        c = cost(new)
        if c < cur[0] or random.random() < math.exp((cur[0] - c) / temp):
            cur = (c, new)
            if c < best[0]:
                best = cur
    print(f"annealed {best[0]:.2f}", flush=True)
    check(best[1])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).with_name("order.json")
    out.write_text(json.dumps(best[1], separators=(",", ":")) + "\n")
    report(best[1])


def report(order):
    for mhz, sclk in ((120, 25), (140, 33.333), (150, 25), (150, 33.333)):
        arrive, last = image_rows(mhz, sclk)
        n = run(order, arrive)[0] - last
        print(f"clk_sys {mhz} MHz, SCLK {sclk:.1f} MHz: {n} cycles = {n / mhz / 1000:.3f} ms after the last byte")
    print("one view with the whole image present:", run(order, [0] * 32)[0], "cycles")


if __name__ == "__main__":
    main()
