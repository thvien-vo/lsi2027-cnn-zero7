"""Search the row bands in which view 0 runs its three 32x32 layers while the image arrives.

Band k needs image rows 0..E[k]. Its stem ends at output row E-1, b0_c1 at E-2, b0_c2 at E-3 (row 31
in the last band). Job lengths were measured in simulation: a fixed part plus a part per tile (two
tiles per row). The dynamic program is exact: an earlier finish of band k never delays band k+1.

  python python/w1a2_r3/bands.py [--write]      # --write regenerates rtl/w1a2_r3/r3_bands.vh
"""
import sys
from pathlib import Path

STEM, CONV = (315, 480), (308, 332)     # cycles: fixed (with the five control cycles), per tile


def work(prev, end):
    """Cycles of the three jobs of the band that ends at image row `end` after one that ended at `prev`."""
    t = 0
    for l, (a, b) in enumerate((STEM, CONV, CONV)):
        first = 0 if prev is None else prev - l
        last = 31 if end == 31 else end - 1 - l
        if last < first:
            return None
        t += a + b * 2 * (last - first + 1)
    return t


def search(row_cycles, max_bands):
    best = {None: (0, [])}
    done = None
    for _ in range(max_bands):
        nxt = {}
        for p, (t, seq) in best.items():
            for e in range(3 if p is None else p + 1, 32):
                w = work(p, e)
                if w is None:
                    continue
                f = max(t, (e + 1) * row_cycles) + w
                if e not in nxt or f < nxt[e][0]:
                    nxt[e] = (f, seq + [e])
        if 31 in nxt and (done is None or nxt[31][0] < done[0]):
            done = nxt[31]
        best = nxt
    return done


def finish(seq, row_cycles):
    t, p = 0, None
    for e in seq:
        t, p = max(t, (e + 1) * row_cycles) + work(p, e), e
    return t


if __name__ == "__main__":
    for clk, sclk in ((100, 25), (120, 25), (120, 30)):
        row = 96 * 8 * clk / sclk
        for n in (1, 4, 6, 8):
            f, s = search(row, n)
            print(f"clk {clk} MHz SCLK {sclk} MHz, up to {n} bands: ends {s}, done {f - 32 * row:.0f} cycles after the last byte")
    f, seq = search(3072, 8)
    print("chosen", seq, {c: round(finish(seq, c) - 32 * c) for c in (2400, 3072, 3686)})
    if "--write" in sys.argv:
        out = Path(__file__).resolve().parents[2] / "rtl/w1a2_r3/r3_bands.vh"
        out.write_text("".join(f"            3'd{k}: row_end = 5'd{e};\n" for k, e in enumerate(seq[:-1])))
