"""Write the files that W1A2-R4 adds to the R3 export: threshold ROMs, layer tables, schedule ROM.

  python python/r4/gen.py

The input is rtl/mem/r3, so neither the checkpoint nor a dataset is needed. Weights, stem thresholds
and head bias are used unchanged from rtl/mem/r3.

Thresholds. R3 stores 12 thresholds per channel of a layer with a skip input, three for each skip
value s. They all come from acc * 8 + s * S >= T(k) with three T and one S per channel. This script
recovers T and S, and checks for every channel, every s and every reachable acc that the result is
the same. Then 2 words of 36 bits replace 4, and all PEs share one comparator threshold per cycle.

  no skip input:  {T3[14:3], T2[14:3], T1[14:3]}, the other bits are 0
  skip input:     even word {T2[2:0], T1[2:0], 6'd0, T2[14:3], T1[14:3]}
                  odd word  {T3[14:3], 12'd0, S[8:0], T3[2:0]}
  the last 128 words: the four signed 8-bit head weights of channel n
"""
import json
from pathlib import Path
import schedule as S

ROOT = Path(__file__).resolve().parents[2]
R3, MEM, RTL = ROOT / "rtl/mem/r3", ROOT / "rtl/mem/r4", ROOT / "rtl/r4"
NW = {3: 0, 5: 1, 6: 2, 8: 3}


def words(name):
    return [int(x, 16) for x in (R3 / name).read_text().split()]


def recover(th, top):
    """th[s][k] -> S, T: acc >= th[s][k] exactly when 8 * acc + s * S >= T[k], for acc = 0..top."""
    for skip in range(512):
        t = []
        for k in range(3):
            lo = max([8 * (min(th[s][k], top + 1) - 1) + s * skip + 1 for s in range(4) if th[s][k] > 0], default=0)
            hi = min([8 * th[s][k] + s * skip for s in range(4) if th[s][k] <= top], default=1 << 15)
            if lo > hi:
                break
            t.append(lo)
        else:
            return skip, t
    raise SystemExit("a channel has no exact solution")


old = [v for b in range(3) for v in words(f"t{b}.mem")]
new, base, pos, limit = [], [], 0, 0
for name, _, skip, kind, _, _, _, cout, nk in S.LAYERS:
    if kind == "stem":
        base.append(0)
        continue
    sets = 1 if skip is None else 4
    if skip is not None and len(new) % 2:
        new.append(0)
    base.append(len(new))
    top = 3 * 72 * nk                                  # upper limit of the accumulator
    for c in range(cout):
        th = [[old[pos + 4 * 0 + s] >> 12 * k & 4095 for k in range(3)] for s in range(sets)]
        pos += sets
        if sets == 1:
            new.append(th[0][0] | th[0][1] << 12 | th[0][2] << 24)
            continue
        s_step, t = recover(th, top)
        for s in range(4):
            for k in range(3):
                # both sides are monotonic in acc, so the two values around the step decide
                for acc in {max(th[s][k] - 1, 0), min(th[s][k], top), 0, top}:
                    assert (acc >= th[s][k]) == (8 * acc + s * s_step >= t[k]), (name, c, s, k)
        limit = max(limit, s_step)
        assert max(t) < 1 << 15 and t == sorted(t)
        new += [t[0] >> 3 | t[1] >> 3 << 12 | (t[0] & 7) << 30 | (t[1] & 7) << 33,
                (t[2] & 7) | s_step << 3 | t[2] >> 3 << 24]
assert pos == 2944
head = old[2944:3072]                                  # R3 stores channel n in row (n + 1) % 128
new += [0] * (1920 - len(new)) + [head[(n + 1) % 128] for n in range(128)]
assert len(new) == 2048
MEM.mkdir(parents=True, exist_ok=True)
for b in range(2):
    (MEM / f"t{b}.mem").write_text("".join(f"{v:09x}\n" for v in new[1024 * b:1024 * b + 1024]))

# schedule ROM: {wait, tile, layer}; wait 1 / 2: the previous / the one before that must be stored
order = [tuple(o) for o in json.loads((ROOT / "python/r4/order.json").read_text())]
S.check(order)
index = {o: i for i, o in enumerate(order)}
rom = []
for i, (l, t) in enumerate(order):
    gap = min([i - index[d] for d in S.deps(l, t)], default=9)
    rom.append((gap if gap < 3 else 0) << 10 | t << 4 | l)
(MEM / "sched.mem").write_text("".join(f"{v:03x}\n" for v in rom + [0] * (512 - len(rom))))

# buffers: two groups of BRAM, so that source and skip input are read in the same cycle
GROUP_B = {1, 4, 6, 9, 11, 14}
fill, where = [0, 0], {}
for l in range(15):
    g = int(l in GROUP_B)
    where[l] = (g, fill[g])
    fill[g] += S.ROWS[l] * S.words_per_row(l)
assert fill[0] <= 3072 and fill[1] <= 2048, fill
wb, wbase = 0, []
for name, src, skip, kind, *_, cout, nk in S.LAYERS[1:]:
    wbase.append(wb)
    wb += cout * nk
wbase.insert(0, wb)
ld, run, st = "", "", ""
for l, (name, src, skip, kind, stride, size, nwi, cout, nk) in enumerate(S.LAYERS):
    nwo, lg = NW[cout // 16], size.bit_length() - 1
    sg, sb = where[src] if src >= 0 else (0, 0)
    kg, kb = where[skip] if skip is not None else (1 - sg, 0)
    dg, db = where.get(l, (0, 0))
    assert kg != sg
    ld += (f"        4'd{l}: load_cfg = {{1'b{int(kind == 'stem')}, 1'b{int(kind == 'sc')}, 1'b{int(stride == 2)}, 3'd{lg + stride - 1}, 3'd{lg}, "
           f"2'd{NW[nwi]}, 2'd{nwo}, 1'b{int(skip is not None)}, 1'b{sg}, 3'd{S.ROWS[max(src, 0)] - 1}, 12'd{sb}, "
           f"3'd{S.ROWS[skip or 0] - 1}, 12'd{kb}}};  // {name}\n")
    run += (f"        4'd{l}: run_cfg = {{1'b{int(kind == 'stem')}, 1'b{int(skip is not None)}, 1'b{int(l == 15)}, "
            f"5'd{nk - 1}, 5'd{(nk - max(nk, 3)) % 32}, 7'd{cout - 1}, 14'd{wbase[l]}, 11'd{base[l]}}};  // {name}\n")
    st += (f"        4'd{l}: store_cfg = {{1'b{int(l < 15)}, 1'b{dg}, 3'd{lg}, 2'd{nwo}, 3'd{S.ROWS[l] - 1}, 12'd{db}}};  // {name}\n")
(RTL / "r4_layers.vh").write_text(f"""// Written by python/r4/gen.py.
localparam [8:0] LAST_OP = 9'd{len(order) - 1};
localparam [3:0] STEM_HI = 4'd{int((ROOT / 'rtl/r3/r3_layers.vh').read_text().split("STEM_HI = 4'd")[1].split(';')[0])};   // top bits shared by all stem thresholds
// stem, shortcut, stride 2, log2(input size), log2(output size), words per input / output pixel (code), skip input,
// source group, source rows - 1, source base, skip rows - 1, skip base
function [44:0] load_cfg;
    input [3:0] l;
    case (l)
{ld}    endcase
endfunction
// stem, skip input, last layer, words - 1, first value of the word counter, channels - 1, weight base, threshold base
function [44:0] run_cfg;
    input [3:0] l;
    case (l)
{run}    endcase
endfunction
// stored, group, log2(output size), words per pixel (code), rows - 1, base
function [21:0] store_cfg;
    input [3:0] l;
    case (l)
{st}    endcase
endfunction
""")
print(f"threshold words {len(new)} of 2048, largest skip step {limit}, feature words {fill[0]} + {fill[1]}, tiles {len(order)}")
