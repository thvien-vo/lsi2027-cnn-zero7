"""Pack the W1A2-R3 export into ROM files, the layer table and test vectors.

  python python/w1a2_r3/gen.py            # ROMs and layer table only
  python python/w1a2_r3/gen.py vectors    # also the test vectors (needs the validation data, see golden.py)

Layouts
  weight word (72 bit), 3x3: bit 8*k+c, k = 3*ky+kx, c = input channel inside a group of 8.
  weight word (72 bit), 1x1: bit c % 72. Unused positions hold 1, so XNOR with activation 0 adds 0.
  stem: six words per output channel. Channels 0..2 of a word are group A (planes 3, 2), channels
        3..5 group B (planes 1, 0):  0,1 = {A, ones}  2,3 = {A, B}  4,5 = {ones, B}.
  threshold word (36 bit): {T3, T2, T1}; layers with a skip input use 4 words per channel.
  head: the last 128 threshold words, row (n + 1) % 128 = the four signed 8-bit weights of channel n.
"""
import sys
import numpy as np
import golden

ROOT = golden.ROOT
MEM, RTL, VEC = ROOT / "rtl/mem/w1a2_r3", ROOT / "rtl/w1a2_r3", ROOT / "tb/w1a2_r3/vec"
for d in (MEM, RTL, VEC):
    d.mkdir(parents=True, exist_ok=True)
P = golden.P
W = [int(v) for v in P["widths"]]
NW = {3: 0, 5: 1, 6: 2, 8: 3}


def save(path, vals, bits, per_line=1):
    w = [f"{int(v) & ((1 << bits) - 1):0{(bits + 3) // 4}x}" for v in vals]
    path.write_text("".join(" ".join(w[i:i + per_line]) + "\n" for i in range(0, len(w), per_line)))


def toint(bits):
    return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder="little").tobytes(), "little")


# name, sc, stride2, lg(out size), cin, cout, src, skip, dst (faces 0..2, skip None = no skip input)
L = [("stem", 0, 0, 5, 3, W[0], 0, None, 0),
     ("b0_c1", 0, 0, 5, W[0], W[0], 0, None, 1), ("b0_c2", 0, 0, 5, W[0], W[0], 1, 0, 2),
     ("b1_sc", 1, 1, 4, W[0], W[1], 2, None, 0), ("b1_c1", 0, 1, 4, W[0], W[1], 2, None, 1),
     ("b1_c2", 0, 0, 4, W[1], W[1], 1, 0, 2),
     ("b2_c1", 0, 0, 4, W[1], W[1], 2, None, 0), ("b2_c2", 0, 0, 4, W[1], W[1], 0, 2, 1),
     ("b3_sc", 1, 1, 3, W[1], W[2], 1, None, 0), ("b3_c1", 0, 1, 3, W[1], W[2], 1, None, 2),
     ("b3_c2", 0, 0, 3, W[2], W[2], 2, 0, 1),
     ("b4_c1", 0, 0, 3, W[2], W[2], 1, None, 0), ("b4_c2", 0, 0, 3, W[2], W[2], 0, 1, 2),
     ("b5_sc", 1, 1, 2, W[2], W[3], 2, None, 0), ("b5_c1", 0, 1, 2, W[2], W[3], 2, None, 1),
     ("b5_c2", 0, 0, 2, W[3], W[3], 1, 0, 2)]

rom, thr, rows = [], [], []
for i, (name, sc, st2, lg, ci, co, sf, kf, df) in enumerate(L):
    if name == "stem":
        continue
    w, th = P[name + "_w_bit"], P[name + "_theta"].astype(int)
    assert w.shape[:2] == (co, ci) and (np.diff(th, axis=2) >= 0).all()
    wbase, tbase = len(rom), len(thr)
    if sc:
        nk = -(-ci // 72)
        for c in range(co):
            v = np.ones(72 * nk, np.uint8); v[:ci] = w[c, :, 0, 0]
            rom += [toint(r) for r in v.reshape(nk, 72)]
    else:
        nk = ci // 8
        rom += [toint(r) for r in w.reshape(co, nk, 8, 9).transpose(0, 1, 3, 2).reshape(-1, 72)]
    assert th.min() >= 0 and th.max() < 4096 and th.shape[1] == (1 if kf is None else 4)
    thr += [a | b << 12 | c << 24 for a, b, c in th.reshape(-1, 3)]
    rows.append((i, 0, sc, int(kf is not None), st2, lg, NW[ci // 16], NW[co // 16], nk - 1, co - 1,
                 sf, kf or 0, df, wbase, tbase, name))

# stem. Unsigned pixels: a {-1,+1} plane s gives sum(s ? p : 255 - p) = sum(s * p) + 255 * Nneg, so
# y >= theta  <=>  U = sum over planes of 2^b * (that sum) >= theta - sum(2^b * Nneg_b) + 15 * 3456.
planes = P["stem_w_planes_bit"]                                    # 4, 48, 3, 3, 3
assert np.array_equal((planes.astype(int) * 2 - 1).transpose(1, 2, 3, 4, 0) @ golden.PLANE, P["stem_w_odd_int4"])
assert np.array_equal(P["stem_n_neg_planes"], (planes == 0).sum((2, 3, 4)))
sbase = len(rom)
for c in range(W[0]):
    for lo, hi in ((0, None), (0, 1), (None, 1)):                  # which groups carry weights
        for odd in (1, 0):                                         # plane 3 / 1, then 2 / 0
            g = np.ones((9, 8), np.uint8)                          # k, channel
            if lo is not None:
                g[:, 0:3] = planes[2 + odd, c].reshape(3, 9).T
            if hi is not None:
                g[:, 3:6] = planes[odd, c].reshape(3, 9).T
            rom.append(toint(g.ravel()))
sth = P["stem_theta_int32"][:, 0].astype(int) - (P["stem_n_neg_planes"].astype(int).T @ golden.PLANE)[:, None] + 51840
assert (np.diff(sth, axis=1) >= 0).all()
STEM_HI = int(sth.min()) >> 13                                     # all thresholds share the four top bits
assert sth.min() >= 0 and (sth >> 13 == STEM_HI).all(), "stem thresholds do not fit one 13-bit window"
save(MEM / "stem_t.mem", [a | b << 13 | c << 26 for a, b, c in sth & 8191] + [0] * (64 - W[0]), 39)
rows.insert(0, (0, 1, 0, 0, 0, 5, 1, NW[W[0] // 16], 9, W[0] - 1, 0, 0, 0, sbase, 0, "stem"))

# head
hw, hb = P["head_w_int8"].astype(int), P["head_bias_int32"].astype(int)
assert len(thr) == 2944
thr += [sum((int(hw[c, (r - 1) % W[3]]) & 255) << 8 * c for c in range(4)) for r in range(W[3])]
assert 4 * golden.score_bound() < 1 << 18                          # four views in 19 signed bits
assert np.abs(hb).max() < 1 << 15
save(MEM / "head_b.mem", hb, 16)

assert len(rom) == 11984 + 288 and len(rom) <= 24 * 512 and len(thr) == 3072
for b in range(24):
    save(MEM / f"w{b:02d}.mem", (rom + [0] * 512)[b * 512:b * 512 + 512], 72)
for b in range(3):
    save(MEM / f"t{b}.mem", thr[b * 1024:b * 1024 + 1024], 36)
txt = "".join(f"    4'd{i}: cfg = {{1'b{stem}, 1'b{sc}, 1'b{sk}, 1'b{st2}, 3'd{lg}, 2'd{nwi}, 2'd{nwo}, 5'd{nk}, 8'd{co}, "
              f"2'd{sf}, 2'd{kf}, 2'd{df}, 14'd{wb}, 12'd{tb}}};  // {name}\n"
              for i, stem, sc, sk, st2, lg, nwi, nwo, nk, co, sf, kf, df, wb, tb, name in rows)
(RTL / "r3_layers.vh").write_text(
    "// Generated by gen.py. {stem, sc, skip, stride2, lg_out, nwi, nwo, nk-1, cout-1, src, skip face, dst, weight base, thr base}\n"
    f"localparam [3:0] STEM_HI = 4'd{STEM_HI};   // top bits shared by all stem thresholds\n"
    "always @* begin\n  case (layer_q)\n" + txt + "  endcase\nend\n")

# read the weight ROM back from disk and compare with the export
back = np.array([[int(x, 16) >> b & 1 for b in range(72)] for f in range(24)
                 for x in (MEM / f"w{f:02d}.mem").read_text().split()], np.uint8)
p = 0
for name, sc, st2, lg, ci, co, *_ in L[1:]:
    w = P[name + "_w_bit"]; nk = -(-ci // 72) if sc else ci // 8
    v = back[p:p + co * nk]; p += co * nk
    got = v.reshape(co, -1)[:, :ci, None, None] if sc else v.reshape(co, nk, 9, 8).transpose(0, 1, 3, 2).reshape(w.shape)
    assert np.array_equal(got, w), name
v = back[p:p + 288].reshape(W[0], 6, 9, 8)
for b, (row, col) in enumerate(((5, 3), (4, 3), (1, 0), (0, 0))):
    assert np.array_equal(v[:, row, :, col:col + 3].transpose(0, 2, 1).reshape(planes[b].shape), planes[b]), "stem"
print("weight words", len(rom), "of 12288, threshold words", len(thr), "of 3072, STEM_HI", STEM_HI)

if "vectors" in sys.argv[1:]:
    # 50 evenly spaced validation images (half CIFAR, half OOD) and, for both stop rules, the images
    # whose margin is closest to the limit from above and from below.
    xc, _, xo, _ = golden.validation()
    ids = []
    sc = {t: P[f"val_{t}_scores_4v_stack"].astype(np.int64) for t in ("cif", "ood")}
    for lim, v in ((golden.M1, 1), (golden.M2, 2)):
        for side in (0, 1):
            best = None
            for t in ("cif", "ood"):
                q = np.sort(sc[t][:v].sum(0), -1); m = q[:, 3] - q[:, 2]
                if v == 2:                                          # only images that reach view 1
                    q0 = np.sort(sc[t][0], -1); m = np.where(q0[:, 3] - q0[:, 2] < golden.M1, m, -10**9)
                d = np.where((m >= lim) if side == 0 else (m < lim), np.abs(m - lim), 10**9)
                for i in np.argsort(d, kind="stable")[:2]:
                    best = sorted((best or []) + [(int(d[i]), t, int(i))])[:2]
            ids += [(t, i) for _, t, i in best]
            print("margin limit", lim, "above" if side == 0 else "below", best)
    ids += [("cif", int(i)) for i in np.linspace(0, len(xc) - 1, 25)] + [("ood", int(i)) for i in np.linspace(0, len(xo) - 1, 25)]
    ids.append(ids.pop(0))                                          # image 0 is traced: keep a 4-view one first
    first = next(k for k, (t, i) in enumerate(ids) if golden.adaptive(sc[t][:, i:i + 1], 3)[1][0] == 4)
    ids.insert(0, ids.pop(first))
    rgb = np.stack([(xc if t == "cif" else xo)[i] for t, i in ids])
    s = np.stack([golden.forward(golden.view(rgb, v)) for v in range(4)])
    assert np.array_equal(s, np.stack([sc[t][:, i] for t, i in ids], 1)), "golden differs from the export"
    # stop limits for the edge test: the exact margins of two of the first nine images
    t = np.sort(s[0], 1); m0 = t[:9, 3] - t[:9, 2]
    t = np.sort(s[0] + s[1], 1); m1 = t[:9, 3] - t[:9, 2]
    lim1 = int(m0[m0 >= golden.M1].min())
    lim2 = int(m1[(m0 < lim1) & (m1 >= golden.M2)].min())
    (VEC / "limits.sh").write_text(f"LIM1={lim1}; LIM2={lim2}\n")
    save(VEC / "img.mem", rgb.transpose(0, 2, 3, 1).ravel(), 8, 96)     # one image row per line
    save(VEC / "gold.mem", s.transpose(1, 0, 2).ravel(), 20, 4)       # image, view, class
    save(VEC / "info.mem", [len(ids)] + [int(golden.adaptive(s, m)[1][i]) << 4 | int(golden.adaptive(s, m)[0][i])
                                         for i in range(len(ids)) for m in range(5)], 8)
    words = []                                                      # every layer output of image 0, four views
    for v in range(4):
        t = []
        golden.forward(golden.view(rgb[:1], v), t)
        for a in t:
            a = a[0].transpose(1, 2, 0).reshape(-1, 16).astype(np.uint64)
            words += (a << (2 * np.arange(16, dtype=np.uint64))).sum(1).tolist()
    save(VEC / "trace.mem", words, 32, 32)
    (VEC / "images.txt").write_text("".join(f"{k} {t} {i} passes_mode3 {golden.adaptive(s, 3)[1][k]}\n" for k, (t, i) in enumerate(ids)))
    print("images", len(ids), "trace words", len(words))
