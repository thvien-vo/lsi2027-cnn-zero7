"""
L02: wiring generated from a hash instead of stored (--wire hash in python/l02_lgn.py).

The wiring of a logic gate network is drawn at random once and never trained, so the chip can
regenerate it instead of keeping it in block RAM: L02-P then stores only the 4-bit gate of every
node (28 bits per tree instead of 90, 4 bits per head gate instead of 32). The generator uses only
what is cheap in LUTs: XOR, shifts and adders on at most 16 bits, no multiplier.

perm(m, seed, i) is a bijection of the m-bit integers (add a constant, xorshift; every step is
invertible), so a head layer whose 2 * n_out >= n_in uses every input equally often, as the
permutation wiring of difflogic does.

Head layer (n_in, n_out powers of 2): m = log2(max(n_in, 2 * n_out)),
    a[g] = perm(m, s, g) mod n_in,  b[g] = perm(m, s, g + n_out) mod n_in
Tree t of a conv block (c_in channels): h_r = perm(16, s, 3 t + r), r = 0..2,
    c0 = (h_0 * c_in) >> 16, c1 = (h_1 * c_in) >> 16, c1 = (c0 + 1) mod c_in if equal,
    start r0 = ((h_2 & 255) * 18) >> 8, step = STEPS[((h_2 >> 8) * 6) >> 8],
    leaf j: option o_j = (r0 + j * step) mod 18 (8 different options, as step is prime to 18),
    channel = o_j >= 9 ? c1 : c0, window position o_j mod 9 (ky * 3 + kx).
(c_in * h, 18 * x and 6 * x are shifts and adds for the constants of a network; o_j is a chain
of 5-bit adders with a conditional - 18.)
Seeds: layer l (convs 0..3, then head layers) uses s = seed16(seed, l).
"""
import numpy as np

ROUNDS = ((0x9E37, 7, 5), (0x79B9, 3, 9))   # (add constant, right shift, left shift) per round
STEPS = (1, 5, 7, 11, 13, 17)                # steps prime to 18


def perm(m, seed, i):
    """Bijection of m-bit integers, vectorised over i (numpy int64)."""
    mask = (1 << m) - 1
    x = (np.asarray(i, dtype=np.int64) ^ (seed & mask)) & mask
    for add, r, l in ROUNDS:
        r, l = 1 + (r % max(1, m - 1)), 1 + (l % max(1, m - 1))     # shifts in 1 .. m-1
        x = (x + (add & mask)) & mask
        x ^= x >> r
        x ^= (x << l) & mask
    return x


def seed16(seed, layer):
    """16-bit seed of one layer."""
    return int(perm(16, seed & 0xFFFF, layer * 0x3B + 1))


def _log2(v):
    assert v > 0 and v & (v - 1) == 0, f"{v} is not a power of 2"
    return v.bit_length() - 1


def head_wiring(n_in, n_out, s):
    """Inputs a, b (n_out each) of a head layer."""
    m = max(_log2(n_in), _log2(2 * n_out))
    g = np.arange(n_out, dtype=np.int64)
    return perm(m, s, g) & (n_in - 1), perm(m, s, g + n_out) & (n_in - 1)


def tree_wiring(c_in, k, s):
    """Leaf channel ch (k, 8) and window position pos (k, 8) of k trees."""
    t = np.arange(k, dtype=np.int64)
    h = [perm(16, s, 3 * t + r) for r in range(3)]
    c0 = (h[0] * c_in) >> 16
    c1 = (h[1] * c_in) >> 16
    c1 = np.where(c1 == c0, (c0 + 1) % c_in, c1)
    o = ((h[2] & 255) * 18) >> 8
    step = np.array(STEPS)[((h[2] >> 8) * 6) >> 8]
    ch = np.zeros((k, 8), dtype=np.int64)
    pos = np.zeros((k, 8), dtype=np.int64)
    for j in range(8):
        ch[:, j] = np.where(o >= 9, c1, c0)
        pos[:, j] = np.where(o >= 9, o - 9, o)
        o = o + step
        o = np.where(o >= 18, o - 18, o)
    return ch, pos


if __name__ == "__main__":
    for m in (5, 8, 13, 14, 16):                                     # bijection check
        v = perm(m, 0x1234, np.arange(1 << m))
        assert len(set(v.tolist())) == 1 << m, m
    a, b = head_wiring(16384, 8192, seed16(2027, 4))
    used = np.bincount(np.concatenate([a, b]), minlength=16384)
    print("head 16384 -> 8192: every input used", used.min(), "to", used.max(), "times")
    a, b = head_wiring(16384, 32768, seed16(2027, 4))
    used = np.bincount(np.concatenate([a, b]), minlength=16384)
    print("head 16384 -> 32768: every input used", used.min(), "to", used.max(), "times")
    for c_in, k in ((21, 128), (128, 512), (2048, 4096)):
        ch, pos = tree_wiring(c_in, k, seed16(2027, 0))
        uc = np.bincount(ch.reshape(-1), minlength=c_in)
        up = np.bincount(pos.reshape(-1), minlength=9)
        dup = np.mean([len(set(zip(ch[i], pos[i]))) < 8 for i in range(k)])
        print(f"trees c_in {c_in} k {k}: channel use {uc.min()}..{uc.max()}, position use {up.min()}..{up.max()}, "
              f"trees with a repeated leaf {dup:.0%}, trees on 2 channels {np.mean(ch.min(1) != ch.max(1)):.0%}")
        assert dup == 0
    print("L02_WIRE_SELFTEST_PASS")
