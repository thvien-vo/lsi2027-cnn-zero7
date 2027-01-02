#!/usr/bin/env python3
"""Validate the R3 testbench inputs before compiling. No external packages or dataset required."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]


def words(path, count, bits):
    tokens = path.read_text(encoding="ascii").split()
    if len(tokens) != count:
        raise ValueError(f"{path.name}: expected {count} words, got {len(tokens)}")
    digits = (bits + 3) // 4
    valid = re.compile(r"[0-9a-fA-F]{1,%d}" % digits).fullmatch
    for i, token in enumerate(tokens):
        if not valid(token) or int(token, 16) >= 1 << bits:
            raise ValueError(f"{path.name}: invalid {bits}-bit word at index {i}")
    return tokens


def check(root, requested, spi=False):
    vec = root / "tb/r3/vec"
    mem = root / "rtl/mem/r3"
    # The core's abort tests also access images 1, 2 and 3, even with N=1.
    tokens = (vec / "info.mem").read_text(encoding="ascii").split()
    if not tokens or not re.fullmatch(r"[0-9a-fA-F]{1,2}", tokens[0]):
        raise ValueError("info.mem: missing or invalid image count")
    count = int(tokens[0], 16)
    if not 4 <= count <= 128 or not 1 <= requested <= count:
        raise ValueError(f"info.mem: requested {requested} images, available {count} (capacity 4..128)")
    info = [int(w, 16) for w in words(vec / "info.mem", 1 + 5 * count, 8)]
    allowed = ((1,), (1, 2), (2,), (1, 2, 4), (4,))
    for i, entry in enumerate(info[1:]):
        if entry >> 4 not in allowed[i % 5] or (entry & 15) > 3:
            raise ValueError(f"info.mem: invalid label or view count at image {i // 5}, mode {i % 5}")
    if spi and not any(w >> 4 == 4 for w in info[4::5]):
        raise ValueError("info.mem: SPI reset test requires a four-view image in mode 3")
    words(vec / "img.mem", count * 3072, 8)
    words(vec / "gold.mem", count * 16, 20)
    if not spi:
        for i in range(2):
            words(vec / f"trace_{i}.mem", 2 * 17920, 32)
    for i in range(24):
        words(mem / f"w{i:02}.mem", 512, 72)
    for i in range(3):
        words(mem / f"t{i}.mem", 1024, 36)
    words(mem / "stem_t.mem", 64, 39)
    words(mem / "head_b.mem", 4, 16)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--spi", action="store_true")
    args = parser.parse_args()
    try:
        available = check(ROOT, args.count, args.spi)
    except (OSError, ValueError) as exc:
        sys.exit(f"INPUT FAIL: {exc}")
    print(f"INPUT_OK {args.count} requested, {available} available")
