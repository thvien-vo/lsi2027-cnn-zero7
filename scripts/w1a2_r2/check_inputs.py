"""Check W1A2-R2 memory files and fixture counts before compilation."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]


def read(path, count, bits):
    tokens = path.read_text(encoding="ascii").split()
    if len(tokens) != count:
        raise ValueError(f"{path.name} needs {count} words, found {len(tokens)}")
    valid = re.compile(r"[0-9a-fA-F]{1,%d}" % ((bits + 3) // 4)).fullmatch
    for i, value in enumerate(tokens):
        if not valid(value) or int(value, 16) >= 1 << bits:
            raise ValueError(f"bad {bits}-bit word in {path.name} at index {i}")
    return tokens


def check(root, requested, spi):
    v = root / 'tb/w1a2_r2/vec'
    m = root / 'rtl/mem/w1a2_r2'
    info = (v / 'info.mem').read_text(encoding='ascii').split()
    if not info or not re.fullmatch(r'[0-9a-fA-F]{1,2}', info[0]):
        raise ValueError('missing or invalid image count in info.mem')
    n = int(info[0], 16)
    if not 1 <= requested <= n <= 128:
        raise ValueError(f'requested {requested} images, found {n}, capacity 128')
    info = [int(x, 16) for x in read(v / 'info.mem', 1 + 5*n, 8)]
    allowed = ((1,), (1, 2), (2,), (1, 2, 4), (4,))
    for i, x in enumerate(info[1:]):
        if (x >> 4) not in allowed[i % 5] or (x & 15) > 3:
            raise ValueError(f'bad label or view count for image {i // 5}, mode {i % 5}')
    if spi and not any(x >> 4 == 4 for x in info[4::5]):
        raise ValueError('SPI reset test needs a four-view image in mode 3')
    read(v / 'img.mem', n * 3072, 8)
    read(v / 'gold.mem', n * 16, 16)
    if not spi:
        read(v / 'trace.mem', 71680, 32)
    for i in range(24):
        read(m / f'w{i:02}.mem', 512, 72)
    for i in range(3):
        read(m / f't{i}.mem', 1024, 36)
    for name, count, bits in [('stem_t', 64, 39), ('stem_w', 64, 27), ('head_w', 8, 64), ('head_b', 4, 16)]:
        read(m / f'{name}.mem', count, bits)
    return n


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=71)
    parser.add_argument('--spi', action='store_true')
    a = parser.parse_args()
    try:
        count = check(ROOT, a.count, a.spi)
    except (ValueError, OSError) as exc:
        sys.exit(f'INPUT FAIL: {exc}')
    print(f'INPUT_OK {a.count} requested, {count} available')
