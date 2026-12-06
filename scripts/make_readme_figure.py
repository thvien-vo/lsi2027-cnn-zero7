"""Draw results/figures/predictions_grid.png: 16 test vectors with true and predicted labels.

The predicted label is the one the RTL sends back through SPI in the top-level simulation
(log lines "image N: frame ..; label P (golden G); ..." written by tb/test_top.py), not a value
recomputed in Python. The script checks that it equals the golden model label (line 1 of
tb/vectors/label_XXX.txt); the true label is line 2.

Selection (rows = true class cat, dog, deer, horse; 4 images per row): wrong predictions among
the "random" vectors of tb/vectors/manifest.json first (at most 2 per class), then the
lowest-numbered correctly classified vectors. Images are drawn 4x larger, nearest neighbour.
Black border = correct, red border = wrong. The grid shows examples; it is not an accuracy
measurement (the 50 vectors include hard cases).

Usage (from the repository root):
  python scripts/make_readme_figure.py --select          # print the image numbers
  IMAGES=<that list> python scripts/run_top.py > reports/sim_top_grid.log 2>&1
  python scripts/make_readme_figure.py [--log reports/sim_top_grid.log]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
VEC = ROOT / "tb" / "vectors"
OUT = ROOT / "results" / "figures" / "predictions_grid.png"
CLASSES = ["cat", "dog", "deer", "horse"]
PER_CLASS = 4
MAX_WRONG_PER_CLASS = 2

SCALE = 4                    # 32 x 32 pixels -> 128 x 128
BORDER = 6
GAP = 14
MARGIN = 16
TEXT_H = 32
LEGEND_H = 40
BLACK = (0, 0, 0)
RED = (200, 0, 0)
WHITE = (255, 255, 255)

LOG_LINE = re.compile(r"image (\d+): frame ([0-9A-F ]+); label (\d+) \(golden (\d+)\)")


def read_labels(i):
    """(golden, true) of vector i; true is -1 for synthetic images."""
    g, t = (int(v) for v in (VEC / f"label_{i:03d}.txt").read_text().split()[:2])
    return g, t


def select():
    """Image numbers, row by row (true class 0..3), sorted by number inside a row."""
    manifest = {m["index"]: m["category"] for m in json.loads((VEC / "manifest.json").read_text())}
    rows = []
    for c in range(len(CLASSES)):
        wrong = [i for i in manifest if manifest[i] == "random"
                 and read_labels(i)[1] == c and read_labels(i)[0] != c]
        right = [i for i in sorted(manifest) if read_labels(i)[1] == c and read_labels(i)[0] == c]
        rows.append(sorted((sorted(wrong)[:MAX_WRONG_PER_CLASS] + right)[:PER_CLASS]))
    flat = [i for r in rows for i in r]
    n_wrong = sum(read_labels(i)[0] != read_labels(i)[1] for i in flat)
    assert all(len(r) == PER_CLASS for r in rows), f"not enough vectors for every class: {rows}"
    assert n_wrong >= 1, "the selection has no wrong prediction"
    return rows


def read_predictions(log):
    """{image: predicted label} from a test_top log (last line of an image wins)."""
    pred = {}
    for m in LOG_LINE.finditer(Path(log).read_text(errors="replace")):
        pred[int(m.group(1))] = int(m.group(3))
    return pred


def read_image(i):
    """img_XXX.hex is 3,072 bytes in wire order (row, column, R, G, B)."""
    v = [int(t, 16) for t in (VEC / f"img_{i:03d}.hex").read_text().split()]
    assert len(v) == 3072, f"img_{i:03d}.hex has {len(v)} bytes"
    return np.array(v, dtype=np.uint8).reshape(32, 32, 3)


def draw(rows, pred):
    bold = ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(
        family="DejaVu Sans", weight="bold"), fallback_to_default=False), 15)
    cell_w = 32 * SCALE + 2 * BORDER
    cell_h = cell_w + TEXT_H
    width = 2 * MARGIN + PER_CLASS * cell_w + (PER_CLASS - 1) * GAP
    height = 2 * MARGIN + len(rows) * cell_h + (len(rows) - 1) * GAP + LEGEND_H
    canvas = Image.new("RGB", (width, height), WHITE)
    d = ImageDraw.Draw(canvas)
    for r, row in enumerate(rows):
        for k, i in enumerate(row):
            g, t = read_labels(i)
            assert pred[i] == g, f"image {i}: RTL label {pred[i]} != golden {g}"
            ok = pred[i] == t
            colour = BLACK if ok else RED
            x = MARGIN + k * (cell_w + GAP)
            y = MARGIN + r * (cell_h + GAP)
            d.rectangle([x, y, x + cell_w - 1, y + cell_w - 1], fill=colour)
            big = np.repeat(np.repeat(read_image(i), SCALE, axis=0), SCALE, axis=1)
            canvas.paste(Image.fromarray(big, "RGB"), (x + BORDER, y + BORDER))
            text = f"{CLASSES[t]} / {CLASSES[pred[i]]}"
            tw = d.textlength(text, font=bold)
            d.text((x + (cell_w - tw) / 2, y + cell_w + 6), text, font=bold, fill=colour)
    # legend
    y = height - MARGIN - 18
    x = MARGIN
    for colour, label in ((BLACK, "correct"), (RED, "wrong")):
        d.rectangle([x, y, x + 15, y + 15], fill=colour)
        d.text((x + 22, y), label, font=bold, fill=BLACK)
        x += 22 + int(d.textlength(label, font=bold)) + 24
    d.text((x, y), "text: true / predicted", font=bold, fill=BLACK)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--select", action="store_true", help="print the image numbers and exit")
    ap.add_argument("--log", default=str(ROOT / "reports" / "sim_top_grid.log"),
                    help="test_top log with the RTL labels of the selected images")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    rows = select()
    flat = [i for r in rows for i in r]
    if a.select:
        print(",".join(str(i) for i in flat))
        return 0
    if not Path(a.log).is_file():
        print(f"ERROR: log {a.log} not found; run test_top with IMAGES={','.join(str(i) for i in flat)}",
              file=sys.stderr)
        return 1
    pred = read_predictions(a.log)
    missing = [i for i in flat if i not in pred]
    if missing:
        print(f"ERROR: no RTL label for images {missing} in {a.log}; run test_top with "
              f"IMAGES={','.join(str(i) for i in flat)}", file=sys.stderr)
        return 1
    img = draw(rows, pred)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    wrong = [i for i in flat if pred[i] != read_labels(i)[1]]
    print(f"{out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: {img.width}x{img.height} px, "
          f"{len(flat)} images, wrong {wrong} ({len(wrong)}/{len(flat)}), RTL label = golden label for all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
