#!/usr/bin/env python3
"""Raspberry Pi 5 host for the ZERO7 classifiers (W1A2-R2, W1A2-R3, INT8 CNN: same SPI protocol).

Protocol (spec/system_spec.md, section 6): SPI0 CE0, mode 0. One frame of exactly 3,072 bytes
(32x32 RGB, row by row) sends an image; GPIO25 (done) goes high; a 6-byte frame reads
[0x5A, label, cycles big-endian]. cycles = clk_sys cycles from image byte 0 to the label.

  python3 host/zero7_host.py probe                       # link check before anything else
  python3 host/zero7_host.py vectors --vec tb/w1a2_r3/vec --mode 3
  python3 host/zero7_host.py image photo.jpg
  python3 host/zero7_host.py folder photos/              # photos/cat/*.jpg .. photos/horse/*.jpg
  python3 host/zero7_host.py camera                      # live, needs picamera2 or a USB camera
  add --clk 120 for a 120 MHz bitstream, --sclk 20 for a slower SPI clock, --sim to exercise probe or vectors using a lookup table

Needs: spidev and gpiod (python3-spidev, python3-libgpiod), numpy; Pillow for image files.
/boot/firmware/config.txt: dtparam=spi=on. Keep GPIO 6, 13, 19 as inputs, the FPGA drives the LEDs.
"""
import argparse, csv, math, sys, time
from pathlib import Path
import numpy as np

NAMES = ["cat", "dog", "deer", "horse"]
NBYTES = 3072
DONE_GPIO = 25


class LinkError(RuntimeError):
    pass


class Board:
    """spidev + the done pin. Image frames at sclk, result frames at result_sclk (spec: <= clk/8)."""

    def __init__(self, sclk, result_sclk):
        import spidev
        buf = Path("/sys/module/spidev/parameters/bufsiz")
        if buf.exists() and int(buf.read_text()) < NBYTES:
            raise LinkError(f"spidev bufsiz is {buf.read_text().strip()}, needs at least {NBYTES}: an image must be one frame")
        self.spi = spidev.SpiDev()
        self.spi.open(0, 0)
        self.spi.mode = 0
        self.spi.bits_per_word = 8
        self.sclk, self.result_sclk = int(sclk * 1e6), int(result_sclk * 1e6)
        self._open_done()

    def _open_done(self):
        """GPIO25 on the header controller, which is gpiochip0 or gpiochip4 depending on the kernel."""
        import gpiod
        v2 = hasattr(gpiod, "request_lines")
        for path in sorted(Path("/dev").glob("gpiochip*")):
            chip = gpiod.Chip(str(path))
            if "rp1" not in (chip.get_info().label if v2 else chip.label()):
                continue
            if v2:
                from gpiod.line import Direction, Value
                req = gpiod.request_lines(str(path), consumer="zero7",
                                          config={DONE_GPIO: gpiod.LineSettings(direction=Direction.INPUT)})
                self.done = lambda: req.get_value(DONE_GPIO) == Value.ACTIVE
            else:
                line = chip.get_line(DONE_GPIO)
                line.request(consumer="zero7", type=gpiod.LINE_REQ_DIR_IN)
                self.done = lambda: line.get_value() == 1
            return
        raise LinkError("no RP1 GPIO chip found: this script expects a Raspberry Pi 5")

    def send(self, data):
        self.spi.xfer3(list(data), self.sclk)

    def read(self, n=6):
        return bytes(self.spi.xfer3([0] * n, self.result_sclk))


class SimBoard:
    """Protocol stub. Its labels come from the fixtures and its cycle counter is synthetic."""

    def __init__(self, table, cycles):
        self.table, self.cyc, self.state = table, cycles, "wait"

    def send(self, data):
        if self.state == "wait" and len(data) == NBYTES:
            self.state, self.label = "done", self.table.get(bytes(data), 0)

    def done(self):
        return self.state == "done"

    def read(self, n=6):
        if self.state != "done":
            return bytes(n)
        out = bytes([0x5A, self.label]) + int(self.cyc).to_bytes(4, "big") + bytes(max(0, n - 6))
        if n >= 6:
            self.state = "wait"
        return out[:n]


def wait_idle(b, timeout=0.01):
    """Give the synchronized CS edge time to clear done after a complete read."""
    deadline = time.perf_counter() + timeout
    while b.done():
        if time.perf_counter() >= deadline:
            raise LinkError("done stayed high after a six-byte read; check CE0 and result SCLK")


def classify(b, data, timeout=0.1):
    """Send one image, wait for done, read the result. Returns label, cycles, host seconds."""
    data = bytes(data)
    if len(data) != NBYTES:
        raise ValueError(f"image has {len(data)} bytes")
    if b.done():                            # discard a stale result before sending the next image
        b.read()
        wait_idle(b)
    t0 = time.perf_counter()
    b.send(data)
    while not b.done():
        if time.perf_counter() - t0 > timeout:
            raise LinkError("done stayed low: frame dropped (length, SCLK too fast) or FPGA not configured")
    r = b.read()
    t1 = time.perf_counter()
    if len(r) != 6 or r[0] != 0x5A or r[1] > 3:
        raise LinkError(f"bad result frame {r.hex()} ({len(r)} bytes): expected 5A, label and four cycle bytes")
    cycles = int.from_bytes(r[2:], "big")
    if not cycles:
        raise LinkError(f"bad result frame {r.hex()}: cycle count is zero")
    wait_idle(b)
    return r[1], cycles, t1 - t0


def to_rgb32(im):
    """PIL image -> 32x32 RGB bytes: centre square, box filter (area average) as in the training data."""
    from PIL import Image
    im = im.convert("RGB")
    s = min(im.size)
    x, y = (im.width - s) // 2, (im.height - s) // 2
    return np.asarray(im.crop((x, y, x + s, y + s)).resize((32, 32), Image.BOX), np.uint8).tobytes()


def load_vectors(vec, mode):
    """Read image bytes and all five (expected view count, label) entries per image."""
    if mode not in range(5):
        raise ValueError("mode must be 0..4")
    def read(name):
        try:
            return bytes(int(x, 16) for x in (vec / name).read_text(encoding="ascii").split())
        except ValueError as exc:
            raise ValueError(f"{name}: invalid hex byte") from exc
    info = read("info.mem")
    if not info or not info[0] or len(info) != 1 + 5 * info[0]:
        raise ValueError("info.mem: expected a nonzero image count and five entries per image")
    choices = ((1,), (1, 2), (2,), (1, 2, 4), (4,))
    for i, entry in enumerate(info[1:]):
        if (entry & 15) > 3 or (entry >> 4) not in choices[i % 5]:
            raise ValueError(f"info.mem: invalid label or view count at image {i // 5}, mode {i % 5}")
    img = read("img.mem")
    if len(img) != NBYTES * info[0]:
        raise ValueError(f"img.mem: expected {NBYTES * info[0]} bytes, got {len(img)}")
    return [(img[NBYTES * i:NBYTES * (i + 1)], word & 15, word >> 4)
            for i, word in enumerate(info[1 + mode::5])]


def cmd_probe(b, a):
    """A short frame must be ignored, a full one answered, a second read must be empty."""
    ramp = bytes((i * 7) & 255 for i in range(NBYTES))
    if b.done():
        b.read()
        wait_idle(b)
    idle = b.read()
    print("read while idle      ", idle.hex(), "ok" if idle == bytes(6) else "UNEXPECTED (MISO must be 0; is the FPGA configured?)")
    b.send(ramp[:100]); time.sleep(0.02)
    short = b.done()
    print("100-byte frame       ", "UNEXPECTED: accepted" if short else "dropped, ok")
    res = [classify(b, ramp) for _ in range(5)]
    stable = len({r[0] for r in res}) == 1
    if not a.sim:
        # Gaps inserted by the host are included in cycles, even for identical images.
        print("3,072-byte frame x5  ", f"label {NAMES[res[0][0]]}, cycles {[r[1] for r in res]}",
              "ok" if stable else "labels differ")
        print("LEDs must now show   ", ["red", "green", "blue", "red+green+blue"][res[-1][0]])
    idle_after = b.read()
    if idle_after != bytes(6) or b.done():
        print("UNEXPECTED result after the first full read", idle_after.hex())
    good = idle == bytes(6) and not short and stable and idle_after == bytes(6) and not b.done()
    print(("SIM_" if a.sim else "") + ("PROBE_PASS" if good else "PROBE_FAIL"))
    return good


def cmd_vectors(b, a):
    """The bit-exact test images of the RTL regression: every label must match the golden model."""
    rows, bad = [], 0
    for rep in range(a.repeat):
        for i, (data, lab, passes) in enumerate(a.vectors):
            got, cyc, sec = classify(b, data)
            bad += got != lab
            row = dict(rep=rep, image=i, golden=NAMES[lab], expected_passes=passes)
            if a.sim:
                row.update(simulated_label=NAMES[got], source="fixture_lookup")
            else:
                row.update(board=NAMES[got], cycles=cyc, fpga_ms=round(cyc / (a.clk * 1e3), 4),
                           host_ms=round(sec * 1e3, 4))
            rows.append(row)
            if got != lab:
                print(f"image {i}: board {NAMES[got]}, golden {NAMES[lab]}")
    if a.sim:
        write_csv(rows, a)
        print(f"SIM_VECTORS_{'FAIL' if bad else 'PASS'} {len(rows) - bad}/{len(rows)} protocol loopbacks")
    else:
        report(rows, a)
        for p in sorted({r["expected_passes"] for r in rows}):
            c = [r["fpga_ms"] for r in rows if r["expected_passes"] == p]
            print(f"  expected {p} pass(es): {len(c)} images, FPGA {min(c):.3f} .. {max(c):.3f} ms")
        print(f"{'VECTORS_PASS' if not bad else 'VECTORS_FAIL'} {len(rows) - bad}/{len(rows)} labels equal to the golden model")
    return not bad


def cmd_image(b, a):
    from PIL import Image
    for f in a.files:
        lab, cyc, sec = classify(b, to_rgb32(Image.open(f)))
        print(f"{f}: {NAMES[lab]}  FPGA {cyc / (a.clk * 1e3):.3f} ms, host {sec * 1e3:.3f} ms")
    return True


def cmd_folder(b, a):
    from PIL import Image
    rows = []
    for k, name in enumerate(NAMES):
        for f in sorted((Path(a.dir) / name).glob("*")):
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            lab, cyc, sec = classify(b, to_rgb32(Image.open(f)))
            rows.append(dict(image=f"{name}/{f.name}", golden=name, board=NAMES[lab], cycles=cyc,
                             fpga_ms=round(cyc / (a.clk * 1e3), 4), host_ms=round(sec * 1e3, 4)))
    if not rows:
        print("no images: expected", ", ".join(f"{a.dir}/{n}/*.jpg" for n in NAMES))
        return False
    report(rows, a)
    print("rows = true, columns = board:", *NAMES)
    for t in NAMES:
        print(f"  {t:6s}", *(f"{sum(r['golden'] == t and r['board'] == p for r in rows):5d}" for p in NAMES))
    print(f"accuracy {100 * np.mean([r['golden'] == r['board'] for r in rows]):.2f} % of {len(rows)}")
    return True


def cmd_camera(b, a):
    from PIL import Image
    try:
        from picamera2 import Picamera2
        cam = Picamera2(); cam.configure(cam.create_preview_configuration(main={"size": (640, 480), "format": "BGR888"})); cam.start()
        grab = lambda: cam.capture_array()[:, :, :3]                          # BGR888 is R, G, B in memory
    except ImportError:
        import cv2
        cam = cv2.VideoCapture(0)
        grab = lambda: cam.read()[1][:, :, ::-1]
    n, t = 0, time.perf_counter()
    while True:
        lab, cyc, sec = classify(b, to_rgb32(Image.fromarray(np.ascontiguousarray(grab()))))
        n += 1
        fps = n / (time.perf_counter() - t)
        print(f"\r{NAMES[lab]:6s} FPGA {cyc / (a.clk * 1e3):.3f} ms, host {sec * 1e3:.3f} ms, {fps:.1f} frames/s with camera  ", end="", flush=True)


def report(rows, a):
    c, h = np.array([r["fpga_ms"] for r in rows]), np.array([r["host_ms"] for r in rows])
    print(f"{len(rows)} images | FPGA (byte 0 to label) mean {c.mean():.3f} ms, min {c.min():.3f}, max {c.max():.3f}"
          f" | host (send + wait + read) mean {h.mean():.3f} ms, median {np.median(h):.3f}, max {h.max():.3f}")
    write_csv(rows, a)


def write_csv(rows, a):
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
        print("wrote", a.csv)


def main(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    p.add_argument("--clk", type=float, default=100, help="clk_sys of the bitstream in MHz")
    p.add_argument("--sclk", type=float, default=25, help="SCLK of image frames in MHz (at most clk/4)")
    p.add_argument("--result-sclk", type=float, default=10, help="SCLK of result frames in MHz (at most clk/8)")
    p.add_argument("--csv", help="write one line per image")
    p.add_argument("--sim", action="store_true", help="probe/vectors loopback only, no hardware or inference")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("probe").set_defaults(f=cmd_probe)
    q = s.add_parser("vectors"); q.set_defaults(f=cmd_vectors)
    q.add_argument("--vec", default="tb/w1a2_r3/vec")
    q.add_argument("--mode", type=int, choices=range(5), default=3,
        help="select expected results for the compiled mode; does not reconfigure the FPGA")
    q.add_argument("--repeat", type=int, default=1)
    q = s.add_parser("image"); q.add_argument("files", nargs="+"); q.set_defaults(f=cmd_image)
    q = s.add_parser("folder"); q.add_argument("dir"); q.set_defaults(f=cmd_folder)
    s.add_parser("camera").set_defaults(f=cmd_camera)
    a = p.parse_args(argv)
    if not all(math.isfinite(v) and v >= 1e-6 for v in (a.clk, a.sclk, a.result_sclk)):
        p.error("clocks must be finite and at least 1 Hz")
    if a.sclk > a.clk / 4 or a.result_sclk > a.clk / 8:
        p.error(f"SCLK limits at {a.clk:g} MHz: images {a.clk / 4:g}, results {a.clk / 8:g} MHz")
    if a.sim and a.cmd not in ("probe", "vectors"):
        p.error("--sim supports probe and vectors only. Photos and camera need a board.")
    if a.cmd == "vectors":
        if a.repeat < 1:
            p.error("--repeat must be at least 1")
        try:
            a.vectors = load_vectors(Path(a.vec), a.mode)
        except (ValueError, OSError) as e:
            p.error(str(e))
    try:
        if a.sim:
            print("SIMULATION ONLY: fixture lookup, no FPGA inference or timing measurement")
            t = {d: l for d, l, _ in a.vectors} if a.cmd == "vectors" else {}
            b = SimBoard(t, 188415)
        else:
            b = Board(a.sclk, a.result_sclk)
        return 0 if a.f(b, a) else 1
    except (LinkError, OSError, ImportError) as e:
        print("HOST ERROR:", e, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
