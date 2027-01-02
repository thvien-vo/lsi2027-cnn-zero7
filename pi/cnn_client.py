#!/usr/bin/env python3
"""Client for the CNN classifier on the ZERO7 board (Raspberry Pi 5, SPI0 CE0).

Sends 32x32 RGB test vectors to the FPGA and compares the returned label with the golden label.
Protocol (spec/system_spec.md, section 6), SPI mode 0, MSB first:
  image frame : 3,072 bytes with CE0 low the whole time; rows top to bottom, pixels left to
                right, R, G, B per pixel
  done        : GPIO25, goes to 1 when the result is ready
  result frame: 6 bytes [0x5A, label, cycles[31:24], [23:16], [15:8], [7:0]]; done returns to 0

Board safety: the FPGA drives GPIO6, 13, 19 (LEDs), GPIO25 (done) and GPIO9 (MISO). The Pi must
never drive them. Their functions are checked before SPI or any GPIO is opened.

Needs only the standard library, spidev and gpiozero.
Example: python3 cnn_client.py --vectors . --count 10 --pause 1
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

IMAGE_BYTES = 3072
RESULT_BYTES = 6
CRC_RESULT_BYTES = 10              # debug bitstream of r4: then the CRC-32 of the image, MSB first
HEADER = 0x5A
CLK_SYS_HZ = 100e6                 # default clock, see --clk-mhz
COMPUTE_CYCLES = 123711            # clk_sys cycles from the last image byte to the label (f0)
# r3 answers after 1, 2 or 4 views. The value is one view at 120 MHz and 25 MHz SCLK, simulated;
# 2 and 4 views take 242,034 and 548,008 cycles. It was not measured on the board.
# r4 is the same network with a shorter wait: one view at 150 MHz and 25 MHz SCLK, simulated.
DESIGN_CYCLES = {"f0": COMPUTE_CYCLES, "r3": 89047, "r4": 49561}
MAX_IMAGE_HZ = 25_000_000          # clk_sys / 4 of f0, the highest speed tested on the board
MAX_RESULT_HZ = 12_500_000         # clk_sys / 8 of f0, the highest speed tested on the board
DEFAULT_HZ = 1_000_000
# (clk_sys in MHz, image speed, result speed) without options; other designs: 100 MHz and 1 MHz
DESIGN_DEFAULTS = {"r4": (150.0, MAX_IMAGE_HZ, MAX_RESULT_HZ)}
PI5_SPI_CLOCK_HZ = 200_000_000     # clock of the SPI blocks in the RP1 chip of the Raspberry Pi 5
DONE_TIMEOUT_S = 1.0
CLEAR_TIMEOUT_S = 0.010

DONE_GPIO = 25
MISO_GPIO = 9
FPGA_DRIVEN = (6, 9, 13, 19, 25)
BUFSIZ_PATH = "/sys/module/spidev/parameters/bufsiz"

CLASSES = ("cat", "dog", "deer", "horse")
LEDS = ("red", "green", "blue", "red+green+blue")


def add_design_options(ap):
    """Options that describe the bitstream; the defaults are the int8 network F0 at 100 MHz."""
    ap.add_argument("--design", choices=sorted(DESIGN_CYCLES), default="f0",
                    help="network in the FPGA: f0 (default), r3 or r4")
    ap.add_argument("--clk-mhz", type=float, metavar="MHZ",
                    help="clk_sys of the bitstream (default 100, or 150 with --design r4; the r3 "
                         "bitstream uses 120)")
    ap.add_argument("--experimental-spi", action="store_true",
                    help="allow speeds above the tested %d and %d Hz, up to clk_sys/4 for images and "
                         "clk_sys/8 for results" % (MAX_IMAGE_HZ, MAX_RESULT_HZ))


def apply_design_defaults(args):
    """Fill --clk-mhz, --speed and --read-speed if they were not given."""
    clk_mhz, image_hz, result_hz = DESIGN_DEFAULTS.get(
        args.design, (CLK_SYS_HZ / 1e6, DEFAULT_HZ, DEFAULT_HZ))
    args.clk_mhz = clk_mhz if args.clk_mhz is None else args.clk_mhz
    args.speed = image_hz if args.speed is None else args.speed
    args.read_speed = result_hz if args.read_speed is None else args.read_speed


def pi5_sclk(speed_hz):
    """SCLK that the Linux driver of the Raspberry Pi 5 makes: 200 MHz over an even divider."""
    return PI5_SPI_CLOCK_HZ / (min(-(-PI5_SPI_CLOCK_HZ // speed_hz) + 1, 0xFFFE) & 0xFFFE)


def check_clock(clk_hz, image_hz, result_hz, experimental=False):
    """Raise SetupError if clk_sys needs lower speeds; warn if a speed was never tested."""
    if not 1e6 <= clk_hz <= 200e6:
        raise SetupError("--clk-mhz must be in 1..200")
    if not experimental:
        # higher speeds are rejected by CnnFpga
        image_hz, result_hz = min(image_hz, MAX_IMAGE_HZ), min(result_hz, MAX_RESULT_HZ)
    if image_hz > clk_hz / 4 or result_hz > clk_hz / 8:
        raise SetupError("at clk_sys %g MHz the image speed is at most %.0f Hz and the result "
                         "speed %.0f Hz" % (clk_hz / 1e6, clk_hz / 4, clk_hz / 8))
    if image_hz > MAX_IMAGE_HZ or result_hz > MAX_RESULT_HZ:
        print("WARNING: experimental SPI speed, not tested on the board: image %d Hz (SCLK %.3f MHz "
              "on a Raspberry Pi 5), result %d Hz (SCLK %.3f MHz)"
              % (image_hz, pi5_sclk(image_hz) / 1e6, result_hz, pi5_sclk(result_hz) / 1e6), flush=True)


class CnnError(Exception):
    """Base class of every error raised by this client."""


class SetupError(CnnError):
    """The link cannot be used; no image was sent."""


class NotReadyError(CnnError):
    """done is 1 before an image is sent."""


class DoneTimeoutError(CnnError):
    """done did not go to 1 after an image."""


class HeaderError(CnnError):
    """Byte 0 of the result frame is not 0x5A."""


class LabelError(CnnError):
    """The label is not in 0..3."""


class DoneNotClearedError(CnnError):
    """done did not return to 0 after the result frame."""


def hex_bytes(data):
    return " ".join("%02X" % b for b in data)


def label_name(label):
    return "%d (%s)" % (label, CLASSES[label]) if 0 <= label < len(CLASSES) else "%d (none)" % label


def check_pins():
    """Raise SetupError unless the Pi leaves every FPGA-driven pin undriven."""
    cmd = ["pinctrl", "get", ",".join(str(p) for p in FPGA_DRIVEN)]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SetupError("pin check: cannot run '%s': %s" % (" ".join(cmd), exc)) from exc
    if run.returncode != 0:
        raise SetupError("pin check: '%s' failed with code %d: %s"
                         % (" ".join(cmd), run.returncode, (run.stderr or run.stdout).strip()))

    # example line: " 9: a0    pn | hi // GPIO9 = SPI0_MISO"
    pins = {}
    for line in run.stdout.splitlines():
        m = re.match(r"\s*(\d+):\s*(\S+).*//.*=\s*(\S+)", line)
        if m:
            pins[int(m.group(1))] = (m.group(2), m.group(3), line.strip())
    for pin in FPGA_DRIVEN:
        if pin not in pins:
            raise SetupError("pin check: no line for GPIO%d in the pinctrl output" % pin)
        func, name, line = pins[pin]
        if func == "op":
            raise SetupError("pin check: GPIO%d is an output of the Pi, but the FPGA drives it: %s"
                             % (pin, line))
        if pin == MISO_GPIO:
            if name != "SPI0_MISO":
                raise SetupError("pin check: GPIO9 is not SPI0_MISO (is SPI enabled?): %s" % line)
        elif func not in ("no", "ip"):
            # an alternate function (for example PWM on GPIO13 and GPIO19) can drive the pin
            raise SetupError("pin check: GPIO%d must be unused or an input: %s" % (pin, line))


def check_bufsiz():
    """Raise SetupError if the spidev driver cannot send an image in one transfer."""
    try:
        size = int(Path(BUFSIZ_PATH).read_text())
    except (OSError, ValueError) as exc:
        raise SetupError("cannot read %s (is SPI enabled?): %s" % (BUFSIZ_PATH, exc)) from exc
    if size < IMAGE_BYTES:
        raise SetupError("spidev bufsiz is %d bytes, but an image needs one transfer of %d bytes; "
                         "set spidev.bufsiz to 4096 or more" % (size, IMAGE_BYTES))


class CnnFpga:
    """Context manager for the link to the FPGA."""

    def __init__(self, image_hz=DEFAULT_HZ, result_hz=DEFAULT_HZ, max_image_hz=MAX_IMAGE_HZ,
                 max_result_hz=MAX_RESULT_HZ, check_crc=False):
        if not 0 < image_hz <= max_image_hz:
            raise SetupError("image speed %d Hz is outside 1..%d Hz" % (image_hz, max_image_hz))
        if not 0 < result_hz <= max_result_hz:
            raise SetupError("result speed %d Hz is outside 1..%d Hz" % (result_hz, max_result_hz))
        self.image_hz = image_hz
        self.result_hz = result_hz
        self.stale_result = None       # result frame discarded at start, if any
        self.result_bytes = CRC_RESULT_BYTES if check_crc else RESULT_BYTES
        self.last_split = None         # (image transfer, wait for done, result read) in seconds
        self.last_crc = None           # with check_crc: (CRC-32 of the sent image, CRC-32 from the FPGA)
        self._done = None
        self._spi = None

    def __enter__(self):
        check_pins()
        check_bufsiz()
        try:
            self._open()
            if self._done_level():
                self.stale_result = self._read_result()
                if not self._wait_done(0, CLEAR_TIMEOUT_S):
                    raise SetupError("done (GPIO25) was 1 at start and stays 1 after one result "
                                     "frame (%s)" % hex_bytes(self.stale_result))
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc_info):
        self.close()

    def _open(self):
        try:
            import spidev
            from gpiozero import DigitalInputDevice
        except ImportError as exc:
            raise SetupError("missing Python module: %s" % exc) from exc
        try:
            self._done = DigitalInputDevice(DONE_GPIO, pull_up=False)
        except Exception as exc:       # gpiozero has several unrelated error types
            raise SetupError("cannot open GPIO%d as an input: %s" % (DONE_GPIO, exc)) from exc
        try:
            self._spi = spidev.SpiDev()
            self._spi.open(0, 0)
            self._spi.mode = 0
            self._spi.bits_per_word = 8
            self._spi.max_speed_hz = self.image_hz
            lsb_first = self._spi.lsbfirst
        except OSError as exc:
            raise SetupError("cannot set up /dev/spidev0.0: %s" % exc) from exc
        if lsb_first:
            raise SetupError("/dev/spidev0.0 is set to LSB first, expected MSB first")

    def close(self):
        if self._spi is not None:
            self._spi.close()
            self._spi = None
        if self._done is not None:
            self._done.close()
            self._done = None

    def _done_level(self):
        return 1 if self._done.value else 0

    def _wait_done(self, level, timeout_s):
        # Poll the pin level: edge events arrive through a thread and may be out of date.
        # The level is read after the clock, so the last read is never before the deadline.
        deadline = time.perf_counter() + timeout_s
        while True:
            now = time.perf_counter()
            if self._done_level() == level:
                return True
            if now >= deadline:
                return False

    def _read_result(self):
        return bytes(self._spi.xfer2([0] * self.result_bytes, self.result_hz))

    def classify(self, image_bytes):
        """Send one image; return (label, cycles, round-trip seconds).

        The round trip runs from the start of the image transfer to the end of the result frame.
        """
        if len(image_bytes) != IMAGE_BYTES:
            raise ValueError("an image must have exactly %d bytes, got %d"
                             % (IMAGE_BYTES, len(image_bytes)))
        self.last_split = self.last_crc = None
        tx = list(image_bytes)
        if self._done_level():
            raise NotReadyError("done is 1 before the image is sent")

        start = time.perf_counter()
        # xfer2 is one ioctl with one transfer: CE0 stays low for the whole image
        self._spi.xfer2(tx, self.image_hz)
        sent = time.perf_counter()
        if not self._wait_done(1, DONE_TIMEOUT_S):
            raise DoneTimeoutError("timeout: done did not go to 1 within %.1f s after the image"
                                   % DONE_TIMEOUT_S)
        ready = time.perf_counter()
        res = self._read_result()
        end = time.perf_counter()
        elapsed = end - start
        self.last_split = (sent - start, ready - sent, end - ready)
        cleared = self._wait_done(0, CLEAR_TIMEOUT_S)

        if res[0] != HEADER:
            raise HeaderError("wrong header: expected 5A in byte 0, received %s" % hex_bytes(res))
        if res[1] >= len(CLASSES):
            raise LabelError("label out of range: %d, received %s" % (res[1], hex_bytes(res)))
        if not cleared:
            raise DoneNotClearedError("done not cleared: still 1 %.0f ms after the result frame %s"
                                      % (CLEAR_TIMEOUT_S * 1e3, hex_bytes(res)))
        if self.result_bytes == CRC_RESULT_BYTES:
            self.last_crc = (zlib.crc32(image_bytes), int.from_bytes(res[6:10], "big"))
        return res[1], int.from_bytes(res[2:6], "big"), elapsed

    def recover(self):
        """Bring done back to 0 after an error; return True if a new image can be sent."""
        if self._done_level():
            self._read_result()
        return self._wait_done(0, CLEAR_TIMEOUT_S)


def load_vectors(folder, start, count):
    """Return [(index, source, golden label, true label, image bytes)] for the chosen range."""
    folder = Path(folder).expanduser()
    try:
        entries = {e["index"]: e for e in json.loads((folder / "manifest.json").read_text())}
        if count < 1 or start < 0:
            raise ValueError("--count must be at least 1 and --start at least 0")
        vectors = []
        for i in range(start, start + count):
            if i not in entries:
                raise ValueError("vector %d is not in manifest.json (%d vectors)" % (i, len(entries)))
            entry = entries[i]
            image = bytes(int(t, 16) for t in (folder / ("img_%03d.hex" % i)).read_text().split())
            if len(image) != IMAGE_BYTES:
                raise ValueError("img_%03d.hex has %d bytes, expected %d"
                                 % (i, len(image), IMAGE_BYTES))
            labels = [int(t) for t in (folder / ("label_%03d.txt" % i)).read_text().split()]
            if labels != [entry["golden_label"], entry["true_label"]]:
                raise ValueError("label_%03d.txt does not agree with manifest.json" % i)
            vectors.append((i, entry["source"], labels[0], labels[1], image))
        return vectors
    except (OSError, ValueError, KeyError) as exc:
        raise SetupError("vectors: %s" % exc) from exc


def run_vectors(fpga, vectors, pause_s, stats, clk_hz=CLK_SYS_HZ):
    """Classify every vector; update stats and return the list of measured cycles."""
    cycles_seen = []
    for index, source, golden, true, image in vectors:
        head = "%3d %-12s golden %-9s true %-9s" % (index, source, label_name(golden),
                                                    label_name(true))
        stats["images"] += 1
        try:
            label, cycles, elapsed = fpga.classify(image)
        except CnnError as exc:
            stats["errors"] += 1
            print("%s ERROR %s" % (head, exc), flush=True)
            if not fpga.recover():
                print("STOP: done stays 1, the FPGA cannot be recovered")
                break
        else:
            match = label == golden
            stats["match" if match else "mismatch"] += 1
            cycles_seen.append(cycles)
            # the LEDs show the label that the FPGA returned
            print("%s fpga %-9s %-8s cycles %d (%.3f ms) round trip %.3f ms LEDs %s"
                  % (head, label_name(label), "MATCH" if match else "MISMATCH", cycles,
                     cycles / clk_hz * 1e3, elapsed * 1e3, LEDS[label]), flush=True)
        if pause_s > 0:
            time.sleep(pause_s)
    return cycles_seen


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run test vectors on the ZERO7 CNN classifier.")
    ap.add_argument("--vectors", required=True, metavar="DIR",
                    help="folder with manifest.json, img_*.hex and label_*.txt")
    ap.add_argument("--count", type=int, default=10, metavar="N", help="number of images")
    ap.add_argument("--start", type=int, default=0, metavar="K", help="index of the first image")
    ap.add_argument("--speed", type=int, metavar="HZ",
                    help="SPI speed of image frames (default %d, or %d with --design r4), at most %d "
                         "without --experimental-spi" % (DEFAULT_HZ, MAX_IMAGE_HZ, MAX_IMAGE_HZ))
    ap.add_argument("--read-speed", type=int, metavar="HZ",
                    help="SPI speed of result frames (default %d, or %d with --design r4), at most %d "
                         "without --experimental-spi" % (DEFAULT_HZ, MAX_RESULT_HZ, MAX_RESULT_HZ))
    ap.add_argument("--pause", type=float, default=0.0, metavar="S",
                    help="seconds to wait after each image, to observe the LEDs")
    add_design_options(ap)
    args = ap.parse_args(argv)
    apply_design_defaults(args)
    limits = (args.clk_mhz * 1e6 / 4, args.clk_mhz * 1e6 / 8) if args.experimental_spi else ()
    clk_hz, compute_cycles = args.clk_mhz * 1e6, DESIGN_CYCLES[args.design]

    stats = {"images": 0, "match": 0, "mismatch": 0, "errors": 0}
    try:
        check_clock(clk_hz, args.speed, args.read_speed, args.experimental_spi)
        vectors = load_vectors(args.vectors, args.start, args.count)
        with CnnFpga(args.speed, args.read_speed, *limits) as fpga:
            if fpga.stale_result is not None:
                print("done was 1 at start: discarded an old result (%s)"
                      % hex_bytes(fpga.stale_result))
            minimum = (IMAGE_BYTES - 1) * 8 * clk_hz / args.speed + compute_cycles
            print("Theoretical minimum at %d Hz: %.0f cycles (%.3f ms at %g MHz), including the "
                  "SPI transfer of the image" % (args.speed, minimum, minimum / clk_hz * 1e3,
                                                 args.clk_mhz))
            cycles = run_vectors(fpga, vectors, args.pause, stats, clk_hz)
            if cycles:
                median = statistics.median(cycles)
                print("Measured median: %.0f cycles, %.4f x the theoretical minimum "
                      "(information only)" % (median, median / minimum))
    except SetupError as exc:
        print("SETUP ERROR: %s" % exc)
        print("No image was sent.")
    except OSError as exc:
        print("STOP: SPI or GPIO access failed: %s" % exc)
        stats["errors"] = stats["images"] - stats["match"] - stats["mismatch"]
    except KeyboardInterrupt:
        print("\nSTOP: interrupted by the user")
        stats["errors"] = stats["images"] - stats["match"] - stats["mismatch"]

    if stats["images"] < args.count:
        print("Only %d of %d requested images were processed." % (stats["images"], args.count))
    print("CNN_CLIENT images=%d match=%d mismatch=%d errors=%d speed=%d"
          % (stats["images"], stats["match"], stats["mismatch"], stats["errors"], args.speed))
    return 0 if stats["match"] == args.count else 1


def run_and_exit(main_func):
    """Run main_func and end the process with its exit code, without interpreter shutdown.

    lgpio keeps a daemon thread; at a normal shutdown it can hold a buffer lock, and Python then
    aborts. SPI and GPIO are already closed here by the CnnFpga context manager. For scripts only.
    """
    try:
        code = main_func()
    except SystemExit as exc:          # argparse: --help or wrong arguments
        code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    except KeyboardInterrupt:
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except OSError:                # the reader of a pipe is gone
            pass
    os._exit(code)


if __name__ == "__main__":
    run_and_exit(main)
