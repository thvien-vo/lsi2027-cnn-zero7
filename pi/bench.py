#!/usr/bin/env python3
"""Run the exported test set on the ZERO7 CNN classifier and report accuracy and timing.

Runs on the Raspberry Pi 5 next to cnn_client.py, whose safety checks are all kept. The data
folder comes from python/export_pi_testset.py, or from python/r3/export_r3_testset.py for the
networks R3 and R4 (images.bin, true.bin, golden.bin, meta.json). For R3 add --design r3
--clk-mhz 120, for R4 --design r4. R4 computes the same labels as R3, so both use the R3 folder.
Needs only the standard library, spidev and gpiozero.

Ctrl+C finishes the current image, then prints and saves the results so far. With tee, use
"tee -i": a plain tee is stopped by the same Ctrl+C (the CSV and the log are saved anyway).
--csv and --log append to an existing file.

--check-crc is for the debug bitstream of R4 only (docs/r4.md, "Debug: image CRC"). It compares the
CRC-32 of every sent image with the CRC-32 that the FPGA computed from the received bytes, and adds
the columns of CRC_FIELDS to the CSV, so use a new CSV file.
Example: python3 bench.py --data testset --csv bench.csv --log bench_errors.log
"""
import argparse
import csv
import hashlib
import json
import math
import os
import signal
import statistics
import sys
import time
from pathlib import Path

from cnn_client import (CLK_SYS_HZ, COMPUTE_CYCLES, DEFAULT_HZ, DESIGN_CYCLES, IMAGE_BYTES,
                        MAX_IMAGE_HZ, MAX_RESULT_HZ, CnnError, CnnFpga, DoneNotClearedError,
                        DoneTimeoutError, HeaderError, LabelError, NotReadyError, SetupError,
                        add_design_options, apply_design_defaults, check_clock, hex_bytes, run_and_exit)

MAX_ERRORS = 20
PROGRESS = 500
ERROR_TYPES = ("timeout", "header", "label", "not_cleared", "not_ready", "io")
ERROR_NAME = {DoneTimeoutError: "timeout", HeaderError: "header", LabelError: "label",
              DoneNotClearedError: "not_cleared", NotReadyError: "not_ready"}
CSV_FIELDS = ["time", "speed_hz", "read_speed_hz", "requested", "images", "complete", "match",
              "mismatch", "errors"] + ["err_" + t for t in ERROR_TYPES] + [
              "correct", "accuracy_pct", "cycles_min", "cycles_median", "cycles_max",
              "sclk_est_hz", "round_trip_median_ms", "round_trip_p99_ms", "image_median_ms",
              "wait_median_ms", "result_median_ms"]

CRC_FIELDS = ["crc_checked", "crc_errors"]      # only with --check-crc

stop_requested = False


def on_sigint(signum, frame):
    """First Ctrl+C: stop after the current image. Second Ctrl+C: stop at once."""
    global stop_requested
    stop_requested = True
    signal.signal(signal.SIGINT, signal.default_int_handler)


def say(text):
    """Print; if the reader of the pipe is gone, go on silently so that the files are saved."""
    try:
        print(text, flush=True)
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def now_text():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def load_data(folder, count, design="f0"):
    """Return (images, golden, true) as bytes after the design and SHA-256 checks."""
    folder = Path(folder).expanduser()
    try:
        meta = json.loads((folder / "meta.json").read_text())
        total = meta["count"]
        made_for = meta.get("design", "f0")
        if made_for != {"r4": "r3"}.get(design, design):
            raise ValueError("the golden labels are for the design %s, not %s" % (made_for, design))
        data = []
        for name, size in (("images.bin", IMAGE_BYTES), ("golden.bin", 1), ("true.bin", 1)):
            blob = (folder / name).read_bytes()
            if hashlib.sha256(blob).hexdigest() != meta["sha256"][name]:
                raise ValueError("%s: SHA-256 does not match meta.json" % name)
            if len(blob) != total * size:
                raise ValueError("%s has %d bytes, expected %d" % (name, len(blob), total * size))
            data.append(blob)
    except (OSError, ValueError, KeyError) as exc:
        raise SetupError("data: %s" % exc) from exc
    if not 1 <= count <= total:
        raise SetupError("--count must be in 1..%d" % total)
    return data


class SpeedResult:
    """Counters and measurements of one image speed."""

    def __init__(self, speed, read_speed, requested, clk_hz=CLK_SYS_HZ,
                 compute_cycles=COMPUTE_CYCLES, check_crc=False):
        self.speed, self.read_speed, self.requested = speed, read_speed, requested
        self.clk_hz, self.compute_cycles = clk_hz, compute_cycles
        self.images = self.match = self.mismatch = self.correct = 0
        self.errors = dict.fromkeys(ERROR_TYPES, 0)
        self.cycles, self.round_trip, self.splits = [], [], []
        self.check_crc = check_crc
        self.crc_checked = self.crc_errors = 0
        self.crc_seen = False          # a CRC other than 0 was received
        self.recovered = True          # False: the next speed must not run
        self.stop_reason = None

    @property
    def n_errors(self):
        return sum(self.errors.values())

    @property
    def accuracy(self):
        return 100.0 * self.correct / self.images if self.images else 0.0

    def row(self):
        """Return the CSV row; measurements are empty if no result was received."""
        row = {"time": now_text(), "speed_hz": self.speed, "read_speed_hz": self.read_speed,
               "requested": self.requested, "images": self.images,
               "complete": int(self.images == self.requested), "match": self.match,
               "mismatch": self.mismatch, "errors": self.n_errors, "correct": self.correct,
               "accuracy_pct": "%.2f" % self.accuracy}
        row.update(("err_" + t, n) for t, n in self.errors.items())
        if self.check_crc:
            row.update(crc_checked=self.crc_checked, crc_errors=self.crc_errors)
        if self.cycles:
            median = statistics.median(self.cycles)
            row.update(cycles_min=min(self.cycles), cycles_median="%.0f" % median,
                       cycles_max=max(self.cycles))
            if median > self.compute_cycles:
                row["sclk_est_hz"] = "%.0f" % ((IMAGE_BYTES - 1) * 8 * self.clk_hz
                                               / (median - self.compute_cycles))
            ordered = sorted(self.round_trip)
            p99 = ordered[math.ceil(0.99 * len(ordered)) - 1]
            row["round_trip_median_ms"] = "%.3f" % (statistics.median(ordered) * 1e3)
            row["round_trip_p99_ms"] = "%.3f" % (p99 * 1e3)
            for name, part in zip(("image", "wait", "result"), zip(*self.splits)):
                row[name + "_median_ms"] = "%.3f" % (statistics.median(part) * 1e3)
        return row

    def report(self, row):
        def get(key):
            return row.get(key, "N/A")

        if self.stop_reason:
            say("INCOMPLETE: %s (%d of %d images)"
                % (self.stop_reason, self.images, self.requested))
        say("images            %d of %d" % (self.images, self.requested))
        say("match with golden %d, mismatch %d" % (self.match, self.mismatch))
        say("errors            %d (%s)" % (self.n_errors, ", ".join(
            "%s %d" % item for item in self.errors.items())))
        say("accuracy          %d/%d = %.2f%% against the true labels (an error counts as wrong)"
            % (self.correct, self.images, self.accuracy))
        say("cycles            min %s, median %s, max %s"
            % (get("cycles_min"), get("cycles_median"), get("cycles_max")))
        say("estimated SCLK    %s Hz (requested %d Hz)" % (get("sclk_est_hz"), self.speed))
        say("round trip        median %s ms, p99 %s ms"
            % (get("round_trip_median_ms"), get("round_trip_p99_ms")))
        say("time parts        median: image transfer %s ms, wait for done %s ms, "
            "result read %s ms" % (get("image_median_ms"), get("wait_median_ms"),
                                   get("result_median_ms")))
        say("BENCH speed=%d read_speed=%d images=%d match=%d mismatch=%d errors=%d correct=%d "
            "accuracy=%.2f%%" % (self.speed, self.read_speed, self.images, self.match,
                                 self.mismatch, self.n_errors, self.correct, self.accuracy))
        if self.check_crc:
            say("BENCH_CRC speed=%d checked=%d crc_errors=%d"
                % (self.speed, self.crc_checked, self.crc_errors))
            if self.crc_checked and not self.crc_seen:
                say("every received CRC is 0: is the debug bitstream (_crc) in the FPGA?")


def try_recover(fpga):
    try:
        return fpga.recover()
    except OSError:
        return False


def run_speed(fpga, data, res, log):
    """Run the requested images at the speed of fpga and fill res."""
    images, golden, true = data

    def log_line(i, text):
        if log:
            log.write("%s speed=%d image=%d golden=%d true=%d %s\n"
                      % (now_text(), res.speed, i, golden[i], true[i], text))

    for i in range(res.requested):
        if stop_requested:
            res.stop_reason = "interrupted by the user"
            return
        try:
            label, cycles, elapsed = fpga.classify(images[i * IMAGE_BYTES:(i + 1) * IMAGE_BYTES])
        except (CnnError, OSError) as exc:
            kind = ERROR_NAME.get(type(exc), "io")
            res.images += 1
            res.errors[kind] += 1
            log_line(i, "ERROR %s: %s" % (kind, exc))
            if not try_recover(fpga):
                res.recovered = False
                res.stop_reason = "the FPGA cannot be recovered after: %s" % exc
                return
            if res.n_errors >= MAX_ERRORS and res.images < res.requested:
                res.stop_reason = "%d errors at this speed" % res.n_errors
                return
        else:
            res.images += 1
            res.correct += label == true[i]
            res.cycles.append(cycles)
            res.round_trip.append(elapsed)
            res.splits.append(fpga.last_split)
            if res.check_crc:
                sent, received = fpga.last_crc
                res.crc_checked += 1
                res.crc_seen |= received != 0
                if sent != received:
                    res.crc_errors += 1
                    log_line(i, "CRC sent=%08x fpga=%08x label=%d" % (sent, received, label))
            if label == golden[i]:
                res.match += 1
            else:
                res.mismatch += 1
                log_line(i, "MISMATCH fpga=%d cycles=%d" % (label, cycles))
        if res.images % PROGRESS == 0:
            say("  %d/%d images: match %d, mismatch %d, errors %d"
                % (res.images, res.requested, res.match, res.mismatch, res.n_errors))


def check_csv_header(path, fields):
    """Raise SetupError if the CSV file exists with other columns."""
    path = Path(path).expanduser()
    if path.exists() and path.stat().st_size:
        with open(path, newline="") as f:
            if next(csv.reader(f)) != fields:
                raise SetupError("%s has other columns, use a new file with --check-crc" % path)


def open_append(path):
    return open(Path(path).expanduser(), "a", newline="", buffering=1) if path else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark the ZERO7 CNN classifier.")
    ap.add_argument("--data", required=True, metavar="DIR",
                    help="folder made by python/export_pi_testset.py")
    ap.add_argument("--count", type=int, default=4000, metavar="N", help="images per speed")
    ap.add_argument("--speed", type=int, metavar="HZ",
                    help="SPI speed of image frames (default %d, or %d with --design r4), at most %d "
                         "without --experimental-spi" % (DEFAULT_HZ, MAX_IMAGE_HZ, MAX_IMAGE_HZ))
    ap.add_argument("--read-speed", type=int, metavar="HZ",
                    help="SPI speed of result frames (default %d, or %d with --design r4), at most %d "
                         "without --experimental-spi" % (DEFAULT_HZ, MAX_RESULT_HZ, MAX_RESULT_HZ))
    ap.add_argument("--sweep", type=lambda s: [int(v) for v in s.split(",")], metavar="HZ,HZ,...",
                    help="image speeds to run one after another, replaces --speed")
    ap.add_argument("--csv", metavar="FILE", help="append one summary row per speed")
    ap.add_argument("--log", metavar="FILE", help="append one line per mismatch or error")
    ap.add_argument("--check-crc", action="store_true",
                    help="debug bitstream of r4 only: compare the CRC-32 of every sent image with "
                         "the CRC-32 computed in the FPGA")
    add_design_options(ap)
    args = ap.parse_args(argv)
    apply_design_defaults(args)
    if args.check_crc and args.design != "r4":
        ap.error("--check-crc needs --design r4 and its debug bitstream")
    fields = CSV_FIELDS + CRC_FIELDS if args.check_crc else CSV_FIELDS
    limits = (args.clk_mhz * 1e6 / 4, args.clk_mhz * 1e6 / 8) if args.experimental_spi else ()
    clk_hz = args.clk_mhz * 1e6

    speeds = args.sweep or [args.speed]
    results = []
    csv_file = log = None
    signal.signal(signal.SIGINT, on_sigint)
    try:
        # constructing the links checks every speed before the first image is sent
        for speed in speeds:
            check_clock(clk_hz, speed, args.read_speed, args.experimental_spi)
        links = [CnnFpga(speed, args.read_speed, *limits, check_crc=args.check_crc)
                 for speed in speeds]
        data = load_data(args.data, args.count, args.design)
        say("data OK: SHA-256 of images.bin, golden.bin and true.bin match meta.json")
        if args.check_crc and args.csv:
            check_csv_header(args.csv, fields)
        try:
            csv_file, log = open_append(args.csv), open_append(args.log)
        except OSError as exc:
            raise SetupError("cannot open an output file: %s" % exc) from exc

        for speed, link in zip(speeds, links):
            if stop_requested:
                break
            say("--- image speed %d Hz, result speed %d Hz, %d images"
                % (speed, args.read_speed, args.count))
            res = SpeedResult(speed, args.read_speed, args.count, clk_hz,
                              DESIGN_CYCLES[args.design], args.check_crc)
            with link as fpga:
                if fpga.stale_result is not None:
                    say("done was 1 at start: discarded an old result (%s)"
                        % hex_bytes(fpga.stale_result))
                results.append(res)
                try:
                    run_speed(fpga, data, res, log)
                except KeyboardInterrupt:      # second Ctrl+C
                    res.stop_reason = "interrupted by the user"
            row = res.row()
            if csv_file:                       # save first, then print
                writer = csv.DictWriter(csv_file, fields)
                if csv_file.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            res.report(row)
            if not res.recovered:
                break
    except (SetupError, OSError) as exc:
        say("STOP: %s" % exc)
    finally:
        for f in (csv_file, log):
            if f:
                f.close()

    for speed in speeds[len(results):]:
        say("NOT RUN: image speed %d Hz" % speed)
    ok = len(results) == len(speeds) and all(
        r.match == args.count and not r.crc_errors for r in results)
    return 0 if ok else 1


if __name__ == "__main__":
    run_and_exit(main)
