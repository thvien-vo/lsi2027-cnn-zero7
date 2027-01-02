"""Run python3 -m unittest discover -s host -v from the checkout. No GPIO access."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import zero7_host as host


ROOT = Path(__file__).resolve().parents[1]
DATA = bytes(host.NBYTES)
VALID = bytes.fromhex("5a 03 01 02 03 04")


class Reply:
    def __init__(self, packet=VALID, ready=False, stuck=False):
        self.packet, self.ready, self.stuck = packet, ready, stuck
        self.sent = self.reads = 0

    def done(self):
        return self.ready

    def send(self, data):
        self.sent += 1
        self.ready = True

    def read(self):
        self.reads += 1
        self.ready = self.stuck
        return self.packet


class TestLink(unittest.TestCase):
    def test_big_endian_and_boundary_labels(self):
        for label in range(4):
            packet = bytes([0x5A, label]) + VALID[2:]
            self.assertEqual(host.classify(Reply(packet), DATA)[:2], (label, 0x01020304))

    def test_bad_frames(self):
        for packet in [VALID[:n] for n in range(6)] + [VALID + b"\x00", b"\x00" + VALID[1:],
                                                     b"\x5a\x04" + VALID[2:], b"\x5a\x01" + bytes(4)]:
            with self.subTest(hex=packet.hex()), self.assertRaises(host.LinkError):
                host.classify(Reply(packet), DATA)

    def test_clear_previous_result(self):
        b = Reply(ready=True)
        self.assertEqual(host.classify(b, DATA)[:2], (3, 0x01020304))
        self.assertEqual((b.reads, b.sent), (2, 1))

    def test_stuck_done(self):
        for ready in (True, False):
            b = Reply(ready=ready, stuck=True)
            with self.assertRaisesRegex(host.LinkError, "stayed high"):
                host.classify(b, DATA)
            self.assertEqual(b.sent, 0 if ready else 1)

    def test_delayed_done_release(self):
        b = Reply()
        samples = iter([False, True, True, True, False])
        b.done = lambda: next(samples)
        self.assertEqual(host.classify(b, DATA)[:2], (3, 0x01020304))
        self.assertEqual(b.reads, 1)

    def test_no_result(self):
        b = Reply()
        b.send = lambda data: None
        with self.assertRaisesRegex(host.LinkError, "stayed low"):
            host.classify(b, DATA, timeout=0)

    def test_bad_input_size(self):
        b = Reply()
        with self.assertRaises(ValueError):
            host.classify(b, DATA[1:])
        self.assertEqual(b.sent, 0)


class TestCommands(unittest.TestCase):
    def test_cli_rejects_invalid_args_before_gpio(self):
        cases = ["vectors --repeat 0", "vectors --mode -1", "vectors --mode 5", "--sclk nan probe",
                 "--clk 0 probe", "--result-sclk 13 probe", "--sclk -1 probe", "--sim image dummy.jpg",
                 "--sim folder photos", "--sim camera"]
        with patch.object(host, "Board") as board:
            for args in cases:
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as err:
                        host.main(args.split())
                    self.assertEqual(err.exception.code, 2)
            board.assert_not_called()

    def test_bad_vector_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for info, img in [("00", ""), ("02 10 10 20 10 40", ""), ("01 1f 10 20 10 40", "00 " * host.NBYTES),
                              ("01 10 10 20 30 40", "00 " * host.NBYTES), ("01 10 10 20 10 40", "00"),
                              ("01 10 10 20 10 40", "01 " * (host.NBYTES + 1)), ("xx", "")]:
                (p / "info.mem").write_text(info)
                (p / "img.mem").write_text(img)
                with self.subTest(info=info), self.assertRaises(ValueError):
                    host.load_vectors(p, 3)

    def test_loopback_has_no_board_timings(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(host, "Board") as board:
            dest = Path(tmp) / "out.csv"
            for model, n in [("w1a2_r3", 58), ("w1a2_r2", 71)]:
                for mode in range(5):
                    capture = io.StringIO()
                    with self.subTest(model=model, mode=mode), contextlib.redirect_stdout(capture):
                        rc = host.main(["--sim", "--csv", str(dest), "vectors", "--vec", str(ROOT / "tb" / model / "vec"),
                                        "--mode", str(mode)])
                        self.assertEqual(rc, 0)
                        self.assertIn(f"SIM_VECTORS_PASS {n}/{n}", capture.getvalue())
                        with dest.open(newline="") as f:
                            rows = list(csv.DictReader(f))
                        self.assertEqual(len(rows), n)
                        self.assertFalse({"board", "cycles", "host_ms", "fpga_ms"} & rows[0].keys())
                        self.assertTrue(all(r["source"] == "fixture_lookup" for r in rows))
            board.assert_not_called()

    def test_board_label_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(host, "Board", return_value=Reply()):
            p = Path(tmp)
            (p / "info.mem").write_text("01 10 10 20 10 40")
            (p / "img.mem").write_text("00 " * host.NBYTES)
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                rc = host.main(["vectors", "--vec", str(p)])
            self.assertEqual(rc, 1)
            self.assertIn("VECTORS_FAIL 0/1", capture.getvalue())

    def test_probe_rejects_extra_result(self):
        class ExtraResult(host.SimBoard):
            def read(self, n=6):
                if self.state == "wait" and hasattr(self, "label"):
                    return VALID
                return super().read(n)
        with patch.object(host, "Board", return_value=ExtraResult({}, 500)), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(host.main(["probe"]), 1)

    def test_probe_and_initialization_error(self):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            self.assertEqual(host.main(["--sim", "probe"]), 0)
        self.assertIn("SIM_PROBE_PASS", capture.getvalue())
        with patch.object(host, "Board", side_effect=host.LinkError("no device")), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(host.main(["probe"]), 2)


if __name__ == "__main__":
    unittest.main()
