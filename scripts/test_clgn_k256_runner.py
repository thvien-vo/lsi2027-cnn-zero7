"""Check the simulator runner rejects failed or incomplete zero-exit programs."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

from run_clgn_k256_ens2_sim import run_cmd


class RunStatus(unittest.TestCase):
    def invoke(self, text, status=0):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            log = Path(d) / "run.log"
            run_cmd([sys.executable, "-c", f"print({text!r});raise SystemExit({status})"],
                    Path(d), log, "TEST_PASS")
            self.assertTrue(log.exists())

    def test_success(self):
        self.invoke("TEST_PASS")

    def test_missing_marker(self):
        with self.assertRaises(SystemExit):
            self.invoke("Stopped early")

    def test_error_despite_marker(self):
        with self.assertRaises(SystemExit):
            self.invoke("ERROR: missing data\nTEST_PASS")

    def test_failure_exit(self):
        with self.assertRaises(SystemExit):
            self.invoke("TEST_PASS", 1)

    def test_timeout_despite_marker(self):
        with self.assertRaises(SystemExit):
            self.invoke("TIMEOUT\nTEST_PASS")


if __name__ == "__main__":
    unittest.main()
