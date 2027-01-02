"""Negative controls for the R3 simulation launchers. No simulator or dataset needed."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from check_inputs import ROOT, check


class TestInputs(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for folder in ("tb/r3/vec", "rtl/mem/r3"):
            shutil.copytree(ROOT / folder, self.root / folder)
        self.vec = self.root / "tb/r3/vec"
        self.info = self.vec / "info.mem"

    def test_release(self):
        self.assertEqual(check(self.root, 50), 50)
        self.assertEqual(check(self.root, 12, spi=True), 50)

    def test_missing_info(self):
        self.info.unlink()
        with self.assertRaises(FileNotFoundError):
            check(self.root, 2)

    def test_invalid_requested_count(self):
        for n in (-1, 0, 51):
            with self.subTest(n=n), self.assertRaises(ValueError):
                check(self.root, n)

    def test_invalid_info(self):
        tokens = self.info.read_text().split()
        for broken in ([], tokens[:-1], ["00"] + tokens[1:], tokens[:1] + ["1f"] + tokens[2:]):
            self.info.write_text(" ".join(broken))
            with self.assertRaisesRegex(ValueError, "info.mem"):
                check(self.root, 2)

    def test_no_four_view_target(self):
        tokens = self.info.read_text().split()
        tokens[4::5] = ["10"] * int(tokens[0], 16)
        self.info.write_text(" ".join(tokens))
        with self.assertRaisesRegex(ValueError, "four-view"):
            check(self.root, 12, spi=True)

    def test_truncated_or_extra_data(self):
        for path in (self.vec / "gold.mem", self.vec / "img.mem", self.vec / "trace_1.mem",
                     self.root / "rtl/mem/r3/t2.mem"):
            original = path.read_text()
            for broken in [original.rstrip().rsplit(None, 1)[0], original + " 00"]:
                path.write_text(broken)
                with self.subTest(name=path.name), self.assertRaisesRegex(ValueError, path.name):
                    check(self.root, 2)
            path.write_text(original)

    def test_out_of_range_threshold(self):
        path = self.root / "rtl/mem/r3/stem_t.mem"
        path.write_text("8000000000 " + path.read_text().split(None, 1)[1])
        with self.assertRaisesRegex(ValueError, "39-bit"):
            check(self.root, 2)


if __name__ == "__main__":
    unittest.main()
