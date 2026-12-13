"""Check detection of broken LEDs and cycle counting on isolated RTL copies."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports/CLGN_K256_ENS2/mutations")
    args = ap.parse_args()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, before, after, reason in [
        ("led", "led_b        <= (core_label == 2'd2) || (core_label == 2'd3);",
         "led_b        <= 1'b0;", "LED mismatch"),
        ("cycles", "res_cycles_q <= cnt_q + 32'd1;",
         "res_cycles_q <= cnt_q + 32'd2;", "SPI cycle counter mismatch"),
    ]:
        with tempfile.TemporaryDirectory(prefix="ens2_mutation_") as tmp:
            copy = Path(tmp)
            for d in ["rtl", "tb", "scripts"]:
                shutil.copytree(ROOT / d, copy / d, ignore=shutil.ignore_patterns("__pycache__"))
            f = copy / "rtl/l02/top_logic_l02.v"
            text = f.read_text()
            assert text.count(before) == 1
            f.write_text(text.replace(before, after))
            env = dict(os.environ)
            # Expected simulator aborts must not leave OS core dumps.
            if os.name == "posix":
                import resource
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            with (args.out_dir / (name + ".log")).open("w") as log:
                r = subprocess.run([sys.executable, "-B", str(copy / "scripts/run_clgn_k256_ens2_sim.py"),
                                    "--mode", "spi", "--simulator", "verilator",
                                    "--out-dir", str(copy / "reports")],
                                   cwd=copy, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
            result = (args.out_dir / (name + ".log")).read_text()
            if r.returncode == 0 or reason not in result:
                raise SystemExit(f"Mutation {name} was not detected")
            print(f"MUTATION_PASS {name} exit={r.returncode}", flush=True)


if __name__ == "__main__":
    main()
