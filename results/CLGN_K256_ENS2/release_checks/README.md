# CLGN k256 ensemble release verification

13 December 2026. Verification was performed on CPU and in RTL simulation. The two frozen models and production RTL are unchanged from the supplied archive.

| Check | Result | Evidence |
|---|---|---|
| NumPy integer validation | Model 0 1,388/2,000 (69.40%), model 1 1,368/2,000 (68.40%), ensemble 1,420/2,000 (71.00%) | [summary](validation/summary.json), [per-image counts and labels](validation/predictions.csv) |
| PyTorch hard vs NumPy | Every class count matches for the first 16 validation images of each model | [summary](validation/summary.json) |
| Verilator nominal core | 8/8 exact counts and labels, reset, bubbles and 10-cycle output stall | [core log](verilator/core.log) |
| Verilator nominal SPI | 2/2 correct header/label/done, LEDs and serialized cycle counter | [SPI log](verilator/spi.log) |
| Icarus nominal core/SPI | 8 core images and 2 SPI images | [core](icarus_core.log), [SPI](icarus_spi.log), [combined output](icarus_all.log) |
| Missing expected data | Core and SPI both exit nonzero | [core](verilator/core_missing.log), [SPI](verilator/spi_missing.log) |
| Corrupt expected data | Changed core count and SPI expected class both rejected | [core](verilator/core_corrupt.log), [SPI](verilator/spi_corrupt.log) |
| Deliberately broken RTL | Stuck LED and +1 result-cycle error both rejected on isolated source copies | [mutation status](mutations.log), [LED](mutations/led.log), [cycles](mutations/cycles.log) |
| Simulation runner | Five checks cover success, missing PASS, nonzero exit, error and timeout | [unit test log](runner_tests.txt) |
| Checkpoint export | All seven ROMs, encoder and config regenerate identically | [export log](repack.log) |

The hardware ROMs, RTL and pin constraints match the original archive. [Restore the optional checkpoints](../../../models/clgn/README.md) for model evaluation and repacking. The published Vivado results in reports_zero7 are retained from that archive. No new Vivado implementation or physical-board measurement was performed for this release.

The changes add fatal failures and completion-marker checking, log files, output stability assertions, LED/cycle assertions, a correctly sized SPI fixture buffer, global simulation watchdogs, optional Verilator execution and reproducible validation. The validation NPZ path was exercised for the 2,000-image evaluation. The optional torchvision training-data download path was added for use on a fresh checkout.

The source archive excludes local datasets, dependencies, simulator binaries, temporary reports and Python cache files. [changes.diff](changes.diff) records edits to existing files. [checks.json](checks.json) records verification counts. [sha256.json](sha256.json) identifies the packaged ensemble files and shared inputs by their Git bytes. The inventory excludes itself, untracked checkpoints and later W1A2 additions. The historical patch and log files describe the original checks. Local paths and host names in the distributed evidence are normalized.

Run all commands from the repository root with Python 3 and the dependencies in requirements.txt. Icarus uses iverilog/vvp. Verilator and the mutation checks require a compiler and make, such as the Linux/WSL toolchain.

```text
python scripts/run_clgn_k256_ens2_sim.py --mode all
python scripts/run_clgn_k256_ens2_sim.py --mode all --simulator verilator --negative-tests
python scripts/test_clgn_k256_runner.py
python scripts/check_clgn_k256_mutations.py
# Restore the external weights before running the optional validation.
python python/clgn_k256/eval_ens2.py --data-npz path/to/four_classes.npz
```

Negative-test logs contain deliberate Fatal/Error messages. Their required outcome is a nonzero exit with the expected failure reason. Core latency remains 323,848 cycles. SPI result-cycle fields equal the independently observed 422,129 cycles. The separate testbench wait loop can differ by one cycle between simulators because it samples done in a different scheduling region.

The Icarus nominal core replay started before the fixture plusarg and global watchdog were added. Its count/label and stall assertions are the same. The final testbench also passed the full Verilator suite and separately compiled Icarus missing/corrupt-expected probes.
