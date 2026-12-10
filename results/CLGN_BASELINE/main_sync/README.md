# Main synchronized into clgn-baseline

The branch now contains main's entire M04 foundation plus the four-block CLGN L02 flow. Only README combines main and CLGN content; the other main files are unchanged. Model, connections, B0/KD RTL and source accuracy/PPA records remain unchanged. Main itself is not modified.

## Checks performed after the merge

| Check | Result |
|---|---|
| Main foundation | 584 files present, 583 identical; combined README |
| Frozen model/RTL and source mapping hashes | PASS |
| B0 and KD CLGN RTL | Each 16 images x 2 modes, stage/count/label, stall/reset and mutation: PASS |
| FC argmax | Golden vectors, gaps/stalls and tie cases: PASS |
| CNN --quick | Gather C16/32/64; 5 full-rate + 3 stalled images and watchdog: PASS |
| Top --quick | Reset sync, image buffer and 2 SPI images: PASS |
| Pipeline prediction | Five M03 checks and FC reproduced: PASS |

See [machine-readable checks](checks.json) and the logs alongside it. An initial parallel cocotb attempt collided on the shared tb/results.xml path. It was replaced by clean sequential runs; no RTL change was needed.

These are simulation regressions. Main's top still uses the INT8 CNN; CLGN remains a separately verified core. No new training, test-set accuracy, Vivado routing, board measurement or power measurement was run. Existing accuracy and OOC PPA are archived source measurements. Verible/Verilator lint was not run because those tools are unavailable. The original clone and previous commits are preserved. No push or merge into main was performed.
