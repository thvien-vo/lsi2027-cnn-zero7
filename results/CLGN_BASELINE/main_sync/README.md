# RTL regression results

The CLGN baseline and distilled variants use the same four-block architecture.
The reports below record core verification and INT8 system regression.

| Check | Result |
|---|---|
| Frozen model/RTL and source mapping hashes | PASS |
| CLGN baseline and distilled RTL | Each 16 images × 2 modes; stage/count/label, stall/reset and mutation: PASS |
| FC argmax | Golden vectors, gaps/stalls and tie cases: PASS |
| CNN quick | Gather C16/32/64; 5 full-rate + 3 stalled images and watchdog: PASS |
| Top quick | Reset sync, image buffer and 2 SPI images: PASS |
| Pipeline prediction | Five M03 checks and FC reproduced: PASS |

See [machine-readable checks](checks.json), [baseline RTL results](b0_rtl.json),
[distilled model RTL results](kd_rtl.json) and the logs alongside them. An initial
parallel cocotb attempt collided on the shared tb/results.xml path; clean
sequential runs replaced it. No RTL change was required for that runner issue.

These are simulation regressions. The system top instantiates the INT8 CNN; CLGN
is a separately verified core, with SPI/board integration pending. The reported
accuracy and OOC PPA are archived measurements, not measurements from this
regression. Verible/Verilator lint was not run because those tools were unavailable.
