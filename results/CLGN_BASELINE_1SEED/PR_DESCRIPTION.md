# Add a frozen four-block CLGN baseline and portable verification

The repository currently exposes the three-block legacy L02 flow. Add the four-block padded CLGN contest baseline with a frozen B0 epoch181 checkpoint/JSON, independent NumPy oracle, RTL generator, standalone core and commands that run from a fresh checkout. Preserve L01/L02, the INT8 CNN and all shared/SPI implementations.

Keep B0 as the primary baseline (60.000% test). Include the tau20 KD epoch72 candidate (60.975%) and its matched CE control (55.375%) as separate one-seed source results. Integration does not change gates, wires or accuracy.

Validation:

- 64 gate truth-table cases, checkpoint/export equality and all PyTorch/NumPy stages on 16 validation/synthetic fixtures.
- B0 and KD RTL: each 16 images x 2 modes, direct encoder checks, count/label, stall/reset and detected mutation.
- Three synthetic RTL scenarios for count512 and argmax ties.
- Fresh archive: golden/generation/checkpoint verification and 4-image x 2-mode RTL/mutation pass without the original workspace or dataset.
- All 560 original files except the scoped README update remain byte-identical. NumPy-only inference/generation does not import PyTorch or a teacher.

Archived post-route evidence is tied to unchanged RTL: B0 9,906 LUT / 15,360 FF / WNS +0.899ns; KD 8,953 LUT / 13,439 FF / WNS +0.911ns. The portable Tcl received a path/order syntax preflight, not a new route run. Both cores are OOC at100MHz on xc7s25csga225-1; board/SPI performance, power and Fmax remain unmeasured. No training or fresh test evaluation was run during integration.

Prepared locally for review; no remote push, PR or merge performed.
