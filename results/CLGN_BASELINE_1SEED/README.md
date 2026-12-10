# CLGN contest baseline: B0 epoch 181, one seed

This is the current four-block logic-native track. The INT8 CNN, L01 feasibility
sources and three-block L02 track are preserved as independent references.
This is a four-class contest adaptation, not an exact reproduction of a published
CIFAR-10 model. Team code, experiments run with automated assistance and this integration must not
be presented as evidence that a learner personally designed or mastered every block.

## Frozen models and measured scope

| Model | Role | Best epoch | Hard validation | Hard test | LUT / FF | WNS, 100 MHz OOC |
|---|---|---:|---:|---:|---:|---:|
| B0 CE, tau about 14.142 | Primary baseline | 181 of 200 | 60.40% | 60.000% | 9,906 / 15,360 | +0.899 ns |
| CE, tau 20 | Matched KD control | 75 of 200 | 55.65% | 55.375% | Not measured | Not measured |
| KD, tau 20 | Separate candidate | 72 of 200 | 60.00% | 60.975% | 8,953 / 13,439 | +0.911 ns |

Both measured cores use zero DSP and zero BRAM; LUTRAM/SRL are included in LUT use.
The KD-minus-CE test delta is +5.600 percentage points on the matched tau20 pair.
B0 is a different training protocol and is not that matched control. A single seed
does not establish seed robustness or a model accuracy ceiling. Teacher is training-only.
The earlier 63.125% test model used head/wire/root optimization; it is not the frozen
baseline imported here and its PPA does not belong to either core above.

PPA is **archived source evidence**, not a new run of the portable Tcl entry point.
The integrated RTL is unchanged apart from line endings; model JSON is byte-identical.
Raw source and destination hashes are in [source_manifest.json](source_manifest.json).
Period 1,243 cycles/result and latency 1,207 cycles are core simulation measurements.
At 100 MHz that period implies about 80,451 results/s with continuous source/sink,
not a measured ZERO7/SPI or Raspberry Pi rate. Board integration, I/O timing, power
and maximum clock frequency are not established by these OOC results.

## Model contract

RGB uint8, 32x32, class order cat/dog/deer/horse. Three thresholds per color
[64,128,192] give nine Boolean planes per pixel. Four padded 3x3 depth-three logic
tree banks have 16/64/256/512 outputs, with 2x2 OR pooling after each bank.
Padding inserts zero **feature bits**; it is not arbitrary RGB padding before encoding.
Flatten is pixel-major (2x2x512 = 2,048 bits); head widths are 8,192/4,096/2,048.
Each class receives 512 votes, so counts need 10 bits (range 0..512).

Input pixels are row-major, R in bits 7:0, G in 15:8, B in 23:16. The core accepts
pixels only on in_valid && in_ready. It emits one out_label and out_count per frame;
class c count is out_count[c*10 +: 10]. Ties select the lowest class index.
Output stays stable while out_valid && !out_ready. Reset is synchronous active-high;
one frame is in flight. SPI framing and the board clock wrapper are not changed here.

The B0 [canonical JSON](../../models/clgn/b0_ep181/model.json) SHA256 is
`9389cb6a56c5d75e98139c0d64ab566c33528cdab9ce6ed9e413213209c6dacc`.
The [fixed split](../../models/clgn/b0_ep181/split_indices.npz) is included. For PyTorch verification, [restore the optional checkpoint](../../models/clgn/README.md).
The [KD JSON](../../models/clgn/kd_scratch_ep72/model.json) is a separate artifact;
scripts always default to B0. Building either variant requires exactly one clgn_core
definition; do not glob the entire rtl directory into the build.

## Run from a fresh checkout

Use the repository requirements with Python 3.10+ (the source environment used
Python 3.13, PyTorch 2.7.1 and NumPy). NumPy alone is enough for describe/golden/generate.
PyTorch is needed for checkpoint verification, export and optional training.
Icarus Verilog is needed for RTL checks: put iverilog and vvp on PATH, or set
IVERILOG and VVP to their executable paths. No GPU, teacher, private workspace path
or full dataset is required for the following commands:

```text
python scripts/clgn.py describe
python scripts/clgn.py golden
python scripts/clgn.py generate --out reports/clgn/generated/clgn_core.v
# Optional, after restoring the baseline checkpoint
python scripts/clgn.py verify
python scripts/run_clgn_core.py --mutation
python scripts/check_clgn_contracts.py
```

The bundled fixture is four validation images (one/class) and twelve synthetic
threshold/corner patterns; [provenance](../../tb/fixtures/clgn/provenance.json).
It is for correctness, not an independent accuracy estimate. Regression checks
all encoder/conv/pool/head stages plus class counts and label, input gaps, long
output stalls, internal data stability, reset midway through a frame and reset of
a pending result. --mutation deliberately changes a conv tree and must be detected.
The contract runner uses three temporary synthetic diagnostic models to exercise
count 512 and argmax ties without modifying either frozen model.

KD checks use the same helpers and explicit model/core selection:

```text
python scripts/clgn.py golden --model models/clgn/kd_scratch_ep72/model.json
python scripts/run_clgn_core.py --model models/clgn/kd_scratch_ep72/model.json --core rtl/clgn/variants/kd_scratch_ep72/clgn_core.v --out reports/clgn/kd_rtl --mutation
```

To repeat OOC routing in Vivado 2022.2 (optional; writes new reports separately):

```text
vivado -mode batch -source scripts/clgn_ooc.tcl -tclargs b0_ep181
vivado -mode batch -source scripts/clgn_ooc.tcl -tclargs kd_scratch_ep72
```

The Tcl runs through route_design and reports both setup and hold after routing.
External I/O paths are false-pathed as in the archived source runs; this does not
prove timing closure of a board design. Only a standalone core is built.

## Optional training reproduction (not run during integration)

B0 used fixed wires seed2027, A-gate logit5 initialization, AdamW LR0.02 / WD0.002,
effective batch128 / microbatch128, per-image reflect-crop4 and flip, and tau about14.142.
The source ran epochs1-100 then resumed101-200 with optimizer/RNG restored; best hard
validation selected epoch181. The portable runner accepts an existing data cache
and the frozen split, trains the same CE protocol and supports --resume. It does
not require or train a teacher. Reproduction across environments is not guaranteed
to give the identical best epoch or accuracy; preserve environment and RNG records.

```text
python scripts/clgn.py train --help
python scripts/clgn.py train --data /path/to/four_classes.npz --epochs 200 --micro-batch 128 --run reports/clgn/training/new_run
python scripts/clgn.py export --checkpoint reports/clgn/training/new_run/best.pt --out reports/clgn/training/new_run/export.json
```

The data cache is not committed or downloaded automatically; its recorded SHA256
is `38a151b1b389b18b531712bd87d10aed037c1b3247edfcdfdbedf4d81d00592c`.
Arrays train_all_x/train_all_y contain the relabeled uint8 images; the runner does
not access test arrays. Never overwrite the bundled model to try a new experiment.
Checkpoint selection uses validation; test results above were evaluated only after
selection. B0's source report also evaluated epoch200 diagnostically; it was not
used to replace the validation-selected checkpoint.

## Evidence and preservation

- [Integration checks](integration_checks.json) and [legacy file hashes](legacy_files_before.json).
- B0: [source summary](b0/source_summary.json), [source RTL checks](b0/archived_verification/result.json),
  [source utilization](b0/archived_ooc/route_util.rpt), [source timing](b0/archived_ooc/route_timing.rpt).
- CE/KD: [same-test comparison](ce_kd_tau20/test_comparison.json), [source training manifest](ce_kd_tau20/training_manifest.json),
  [source KD RTL checks](ce_kd_tau20/archived_rtl.json), [source KD utilization](ce_kd_tau20/archived_ooc/route_util.rpt),
  [source KD timing](ce_kd_tau20/archived_ooc/route_timing.rpt).

All original tracked files except the scoped README update are byte-preserved.
L01 remains a random-tree feasibility study; L02 remains the three-block legacy
trained network. The original INT8 CNN, SPI, clock/reset and shared modules are
not replaced. These paths remain independent; no repository-wide RTL glob is added.
