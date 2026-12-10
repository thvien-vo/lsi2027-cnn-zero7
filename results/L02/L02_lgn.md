# L02 — CLGN baseline

L02 is now the four-block CLGN baseline, with B0 epoch181 as the default model
and KD epoch72 as a separate comparison candidate.

See the [baseline report and commands](../CLGN_BASELINE/README.md).
The old three-block L02 is preserved in [Git history](https://github.com/thvien-vo/lsi2027-cnn-zero7/tree/38c8abe21027d48c6645a2e125130ccff0e06a53).

```text
python python/l02_lgn.py describe
python python/l02_golden.py
python python/l02_gen_rtl.py
python scripts/run_lgn_core.py --mutation
```

The canonical model is `rtl/mem/l02/lgn.json`; the four-block core and helpers
are in `rtl/l02/`. Golden checks use the bundled fixture, not a new accuracy test.
Training is optional and never starts as part of these checks.
