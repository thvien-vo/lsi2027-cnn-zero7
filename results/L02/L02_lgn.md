# L02 — CLGN baseline

L02 implements a four-block convolutional logic-gate network. The default model
is trained with cross-entropy and selected at epoch 181. A separate
teacher–student distilled model is selected at epoch 72.

See the [baseline report and commands](../CLGN_BASELINE/README.md).

```text
python python/l02_lgn.py describe
python python/l02_golden.py
python python/l02_gen_rtl.py
python scripts/run_lgn_core.py --mutation
```

The canonical model is `rtl/mem/l02/lgn.json`; the four-block core and helpers
are in `rtl/l02/`. Golden checks use the bundled fixture, not a new accuracy test.
Training is optional and never starts as part of these checks.
