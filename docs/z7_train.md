# Z7: training of a larger int8 network with 4-bit middle layers

Z7 is the training side of a possible successor of the int8 network F0: the same layer types and number formats, but more channels, 4-bit weights in conv2 and conv3, and learned quantization steps (LSQ). The goal is at least 85 % on the 4,000 test images with the integer model, averaged over three seeds.

**Status: code only.** There is no trained model and no accuracy, resource or latency result yet, and no RTL. The self-test checks the pipeline on a small network and synthetic data.

| Network | Layers | Weight bits | MACs |
|---|---|---|---|
| Z7-S | channels of F0 (16, 32, 64) | 103,808 | 1,463,488 |
| Z7-M | 32, 64, 96 channels, same padding | 350,976 | 9,148,416 |
| Z7-L | Z7-M with one residual block, no integer export yet | 645,888 | 13,867,008 |

## How to run

```
python python/z7/selftest.py        # CPU, no dataset, ends with Z7_SELFTEST_PASS
bash scripts/z7_week1.sh            # float and LSQ training of Z7-S and Z7-M, test, report (GPU)
bash scripts/z7_steps.sh cinic      # one of the side experiments; without an argument it lists them
```

- Training uses the 18,000 / 2,000 split of `python/data.py`. The checkpoint is chosen by the validation accuracy of the exact integer model.
- `final_test.py` opens the test images once per run and refuses a second time without `--force`.
- Two optional steps need files that are not in this repository: the CINIC-10 images (variable `CINIC`) and a ResNet-18 teacher (variable `T4`; `python/z7/teacher.py` trains one).
- All output goes to `python/out/z7/`, which Git ignores.

More detail on the options and files: [`python/z7/README.md`](../python/z7/README.md).

## Credits

Written by Nguyen Dinh Tuan Phong.
