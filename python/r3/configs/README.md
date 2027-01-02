# Settings of the R3 training

| File | Use |
|---|---|
| `ft_ep104.json` | settings of the run that gave the released weights `canonical_ft_ep104.npz` (epoch 104 of 120) |
| `extra_edm_real.json` | the same training from the released weights with more images; **no result yet** |
| `kit.sha256` | SHA-256 of the two teachers and the prepared data files |

Put the teachers in `data/r3_kit/teachers/` and the data files in `data/r3_kit/data/`, then check them:

```bash
(cd data/r3_kit && sha256sum -c ../../python/r3/configs/kit.sha256)
python python/r3/finetune.py --config python/r3/configs/ft_ep104.json
```

The teacher files record their training data: 18,000 CIFAR-10 images and the ImageNet part of CINIC-10, for the ResNet-34 also Oxford-IIIT Pet. Their training script is not in this folder.

More images, only for `extra_edm_real.json` (`1m.npz` of the EDM set of Wang et al., ICML 2023, is on Hugging Face in `P2333/DM-Improves-AT`):

```bash
python python/r3/extra_data.py data/extra/edm_1m.npz data/extra/edm_1m_4cls --val data/r3_kit/data/four_classes.npz
python python/r3/real_data.py data/extra/real_4cls --kit data/r3_kit
python python/r3/finetune.py --config python/r3/configs/extra_edm_real.json
```
