# Settings of the R3 training

| File | Use |
|---|---|
| `ft_ep104.json` | settings of the run that gave the released weights `canonical_ft_ep104.npz` (epoch 104 of 120) |
| `kit.sha256` | SHA-256 of the two teachers and the prepared data files of that run |

The files of `kit.sha256` belong in `data/r3_kit/`. How to get and check them, and how to train: [docs/r3_training.md](../../../docs/r3_training.md).

The teacher files record their training data: 18,000 CIFAR-10 images and the ImageNet part of CINIC-10, for the ResNet-34 also Oxford-IIIT Pet. Their training script is not in this repository.
