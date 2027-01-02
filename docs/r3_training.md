# Training of W1A2-R3

The released model `canonical_ft_ep104.npz` is the result of a fine-tuning: it starts from the integer model of an earlier training (`canonical_m1_q4_ema_polish.npz`) and trains the same network for 120 more epochs with two teachers. This page covers that fine-tuning. Network and results: [r3.md](r3.md).

**What is still missing:** the four prepared data files (CINIC-10, Oxford-IIIT Pet, STL-10, Stanford Dogs) are not published yet. Their SHA-256 values are in `python/r3/configs/kit.sha256`, so a file from any source can be checked. The two teacher checkpoints are published, see [Teachers](#teachers). The steps that selected the CINIC-10 images (77,837 of 84,000 for training, 4,000 for validation) and the Stanford Dogs images (19,159 of 20,580), and that scaled the larger photos to 32 x 32, are not recorded. So these files cannot be rebuilt exactly from the original downloads.

## Data

| Set | Images used | File in `data/r3_kit/data/` | Source |
|---|---|---|---|
| CIFAR-10, 4 classes | 18,000 training, 2,000 validation | `four_classes.npz` | https://www.cs.toronto.edu/~kriz/cifar.html |
| CINIC-10, ImageNet part | 77,837 training, 4,000 validation | `cinic10_imagenet_4cls.npz` | https://github.com/BayesWatch/cinic-10 |
| Oxford-IIIT Pet | 7,349 training | `oxford_pet_catdog_32.npz` | https://www.robots.ox.ac.uk/~vgg/data/pets/ |
| STL-10 | 5,200 training | `stl10_4cls_32.npz` | https://cs.stanford.edu/~acoates/stl10/ |
| Stanford Dogs | 19,159 training, dog only | `stanford_dogs_clean_32.npz` | http://vision.stanford.edu/aditya86/ImageNetDogs/ |

- All images are uint8 RGB, 3 x 32 x 32. Labels: cat 0, dog 1, deer 2, horse 3. `load_splits_3a` in `train_w1a2_resnet_3a.py` stops if a number of images differs.
- The CIFAR-10 split is `split_indices.npz`, the split of `python/data.py` (seed 2027).
- One epoch has 120,000 images (469 batches of 256): the 18,000 CIFAR-10 images twice, and 22,000 cat, 28,000 dog, 17,000 deer and 17,000 horse images from the other sets. 7,000 of the dog images come from Stanford Dogs.

## Teachers

| File in `data/r3_kit/teachers/` | Network | Training data, as recorded by the author |
|---|---|---|
| `teacher_r18_w64_95k.pt` | ResNet-18, width 64 | 18,000 CIFAR-10 images and the ImageNet part of CINIC-10 (77,837) |
| `teacher2_resnet34_w64_95k_pet.pt` | ResNet-34, width 64 | the same and Oxford-IIIT Pet (7,349) |

Both are in the Hugging Face model repository https://huggingface.co/thvienvo/lsi2027-w1a2-r3, added by commit `bfdb756a9a6976466f3cfa27a070c573a814b886`:

| File | SHA-256 |
|---|---|
| `teacher_r18_w64_95k.pt` | `d4fa3b9080f45fd35f952153a02920ace92089c6078e256d644e4eaeb79fb727` |
| `teacher2_resnet34_w64_95k_pet.pt` | `014ed14f6994bba5e00b23ab2ff8d6866723b3a29455a55ba2fcc334194c4ee3` |

| Validation accuracy | ResNet-18 | ResNet-34 | Source |
|---|---|---|---|
| CIFAR-10, 2,000 images | 95.95% | 95.90% | stored in the checkpoint; measured again in bfloat16 with the same result |
| CINIC-10, 4,000 images | 88.20% | 88.85% | stored in the checkpoint; not measured again, the images are not published |

`python/r3/council.py` defines both networks. The mean of their outputs is the soft target (temperature 3, weight 0.85). The script that trained them is not in this repository. They are used on the PC only.

## Commands

A CUDA GPU is needed.

```
python scripts/fetch_r3_artifacts.py --repo thvienvo/lsi2027-w1a2-r3 canonical_m1_q4_ema_polish.npz split_indices.npz
python python/r3/make_four_classes.py                          # from the official CIFAR-10 files
python scripts/fetch_r3_kit.py --only teachers                 # from Hugging Face, with SHA-256 check
python scripts/fetch_r3_kit.py --only data --from-dir <folder> # the four data files, with SHA-256 check
python python/r3/finetune.py --config python/r3/configs/ft_ep104.json --check    # conversion check only
python python/r3/finetune.py --config python/r3/configs/ft_ep104.json
```

The teachers need no token. `fetch_r3_kit.py` can also read another Hugging Face repository (`--repo`, with `HF_TOKEN` if it is private). Options of `finetune.py` on the command line replace those of the file, for example `--seed 2030 --out runs/r3_seed2030`. A stopped run continues from `latest.pt` in its output folder.

## Settings and selection

- Seed 2029, 120 epochs, batch size 256, AdamW, learning rate 0.001 with cosine decay, moving average of the weights 0.998, no cutout or cutmix in the last 20 epochs.
- Every fourth epoch and each of the last 20 is exported to integers and scored on the validation images. The best mean of the CIFAR-10 and CINIC-10 validation accuracy with four views is kept in `best.npz`. For the released model it was epoch 104, with 94.10% and 84.13%.
- The training does not read the 4,000 test images. `final_test.py` opens them, once per finished model.
- Another `--seed` repeats only this fine-tuning. The start model stays the same, so the spread over such seeds is smaller than that of a training from the beginning.
- GPU model and training time of the released run are not recorded.
