# More R3 training seeds on Google Colab

`notebooks/colab_r3_seeds.ipynb` repeats the R3 fine-tuning of [r3_training.md](r3_training.md) with other seeds (default 2030 and 2031; the released model used 2029) and measures the spread. It checks out a fixed commit of `main` and uses its scripts and settings unchanged.

## Before the first run

The two teachers are downloaded from the public Hugging Face repository `thvienvo/lsi2027-w1a2-r3`, without a token. The four prepared data files are not published there yet:

- `cinic10_imagenet_4cls.npz`
- `oxford_pet_catdog_32.npz`
- `stanford_dogs_clean_32.npz`
- `stl10_4cls_32.npz`

Put them in Google Drive, folder `My Drive/lsi2027_r3_seeds/kit/` (directly in it, or in `data/`). The notebook looks in the Hugging Face repository first, then in this folder, and checks every file against the SHA-256 values in `python/r3/configs/kit.sha256`.

If a file is missing or different, the notebook stops in step 4 with its name, before the training. It does not rebuild the data from the original sets, because the selection of the images is not recorded.

Upload to Hugging Face needs a token with write access as Colab secret `HF_TOKEN`, with notebook access switched on. Without it the results stay on Drive.

## Run

1. Open the notebook from GitHub, branch `colab-r3-seeds`, and select an L4 GPU (Runtime > Change runtime type).
2. Runtime > Run all, and allow the access to Drive.
3. After an interruption, open the notebook again and select Run all. Finished seeds are skipped; an unfinished one continues from its last epoch.

The runtime is released at the end (`STOP_RUNTIME_AT_END`), so that it uses no more compute units.

## Results in `MyDrive/lsi2027_r3_seeds/`

| File | Content |
|---|---|
| `progress.txt` | seed, epoch, validation accuracy, estimated time left |
| `results.csv` | one row per finished seed |
| `env.txt` | GPU and versions of every session |
| `seed_<n>/canonical_r3_seed<n>.npz` | integer model of the selected epoch |
| `seed_<n>/final_test.json` | test result with all five modes |
| `seed_<n>/latest.pt`, `latest_prev.pt` | state for the continuation |

The epoch is selected on validation images. The 4,000 test images are evaluated once for each selected model. If no epoch is better than the start model on validation, the seed has no new model and no test result.

## Time, estimated

On an RTX 3060 Laptop GPU a short trial processed about 1,500 images per second, which is 80 s per epoch and 2.7 h per seed. The values below are scaled from this by the speed of the GPUs, not measured. The compute units per hour are third-party figures from 2026.

| GPU | One seed | Units per hour | Units for two seeds |
|---|---|---|---|
| T4 | 4 to 8 h | 1.2 | 10 to 19 |
| **L4** | 1.5 to 3 h | 1.7 to 1.9 | 5 to 11 |
| A100 | 0.7 to 1.5 h | 5.4 to 7.5 | 8 to 23 |

The teachers run in bfloat16, which a T4 only emulates, so its time is the least certain. The test on the CPU adds about 5 to 20 minutes per seed.

## Smoke test

`SMOKE_TEST = True` runs all steps in a few minutes with one seed, three epochs of 40 batches, CIFAR-10 training images in place of the other data sets and the real teachers. It needs no Drive and no upload, and does not evaluate the test images. `SMOKE_CIFAR` names a folder with `cifar-10-batches-py`, `WORK_DIR` the working folder. Its numbers mean nothing.
