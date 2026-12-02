# M02.2 - W4A8 QAT (fake quantization)

Fake-quantized forward pass (float arithmetic on rounded values). Not integer inference; no golden model, no .mem export yet.

## Comparison on the same 4,000 test images

| Metric | INT8 baseline (W8A8) | W4A8 |
|---|---|---|
| Test accuracy | 81.40% | 80.35% |
| Weight precision | INT8 | INT4 ([-7, 7]) |
| Activation precision | UINT8 | UINT8 |
| Number of parameters | 24,496 weights + 116 biases | 24,496 weights + 116 biases |
| Weight storage | 195,968 bits | 97,984 bits |
| Test loss | 0.4766 | 0.5005 |
| Per-class accuracy | cat 77.6%, dog 72.8%, deer 88.1%, horse 87.1% | cat 74.8%, dog 74.0%, deer 87.9%, horse 84.7% |

## Configuration

```
{
 "weight": "int4 signed, conv per-channel, fc per-tensor, range [-7, 7], zero-point 0",
 "activation": "uint8, per-tensor, learned scale (as INT8), zero-point 0",
 "narrow_range": true,
 "weight_scale": "stats: max|w|/8 per step",
 "init": "float",
 "epochs": 20,
 "batch_size": 128,
 "lr": 0.0003,
 "optimizer": "Adam, weight_decay 0, cosine LR per step",
 "augmentation": "train_float.augment + to_grid (same as INT8 QAT)",
 "seed": 2027,
 "device": "cpu",
 "torch": "2.15.0+cu132",
 "width_mult": 2,
 "ckpt": "python/out/qat_w4a8_E3_stats_7_20.pt",
 "eval_only": false
}
```

## Training

best epoch 13, best validation accuracy 81.60%. Log: `python/out/qat_w4a8_result.json`.

## Quantizer check (verify_quantizers, all asserts passed)

| Layer | Scaling | Scales | Int range | Levels used | At min / max |
|---|---|---|---|---|---|
| conv1 weights | per-channel | 16 | [-7, 7] | 15 | 2.55% / 1.85% |
| conv2 weights | per-channel | 32 | [-7, 7] | 15 | 1.37% / 0.72% |
| conv3 weights | per-channel | 64 | [-7, 7] | 15 | 0.61% / 0.35% |
| fc weights | per-tensor | 1 | [-7, 7] | 15 | 0.39% / 0.49% |
| act1 output | per-tensor | 1 | [0, 255] (uint8) | - | - |
| act2 output | per-tensor | 1 | [0, 255] (uint8) | - | - |
| act3 output | per-tensor | 1 | [0, 255] (uint8) | - | - |

Confusion matrix W4A8 (rows = true, columns = predicted: cat, dog, deer, horse):

```
  748   147    76    29
  176   740    44    40
   55    27   879    39
   47    44    62   847
```
