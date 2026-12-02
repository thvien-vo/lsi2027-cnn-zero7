# M02.2 - W4A8 QAT (fake quantization)

Fake-quantized forward pass (float arithmetic on rounded values). Not integer inference; no golden model, no .mem export yet.

## Comparison on the same 4,000 test images

| Metric | INT8 baseline (W8A8) | W4A8 |
|---|---|---|
| Test accuracy | 81.40% | 81.33% |
| Weight precision | INT8 | INT4 ([-8, 7]) |
| Activation precision | UINT8 | UINT8 |
| Number of parameters | 24,496 weights + 116 biases | 24,496 weights + 116 biases |
| Weight storage | 195,968 bits | 97,984 bits |
| Test loss | 0.4766 | 0.4858 |
| Per-class accuracy | cat 77.6%, dog 72.8%, deer 88.1%, horse 87.1% | cat 73.4%, dog 77.9%, deer 89.0%, horse 85.0% |

## Configuration

```
{
 "weight": "int4 signed, conv per-channel, fc per-tensor, range [-8, 7], zero-point 0",
 "activation": "uint8, per-tensor, learned scale (as INT8), zero-point 0",
 "narrow_range": false,
 "weight_scale": "learned (LSQ-style)",
 "init": "float",
 "epochs": 20,
 "batch_size": 128,
 "lr": 0.001,
 "optimizer": "Adam, weight_decay 0, cosine LR per step",
 "augmentation": "train_float.augment + to_grid (same as INT8 QAT)",
 "seed": 2027,
 "device": "cpu",
 "torch": "2.15.0+cu132",
 "width_mult": 2,
 "ckpt": "python/out/qat_w4a8_E5_learned_8_20_lr1e-3.pt",
 "eval_only": false
}
```

## Training

best epoch 20, best validation accuracy 81.70%. Log: `python/out/qat_w4a8_result.json`.

## Quantizer check (verify_quantizers, all asserts passed)

| Layer | Scaling | Scales | Int range | Levels used | At min / max |
|---|---|---|---|---|---|
| conv1 weights | per-channel | 16 | [-8, 7] | 16 | 2.78% / 3.94% |
| conv2 weights | per-channel | 32 | [-8, 7] | 16 | 2.21% / 1.89% |
| conv3 weights | per-channel | 64 | [-8, 7] | 16 | 1.08% / 1.31% |
| fc weights | per-tensor | 1 | [-8, 7] | 16 | 0.88% / 3.52% |
| act1 output | per-tensor | 1 | [0, 255] (uint8) | - | - |
| act2 output | per-tensor | 1 | [0, 255] (uint8) | - | - |
| act3 output | per-tensor | 1 | [0, 255] (uint8) | - | - |

Confusion matrix W4A8 (rows = true, columns = predicted: cat, dog, deer, horse):

```
  734   159    76    31
  140   779    48    33
   47    24   890    39
   33    59    58   850
```
