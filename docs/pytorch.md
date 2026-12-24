# Coming from PyTorch

gopher-deep computes the same as PyTorch, up to the rounding of float32. Weights can move between the two, and what you know about training in PyTorch also holds here.

## Find your way

| PyTorch | gopher-deep |
| --- | --- |
| `nn.Linear(in, out)` | `nn.Dense(out)`; the input size is inferred |
| `nn.Conv2d(in, out, 3, padding="same")` | `nn.Conv(out, 3)` |
| `nn.Conv2d(in, out, 3)` | `nn.Conv(out, 3, nn.Padding(0))` |
| `nn.MaxPool2d(2)`, `nn.AvgPool2d(2)`, `nn.AdaptiveAvgPool2d(1)` | `nn.MaxPool(2)`, `nn.AvgPool(2)`, `nn.GlobalAvgPool()` |
| `nn.BatchNorm2d(n)`, `nn.LayerNorm(n)`, `nn.RMSNorm(n)` | `nn.BatchNorm()`, `nn.LayerNorm()`, `nn.RMSNorm()` |
| `nn.GroupNorm(g, n)` | `nn.GroupNorm(g)` |
| `nn.Conv2d(..., groups=g)` | `nn.Conv(..., nn.Groups(g))` |
| `nn.ConvTranspose2d(in, out, 4, 2, 1)` | `nn.ConvTranspose(out, 4, nn.Stride(2))` |
| `nn.GRU(in, hidden, batch_first=True, bidirectional=True)` | `nn.GRU(hidden, nn.Bidirectional())` |
| `F.cross_entropy(weight=w, label_smoothing=s)` | `nn.CrossEntropyWith(nn.CrossEntropyConfig{Weights: w, Smoothing: s})` |
| `F.binary_cross_entropy_with_logits` | `nn.BinaryCrossEntropy` |
| `nn.TripletMarginLoss`, contrastive losses | `nn.Triplet`, `nn.Contrastive`, `nn.MatchPairs`, see [similarity](similarity.md) |
| `torch.utils.checkpoint` | `nn.Recompute(layers...)` |
| `nn.CTCLoss` | `nn.CTC`; token 0 is the blank |
| `nn.BatchNorm1d(n)` on `[N, C, L]` | `nn.BatchNorm(nn.OverSteps())` on `[steps, values]` |
| `optim.swa_utils.AveragedModel` | `FitConfig.Average` |
| `nn.TransformerEncoderLayer(..., norm_first=True)` | `models.TransformerBlock(width, heads, dropout)` |
| `forward` of an `nn.Module` | `Forward` of a [layer](layers.md) |
| `DataLoader`, training loop | `nn.Fit` with a `data.Dataset`, or an `nn.Trainer` for loops of your own |
| `loss.backward()`, `optimizer.zero_grad()` | `tape.Backward(loss)`, `param.ZeroGrad()` |
| `model.eval()`, `torch.no_grad()` | nothing to do for `Predict`; otherwise a tape with `grad.NoGrad()` |
| `requires_grad_(False)` | `net.Freeze(names...)` |
| `optim.AdamW(weight_decay=0.01)` | `nn.FitConfig{WeightDecay: 0.01}` |
| `optim.Muon` for matrices and `optim.AdamW` for the rest | `nn.FitConfig{Optimizer: nn.Muon()}`, which does both |
| `torch.einsum`, `torch.topk` | `tape.Einsum`, `tape.TopK` |
| `clip_grad_norm_` | `FitConfig.ClipNorm` |
| `torch.save(model.state_dict())` | `persist.SaveNetwork`, which also stores the architecture |
| `torch.onnx.export` | [`onnx.Save`, `onnx.Load`](onnx.md) |
| `nn.utils.prune` | [`net.Prune`](production.md#smaller-files) with `FitConfig.KeepZeros` |
| `torch.profiler` | [`diagnose.Profile`](production.md#where-does-the-time-go) |
| `SummaryWriter` | [`tune.WriteTensorBoard`](experiments.md#tensorboard) |
| Captum | [`explain`](explain.md) |

To bring weights along, save them in PyTorch with `safetensors.torch.save_file` and read them with [`persist.LoadPretrained`](finetuning.md#load-weights).

## What the tests compare

`models/testdata/pytorch.safetensors` holds values computed by PyTorch 2.8 in float64. The tests load the same weights and inputs and accept differences of 2·10⁻⁶ relative to the largest value of a tensor (absolute for tensors with only values below 1). Python is not needed to run them.

- **Outputs and all gradients:** dense layers, activations, convolutions (also grouped and transposed), pooling, upsampling, batch, group and layer normalization, GRU and LSTM in one and both directions, embeddings and complete transformer blocks
- **Losses and weights after five training steps:** SGD, momentum, Adam, AdamW, clipped gradients, cross-entropy and mean squared error

[models/testdata/pytorch.py](../models/testdata/pytorch.py) writes the file.

## ResNet-18

Measured with the public ImageNet weights and four photos. The numbers are the largest difference from PyTorch in float64, relative to the largest value.

| | gopher-deep | PyTorch in float32 |
| --- | ---: | ---: |
| Outputs, prediction | 8·10⁻⁷ | 6·10⁻⁷ |
| Outputs, training | 8·10⁻⁷ | 9·10⁻⁷ |
| Running averages after a step | 3·10⁻⁷ | 3·10⁻⁷ |

No probability differs by more than 10⁻⁶.

Gradients of a deep network can differ more. `ReLU` passes a gradient on or not, depending on the sign of a value. If a value is almost exactly zero, rounding decides. In this measurement two such values changed gradients in the first layers by up to 0.6 %; with the same two decisions, PyTorch gives the same gradients. This happens between any two programs or processors and does not harm training.

## Differences on purpose

- `WeightDecay` leaves biases and the parameters of normalization layers alone. In PyTorch you choose this with parameter groups.
- `Momentum` includes the learning rate in the velocity. The results differ only if the learning rate changes during training.
- New networks start with other random weights.
- `Conv1D` stores a filter step by step, PyTorch channel by channel. Layers take sequences as `[steps, values]`.
