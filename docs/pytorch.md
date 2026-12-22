# Comparison with PyTorch

gopher-deep computes the same as PyTorch, up to the rounding of float32. Weights can move between the two, and what you know about training in PyTorch also holds here.

## What the tests compare

`models/testdata/pytorch.safetensors` holds values computed by PyTorch 2.8 in float64. The tests load the same weights and inputs and accept differences of 2·10⁻⁶ relative to the largest value of a tensor (absolute for tensors with only values below 1). Python is not needed to run them.

- **Outputs and all gradients:** dense layers, activations, convolutions, pooling, batch and layer normalization, GRU, LSTM, embeddings and complete transformer blocks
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
