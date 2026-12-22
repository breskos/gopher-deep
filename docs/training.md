# Training

## Data

Training reads mini-batches from a `data.Dataset`. For data in memory:

```go
x, err := tensor.FromRows(rows)               // [][]float64, one row per sample
classes, labels := data.Classes(names)        // []string to indices and class names
set, err := data.Classification(x, classes)   // or data.Regression(x, y)
train, val, err := data.Split(set, 0.2, rng)  // 20 % for validation
```

`data.Dataset` has two methods, `Len` and `Batch(indices)`. Implement it to read samples from disk or a database while training.

Networks learn best from inputs of similar, small size. Scale every column to about mean 0 and deviation 1 before training, with values computed on the training data only.

## Fit

```go
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{
	Epochs:    100,
	Patience:  10,
	Schedule:  nn.CosineDecay(100),
	OnEpoch: func(s nn.EpochStats) bool {
		log.Printf("epoch %d: loss %.4f, validation accuracy %.3f", s.Epoch, s.TrainLoss, s.ValAccuracy)
		return true // false stops training
	},
})
```

The zero value of `FitConfig` works. These fields matter most:

| Field | Default | When to change it |
| --- | --- | --- |
| `LearningRate` | 0.001 | The loss barely moves: try 0.003. It jumps or grows: try 0.0003. |
| `Epochs` | 100 | Use a high number together with `Patience`. |
| `BatchSize` | 32 | Larger batches train faster per epoch, but often need a higher learning rate. |
| `Patience` | off | Stops when the validation loss has not improved for this many epochs. |
| `WeightDecay` | 0 | The training loss is much lower than the validation loss: try 1e-4 to 1e-2. |
| `ClipNorm` | off | The loss jumps from time to time: try 1. |
| `WarmupSteps` | 0 | Raises the learning rate slowly at the start; use 100 to 500 for transformers. |
| `RateFor` | none | A factor for the learning rate per parameter, see [fine-tuning](finetuning.md). |
| `CacheFrozen` | off | Computes frozen layers only once, see [fine-tuning](finetuning.md). |
| `Optimizer` | `DefaultAdam` | `SGD` and `Momentum(0.9)` need higher learning rates. |
| `Workers` | all cores | Limit the number of cores. The result does not depend on it. |
| `Loss` | from the data | Cross-entropy for classes, mean squared error for values. Any function of type `nn.Loss` works. |

With validation data, the network keeps the weights of the epoch with the lowest validation loss.

**Robustness.** A step with a NaN or infinite loss or gradient is skipped and counted in `EpochStats.Skipped`. After ten such steps in a row, `Fit` stops with `StopDiverged`. The weights stay finite either way.

**Reproducibility.** Set `Rand` in both `nn.Config` and `nn.FitConfig`. The same seeds, data and configuration then give the same network, bit for bit, on the same machine. Different processor types can differ in the last digits.

## Evaluate and predict

```go
e, err := nn.Evaluate(ctx, net, test)     // loss and accuracy on data that was not used for training
label, err := net.Classify(x)             // most likely class of one sample
scores, err := net.Scores(x)              // probability of every class
values, err := net.Predict(x)             // raw outputs, e.g. for regression
```

These methods are safe for concurrent use while no training runs. In a hot loop, create one `net.NewPredictor()` per goroutine: it reuses its memory and allocates nothing for networks made of the built-in layers.

## Overfitting

If the training loss falls while the validation loss rises, the network learns the training samples by heart. What helps, roughly in this order: more data, `Patience`, `WeightDecay`, a `nn.Dropout(0.2)` layer, a smaller network.

## Why float32

All values are float32: half the memory of float64 and the common format of pretrained weights. Long sums, such as losses, are added up in float64. A quality test trains the same small network in both precisions with five seeds; the mean accuracy was 98.86 % in float32 and 98.87 % in float64.
