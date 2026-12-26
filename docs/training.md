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

The zero value of `FitConfig` works: a field that is zero uses its default. Negative numbers are errors. These fields matter most:

| Field | Default | When to change it |
| --- | --- | --- |
| `LearningRate` | 0.001 | The loss barely moves: try 0.003. It jumps or grows: try 0.0003. |
| `Epochs` | 100 | Use a high number together with `Patience`. |
| `BatchSize` | 32 | Larger batches train faster per epoch, but often need a higher learning rate. |
| `Patience` | off | Stops when the validation loss has not improved for this many epochs. `MinDelta` sets the smallest change that counts. |
| `WeightDecay` | 0 | The training loss is much lower than the validation loss: try 1e-4 to 1e-2. |
| `ClipNorm` | off | The loss jumps from time to time: try 1. |
| `WarmupSteps` | 0 | Raises the learning rate slowly at the start; use 100 to 500 for transformers. |
| `RateFor` | none | A factor for the learning rate per parameter, see [fine-tuning](finetuning.md). |
| `CacheFrozen` | off | Computes frozen layers only once, see [fine-tuning](finetuning.md). |
| `Optimizer` | `DefaultAdam` | `SGD`, `Momentum(0.9)` and `Nesterov(0.9)` need higher learning rates. `RMSprop`, `Adagrad`, `Lion` and `LAMB` exist too. For transformers, try [`Muon`](#adam-or-muon). |
| `Accumulate` | 1 | Adds up the gradients of several batches: large batches with little memory. |
| `Average` | off | A running average of the weights, 0.99 to 0.999, is often a little better than the last ones. |
| `Metrics`, `Monitor` | loss, accuracy | Measures of your choice after every epoch, see [evaluation](evaluation.md). |
| `Prefetch` | off | Reads the next batches while the network trains. |
| `Progress` | none | `os.Stderr` shows one line per epoch and, in a terminal, a progress bar. |
| `Checkpoint` | none | Continues after an interruption, see below. |
| `Team` | none | [Several computers](cluster.md) train together. |
| `Device` | processor | A [graphics card](gpu.md) computes. |
| `KeepZeros` | off | Weights that are zero at the start stay zero, for pruned networks, see [production](production.md#smaller-files). |
| `Workers` | all cores | Limit the number of cores. The result does not depend on it. |
| `Shards` | automatic | Parts of a batch that are computed at the same time, see [many cores](performance.md#many-cores). |
| `Loss` | from the data | Cross-entropy for classes, mean squared error for values. See [losses](#losses). |

Schedules change the learning rate from epoch to epoch: `nn.CosineDecay(epochs)` lowers it smoothly to almost zero, `nn.StepDecay(10, 0.5)` halves it every ten epochs, and `nn.OneCycle(epochs)` raises it first and lowers it then, which often needs fewer epochs. Any function `func(epoch int, base float64) float64` works.

With validation data, the network keeps the weights of the epoch with the lowest validation loss, or the best value of `Monitor`.

**No idea which learning rate to use?** `FindLearningRate` tries rates from 1e-6 to 1 on a few batches and suggests one. It changes neither the network nor the optimizer:

```go
search, err := nn.FindLearningRate(ctx, net, train, 100, nn.FitConfig{})
cfg.LearningRate = search.Best
```

## Adam or Muon

`DefaultAdam` suits almost everything. `nn.Muon()` often needs fewer epochs, above all for transformers:

```go
cfg := nn.FitConfig{Optimizer: nn.Muon(), LearningRate: 0.006}
```

Adam changes every weight on its own. Muon looks at all weights of a layer together and evens out the step, so that a few strong directions do not decide everything. It leaves biases, norms and the tables of `Embedding` and `Positions` to Adam. Both share the learning rate.

A small language model on the fairy tales of the brothers Grimm, one character after another, with a learning rate of 0.006:

| Optimizer | Epochs | Time | Validation loss |
| --- | ---: | ---: | ---: |
| `DefaultAdam` | 3 | 15 s | 1.51 |
| `DefaultAdam` | 4 | about 21 s | 1.45 |
| `Muon` | 3 | 22 s | **1.44** |

So the gain per epoch is clear, but the gain in the same time is small here. Muon pays off when data is scarce or batches are large, because its extra time does not depend on the batch. Very wide layers make it slow: its time grows with the square of the shorter side of the weights times the longer side.

## Continue after an interruption

```go
cfg.Checkpoint = persist.Checkpoint("run.checkpoint")
```

`Fit` then saves the weights, the state of the optimizer and the history after every epoch. If the program is stopped, start it again with the same network, data and configuration: it continues after the last complete epoch and ends with the same network as without the interruption, bit for bit. This does not cover the random changes of `data.Apply`, which has its own random source.

A finished training is not repeated. To train longer, increase `Epochs`; to start again, delete the file.

## Losses

| Loss | Use it for |
| --- | --- |
| `CrossEntropy` | One class per sample; the default for data with classes |
| `CrossEntropyWith(config)` | The same with class weights, for [rare classes](evaluation.md#rare-classes), or label smoothing |
| `BinaryCrossEntropy` | [Several labels](evaluation.md#several-labels-per-sample) per sample |
| `MeanSquaredError` | Values; the default for data without classes |
| `MeanAbsoluteError`, `Huber(delta)` | Values with outliers in the targets |
| `Quantiles(0.1, 0.5, 0.9)` | A range instead of a single value, see [ranges](evaluation.md#ranges) |
| `Gaussian` | A value and how sure it is |
| `Focal(2)` | One class is much more frequent than the others, as in pictures with much background |
| `Combine(CrossEntropy, Dice)` | A class for every pixel, with small areas that matter |
| `CTC` | A text whose position is unknown, see [speech](speech.md) |
| `Contrastive`, `Triplet`, `MatchPairs` | Similarity instead of classes, see [similarity](similarity.md) |

## Result

`Fit` returns a `History`. `Epochs` has the losses, the validation accuracy, the learning rate and the duration of every epoch, `BestEpoch` the number of the best one, counted from 0. It can be stored as JSON. `Stop` tells why training ended:

| `StopReason` | Meaning |
| --- | --- |
| `StopEpochs` | All epochs are done |
| `StopPatience` | The validation loss has stopped improving |
| `StopCallback` | `OnEpoch` or `OnStep` returned false |
| `StopDiverged` | The loss or the gradients were NaN or infinite again and again |

If `ctx` is cancelled, `Fit` returns its error.

**Robustness.** A step with a NaN or infinite loss or gradient is skipped and counted in `EpochStats.Skipped`. After ten such steps in a row, `Fit` stops with `StopDiverged`. The weights stay finite either way.

**Reproducibility.** Set `Rand` in both `nn.Config` and `nn.FitConfig`. The same seeds, data and configuration then give the same network, bit for bit, on the same machine. Different processor types can differ in the last digits.

## Look at a network

`net.WriteSummary(os.Stdout)` prints the output shape and the number of trained values of every layer:

```
layer      output     parameters
input      [1 28 28]
0 conv     [8 28 28]  80
1 relu     [8 28 28]  0
2 maxpool  [8 14 14]  0
3 flatten  [1568]     0
4 dense    [10]       15690
total                 15770
```

`net.NumParams()` returns only the total and `net.Params()` the parameters with their names.

## Evaluate and predict

```go
e, err := nn.Evaluate(ctx, net, test)     // loss and accuracy; package evaluation has much more
label, err := net.Classify(x)             // most likely class of one sample
scores, err := net.Scores(x)              // probability of every class
values, err := net.Predict(x)             // raw outputs, e.g. for regression
```

These methods are safe for concurrent use while no training runs. In a hot loop, create one `net.NewPredictor()` per goroutine: it reuses its memory and allocates nothing for networks made of the built-in layers.

## A loss of your own

A loss is a function of the outputs and the batch that returns one value. This one adds a small penalty for large outputs to the usual cross-entropy:

```go
loss := func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	return t.Add(nn.CrossEntropy(t, out, b), t.Scale(t.Mean(t.Mul(out, out)), 0.01))
}
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Loss: loss})
```

All operations are listed in [automatic differentiation](grad.md).

## Overfitting

[Diagnosis](diagnose.md) recognizes overfitting and other common problems for you.

If the training loss falls while the validation loss rises, the network learns the training samples by heart. What helps, roughly in this order: more data, `Patience`, `WeightDecay`, a `nn.Dropout(0.2)` layer, a smaller network.

## Why float32

All values are float32: half the memory of float64 and the common format of pretrained weights. Long sums, such as losses, are added up in float64. A quality test trains the same small network in both precisions with five seeds; the mean accuracy was 98.86 % in float32 and 98.87 % in float64.

## Step by step

`Fit` covers most cases. If the data depends on what the network does, or if two networks learn from each other, use a `Trainer`. It has the same optimizers and settings, but you write the loop:

```go
tr, err := nn.NewTrainer(net, nn.FitConfig{LearningRate: 0.001, ClipNorm: 1})
for range 1000 {
	stats, err := tr.Step(func(t *grad.Tape) *grad.Var {
		return t.MSE(tr.Forward(t, t.Const(x)), t.Const(want))
	})
}
```

`Step` changes only the network of its trainer. Other networks that take part in the loss stay as they are. With `Average`, `SwapAverage` exchanges the weights and their running average.

## Little memory

Training keeps the results of all layers for the way back. If large batches of a deep network do not fit into memory, wrap its blocks in `nn.Recompute(layers...)`: their results are computed again when they are needed. That costs about a third more time and changes nothing else. `Accumulate` is the other way: several small batches count as a large one.
