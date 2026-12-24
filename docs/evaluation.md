# Evaluation

`nn.Evaluate` returns loss and accuracy. Package `evaluation` answers the questions that follow: which classes go wrong, how badly, and for which samples? Always measure on data that was not used for training.

## One class per sample

```go
e, err := evaluation.Classify(ctx, net, test)
err = e.WriteSummary(os.Stdout)
err = e.WriteConfusionMatrix(os.Stdout)
```

```
label     samples  precision  recall  f1     auc
cat       41       0.700      0.683   0.691  0.896
dog       41       0.656      0.512   0.575  0.880
bird      38       0.583      0.737   0.651  0.845
mean      120                 0.644   0.639  0.874
accuracy  0.642
log loss  0.714
```

| Value | Question |
| --- | --- |
| `Accuracy` | How many predictions are right? Misleading if one class is much more frequent than the others. |
| `BalancedAccuracy`, `MacroF1` | The same, but every class counts equally |
| `Precision(label)` | If the network says "cat", how often is it one? |
| `Recall(label)` | How many of the cats does it find? |
| `F1(label)` | Precision and recall in one number |
| `Specificity(label)` | How many of the samples without this label does it recognize as such? |
| `AUC(label)` | How well do the probabilities separate this label from the others? 0.5 is guessing. |
| `TopK(k)` | Is the right class among the k most likely ones? |
| `LogLoss` | How good are the probabilities? Being sure and wrong costs most. |

A value that is not defined, such as the precision of a label that was never predicted, is NaN.

For outputs of another program, use `NewClassification`, `NewRegression` and `NewMultiLabel`. They take the predictions and the right answers instead of a network.

`e.Worst(20)` returns the samples with the highest loss and `e.Mistakes(10)` the labels that are confused most often. **Look at the worst samples before you change the network.** They show wrong labels, bad inputs and cases that the training data lacks.

## Values

```go
e, err := evaluation.Regress(ctx, net, test)
e.MAE()  // mean absolute error, in the unit of the targets
e.RMSE() // counts large errors more
e.R2()   // 1 is perfect, 0 is as good as always predicting the mean
e.Bias() // positive if the predictions are too high on average
```

## Several labels per sample

A photo can show a beach *and* a dog. Give the network one output per label, targets of 0 and 1 in `data.Regression`, and `nn.BinaryCrossEntropy` as loss:

```go
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Loss: nn.BinaryCrossEntropy, Metrics: []nn.Metric{evaluation.MicroF1}})
e, err := evaluation.Tag(ctx, net, test, 0.5) // predict a label from 50 % on
```

`Classify` and `Scores` of a network assume exactly one label, so use `Predict` here: an output above 0 means a probability above 50 %. `e.MicroF1()` and `e.MacroF1()` sum up all labels; `e.ExactMatch()` is the share of samples with every label right.

## During the training

Every metric can be computed after each epoch. `Monitor` makes it decide about the best epoch and early stopping, instead of the loss:

```go
nn.FitConfig{
	Metrics:  []nn.Metric{evaluation.MacroF1, evaluation.TopK(5)},
	Monitor:  "macro f1",
	Patience: 5,
}
```

`nn.Metric` is a struct with a function, so you can write your own.

## Rare classes

If one class is much rarer than the others, a network learns to ignore it. Two remedies, of which you need only one:

```go
weights, err := data.ClassWeights(train, 2)                // rare classes count more
loss := nn.CrossEntropyWith(nn.CrossEntropyConfig{Weights: weights})

train, err = data.Balance(train, rng)                      // or rare samples appear more often
```

Judge the result by `BalancedAccuracy` or the `F1` of the rare class, not by accuracy.

## Can I trust the probabilities?

If a network says 90 %, it should be right in 90 % of these cases. Many are too sure of themselves.

```go
table, gap := e.Calibration(10) // gap 0.08: probabilities are off by 8 points on average

t, err := evaluation.Temperature(ctx, net, val) // for example 1.8
err = net.SetTemperature(t)                     // Scores and Classify are honest now
```

The temperature does not change which label wins, and it is saved with the network. `Predict` still returns the plain outputs.

## From which probability on?

If overlooking a defect costs 50 times as much as checking a good part again, 50 % is the wrong limit:

```go
threshold, cost, err := e.BestThreshold("defect", 1, 50)
```

Choose it with validation data and measure the result with test data.

## Is the new network really better?

91 % instead of 90 % can be luck. `Compare` runs both networks on the same samples, which neither has seen in training:

```go
c, err := evaluation.Compare(ctx, current, candidate, test)
fmt.Println(c.Current, c.Candidate, c.Gain, c.Error)
if c.Better() {
	// more than chance explains
}
```

It compares the accuracy, or the mean absolute error if the targets are values. `Error` tells how much `Gain` varies by the choice of samples. If both are equally good, `Better` is true in about 1 of 20 cases, so do not try twenty candidates on the same data. A server can decide by itself with [`SwapIfBetter`](operation.md#swap-only-for-something-better).

## Does the network know this kind of input?

A network answers even if the input is nothing like its training data. With `Dropout` layers, you can ask it several times, with other values dropped each time:

```go
mean, deviation, err := evaluation.Uncertainty(ctx, net, x, 30, rng)
```

A large deviation means: do not rely on this answer. Values that never occurred in training are found faster with [`serve.NewLimits`](operation.md#reject-strange-inputs).

## Wrong labels

```go
for _, s := range e.Suspects(50) {
	fmt.Println(s.Sample, "is labeled", s.Actual, "but looks like", s.Predicted)
}
```

It lists samples for which the network is as sure of another label as it usually is for real samples of that label. Check them by hand. `data.Analyze` finds equal samples with different labels without any network, see [data](data.md#look-at-the-data-first).

## Ranges

A single number hides how sure a forecast is. There are two ways to a range.

**A network for ranges.** It returns one value per level and learns with `nn.Quantiles`. The ranges are wide where the data varies much and narrow where it does not:

```go
net, err := nn.New(nn.Config{Input: []int{24, 4}, Layers: models.GRU(3, 32)}) // three levels
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Loss: nn.Quantiles(0.1, 0.5, 0.9)})

out, want, err := nn.Outputs(ctx, net, test)
e, err := evaluation.NewIntervals(out, want.Y, 0.1, 0.5, 0.9)
err = e.WriteSummary(os.Stdout) // promised and real shares
```

`Coverage` should be close to `Expected`, here 0.8. If it is lower, the network promises too much. Among honest networks, the one with the smallest `Width` is the best.

**Any network for values.** Its errors on samples that it has not seen show how large a range must be:

```go
e, err := evaluation.Regress(ctx, net, calibration)
margin := e.Margin(0.9) // 90 % of new targets lie within prediction ± margin
```

This holds for every network and every kind of error, as long as the new samples are like those of the calibration. The range has the same width everywhere.

## Texts

`WordErrors` and `CharacterErrors` compare texts with the right ones, and `Edits` counts the differences between any two lists. For networks trained with `nn.CTC`, use the metric `TokenErrors`; see [speech](speech.md#is-it-good).

## Generated samples

`Frechet` tells how much generated samples resemble real ones, see [create](generate.md#are-they-good).

## Areas in images

For networks that assign a class to every pixel, `IoU` tells how well the predicted and the real area of a label overlap, and `MeanIoU` is the mean over all labels. Unlike the accuracy, it is not high just because most pixels are background. As metric for `Fit`, use `evaluation.MeanIoU`.
