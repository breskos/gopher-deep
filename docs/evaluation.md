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
| `AUC(label)` | How well do the probabilities separate this label from the others? 0.5 is guessing. |
| `TopK(k)` | Is the right class among the k most likely ones? |

A value that is not defined, such as the precision of a label that was never predicted, is NaN.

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

`Classify` and `Scores` of a network assume exactly one label, so use `Predict` here: an output above 0 means a probability above 50 %.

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
