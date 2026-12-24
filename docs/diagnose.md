# Diagnosis

Training a network that computes correctly is easy; finding out why it does not learn is the hard part. Package `diagnose` measures what happens inside and says it in words.

## A report

```go
monitor := diagnose.NewMonitor(net, val)
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{OnEpoch: monitor.OnEpoch})

report := monitor.Report(history)
report.Classification, err = evaluation.Classify(ctx, net, test) // optional
err = report.Save("training.html")
```

The page shows learning curves, metrics, the size of the gradients of every layer, the confusion matrix, the samples with the highest loss and the findings. It is one file without scripts and loads nothing from the network, so you can send it to others.

The findings are also available in the program:

```go
for _, f := range report.Findings {
	fmt.Println(f)
}
```

```
warning: After epoch 12, the network learned the training data by heart: the validation loss rose
from 0.31 to 0.48 while the training loss fell. What helps: more or augmented data, WeightDecay, ...
```

| `Kind` | Meaning |
| --- | --- |
| `diverged`, `skipped steps` | The loss or gradients became NaN or infinite |
| `not learning` | The training loss hardly changes |
| `unstable` | The training loss goes up and down |
| `overfitting`, `gap` | The network does better on data it has seen |
| `still improving` | More epochs would help |
| `not finite` | The first layer with NaN or infinite values |
| `dead units` | Half of the neurons after a `ReLU` or more are zero for every sample |
| `constant output` | A layer returns the same for everything |
| `vanishing gradients`, `exploding gradients` | Some layers learn much slower or faster than the others |

The rules are rough. A finding is a hint where to look, and no finding is no proof that all is well.

`report.WriteHTML` writes the page to any `io.Writer`, and `diagnose.Explain(history, nil)` returns findings from the learning curves alone, without a monitor.

## One look inside

`Inspect` measures every layer for a few samples without training. It also finds the layer in which a NaN appears first:

```go
r, err := diagnose.Inspect(ctx, net, val, nil)
err = r.WriteSummary(os.Stdout)
```

```
layer    output  mean   deviation  zeros  dead units  weights  gradients
0 dense  [32]    -0.36  0.58       0 %    0 of 32     0.83     0.021
1 relu   [32]    0.099  0.24       75 %   0 of 32              
2 dense  [3]     -0.33  1.5        0 %    0 of 3      1.5      0.0076
```

What healthy numbers look like: deviations between about 0.1 and 10, gradients of all layers within a factor of 100, and few dead units.

## Time and memory

`diagnose.Profile` measures how long every layer takes, see [production](production.md#where-does-the-time-go).

## Your own questions

For questions of your own, `Network.Trace` calls a function with the output of every layer, and `FitConfig.OnStep` is called after every step, while the gradients are still in `Network.Params`.
