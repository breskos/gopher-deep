# Experiments

Package `tune` finds good settings and keeps track of what you have tried.

## Search for settings

```go
space := tune.Space{
	"rate":    tune.Log(1e-4, 1e-1),     // spread evenly on a log scale
	"hidden":  tune.Choice(16, 32, 64),
	"dropout": tune.Range(0, 0.5),
}
result, err := tune.Search(ctx, space, func(ctx context.Context, t *tune.Trial) (float64, error) {
	net, err := nn.New(nn.Config{
		Input:  []int{8},
		Layers: []nn.Layer{nn.Dense(t.Int("hidden")), nn.ReLU(), nn.Dropout(t.Get("dropout")), nn.Dense(3)},
		Rand:   t.Rand,
	})
	if err != nil {
		return 0, err
	}
	h, err := nn.Fit(ctx, net, train, val, nn.FitConfig{LearningRate: t.Get("rate"), Epochs: 50, OnEpoch: t.OnEpoch, Rand: t.Rand})
	if err != nil {
		return 0, err
	}
	return h.Epochs[h.BestEpoch].ValLoss, nil
}, tune.Config{Trials: 30})

fmt.Println(result.Best().Settings)
```

- `t.OnEpoch` stops trials that are worse than half of the others, which saves much of the time.
- Without `Trials`, `Search` tries all combinations of `Choice`.
- The smallest result wins. For accuracy or F1, set `Higher: true`.
- `Rand` makes the search repeatable, `Patience` is the number of epochs before a trial may be stopped, and `OnTrial` is called after every trial; returning false ends the search early.
- `Parallel` runs several trials at the same time. Set `FitConfig.Workers` and `Shards` to 1 then.
- `nn.FindLearningRate` finds a learning rate in a single short run.

Measure the winner on test data that the search has not seen. The best of many results is always a little lucky.

## Cross-validation

With little data, one test set says little. `CrossValidate` trains several times and tests on other samples each time:

```go
score, err := tune.CrossValidate(ctx, set, 5, rng, func(ctx context.Context, fold int, f tune.Fold) (float64, error) {
	net, err := newNetwork()
	// ... nn.Fit on f.Train ...
	e, err := nn.Evaluate(ctx, net, f.Test)
	return e.Accuracy, err
})
fmt.Printf("%.3f ± %.3f\n", score.Mean, score.Deviation)
```

If the difference between two networks is smaller than the deviation, it means little.

`tune.Folds` returns only the parts, for a loop of your own.

`CrossPredict` predicts every sample with a network that has not seen it. Together with `Suspects`, it finds [wrong labels](evaluation.md#wrong-labels) in the whole data set.

## Compare runs

```go
err = tune.Append("runs.jsonl", tune.Run{
	Name:     "with dropout",
	Settings: map[string]float64{"dropout": 0.3},
	Results:  map[string]float64{"accuracy": e.Accuracy},
	History:  history,
})

runs, err := tune.Runs("runs.jsonl")
err = tune.WriteRuns(os.Stdout, runs, "accuracy", true)
```

The log is a text file with one JSON object per line.

## TensorBoard

```go
err = tune.WriteTensorBoard("runs/first", history)
```

Then start `tensorboard --logdir runs`. The files follow the published format and are checked by tests, but the tests do not open them in TensorBoard.
