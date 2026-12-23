# Data

Training reads samples from a `data.Dataset`. It has two methods, `Len` and `Batch(indices)`, so samples can come from anywhere.

| Source | Function |
| --- | --- |
| Tensors in memory | `Classification(x, classes)`, `Regression(x, y)` |
| CSV files | `OpenCSV` |
| Images | `ImageFolder`, `MNIST`, see [images](images.md) |
| Time series and texts | `Windows`, `Vocabulary.Texts`, `NextTokens`, `Pairs`, see [sequences](sequences.md) and [transformers](transformers.md) |
| Everything else, such as a database | `Func` |

## CSV files

```go
file, err := data.OpenCSV("houses.csv", data.CSVConfig{Targets: []string{"price"}})
defer file.Close()
train, test, err := data.Split(file, 0.2, rng)
```

For classification, set `Class: "kind"` instead of `Targets` and use `file.Labels()` for the network. The file is checked completely at the start; a missing value or text in a column of numbers is an error with its line. For files with semicolons, set `Comma: ';'`.

Only the positions of the rows stay in memory, so the file can be much larger. If it fits, `data.InMemory(file)` is faster.

## Look at the data first

```go
a, err := data.Analyze(set) // before Split
err = a.WriteSummary(os.Stdout, labels)
```

It counts the classes, describes every column and says in words what is wrong: missing or extreme values, columns that never change, rare classes, copies of samples, and equal samples with different classes. Copies are a trap: if one is in the training data and the other in the test data, the test looks better than it is.

## Scale the values

Networks learn badly if one column has values around 0.01 and another around 100,000. Let the network do the scaling, so that training and predictions treat values the same:

```go
mean, deviation, err := data.Moments(train) // of the training data only
net, err := nn.New(nn.Config{
	Input:  []int{8},
	Layers: []nn.Layer{nn.Normalize(mean, deviation), nn.Dense(32), nn.ReLU(), nn.Dense(1)},
})
```

Scale the targets of a regression yourself, for example prices in units of 100,000.

## From a function

```go
set := data.Func(len(ids), func(i int) (data.Sample, error) {
	x, class, err := load(ids[i]) // from a database, an archive, ...
	return data.Sample{X: x, Class: class}, err
})
train := data.Parallel(set, 8) // up to 8 calls at the same time
```

`FitConfig.Prefetch` prepares the next batches while the network trains.

## Several inputs

A photo and a few numbers, or a text and its author: join the data sets and give every input layers of its own.

```go
set, err := data.Join(images, numbers) // the same samples in the same order
net, err := nn.New(nn.Config{
	Input: []int{1*28*28 + 5}, // all values of a sample in one row
	Layers: []nn.Layer{
		nn.Inputs(
			nn.Input{Shape: []int{1, 28, 28}, Layers: []nn.Layer{nn.Conv(8, 3), nn.ReLU(), nn.GlobalAvgPool()}},
			nn.Input{Shape: []int{5}},
		),
		nn.Dense(32), nn.ReLU(), nn.Dense(2),
	},
})
```

For a prediction, put the values of all inputs into one row in the same order.

## Several outputs

One network can answer several questions, for example the kind of a defect (3 classes) and its length:

```go
set, err := data.Regression(x, y) // y has two columns: the index of the class and the length
// ... the network ends with nn.Dense(4) ...
loss := nn.Heads(nn.Head{Outputs: 3, Classes: true}, nn.Head{Outputs: 1})
history, err := nn.Fit(ctx, net, set, nil, nn.FitConfig{Loss: loss})
y, err := net.Predict(x) // y[:3] are class scores, y[3] is the length
```

## A part of the data

`data.Subset(set, indices)` returns some of the samples, for example the ones of one customer. `data.SampleClasses(set)` returns the class of every sample, to choose them by class.

## Which data was it?

```go
fingerprint, err := data.Fingerprint(train) // for example "5f0c1d9a3b7e2468"
```

The same samples in the same order always give the same 16 digits, any change gives others. Store it [with the model](operation.md#a-model-file-that-tests-itself) to know later with which data it was trained. Take it before `data.Apply`, whose random changes differ every time.

## Rare classes

See [evaluation](evaluation.md#rare-classes) for `ClassWeights` and `Balance`.
