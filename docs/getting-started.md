# Getting started

This guide trains a first network, saves it and uses it. You need Go 1.24 or newer and no other software.

## The task

A machine reports its temperature and vibration. From examples with a known state, the network learns to tell whether the machine is ok or faulty. The rule is a circle, so no single limit for one of the values would do.

## The program

```
mkdir machine && cd machine
go mod init machine
go get github.com/breskos/gopher-deep@latest
```

Save this as `main.go` and start it with `go run .`:

```go
package main

import (
	"context"
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	ctx := context.Background()
	rng := rand.New(rand.NewPCG(1, 2)) // a fixed seed makes the result repeatable

	// 1. Data: temperature and vibration of a machine, scaled to about -1 to 1.
	var rows [][]float64
	var states []string
	for range 2000 {
		temperature, vibration := 2*rng.Float64()-1, 2*rng.Float64()-1
		state := "ok"
		if temperature*temperature+vibration*vibration > 0.6 {
			state = "faulty"
		}
		rows = append(rows, []float64{temperature, vibration})
		states = append(states, state)
	}
	x, err := tensor.FromRows(rows)
	if err != nil {
		return err
	}
	classes, labels := data.Classes(states) // labels in alphabetical order: "faulty" becomes 0, "ok" 1
	set, err := data.Classification(x, classes)
	if err != nil {
		return err
	}
	train, val, err := data.Split(set, 0.2, rng)
	if err != nil {
		return err
	}

	// 2. Network: two inputs, 16 values in between, one output per class.
	net, err := nn.New(nn.Config{
		Input:  []int{2},
		Layers: []nn.Layer{nn.Dense(16), nn.ReLU(), nn.Dense(len(labels))},
		Labels: labels,
		Rand:   rng,
	})
	if err != nil {
		return err
	}
	fmt.Println(net)

	// 3. Training: stops when the validation loss has not improved for 10 epochs.
	history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{
		Epochs: 200, Patience: 10, LearningRate: 0.01, Rand: rng,
	})
	if err != nil {
		return err
	}
	best := history.Epochs[history.BestEpoch]
	fmt.Printf("%d epochs, validation accuracy %.1f %%\n", len(history.Epochs), 100*best.ValAccuracy)

	// 4. Save, load and use it.
	if err := persist.SaveNetwork("machine.safetensors", net); err != nil {
		return err
	}
	net, err = persist.LoadNetwork("machine.safetensors")
	if err != nil {
		return err
	}
	sample, err := tensor.FromSlice([]float32{0.9, 0.7}, 2)
	if err != nil {
		return err
	}
	scores, err := net.Scores(sample)
	if err != nil {
		return err
	}
	fmt.Printf("faulty with a probability of %.1f %%\n", 100*scores["faulty"])
	return nil
}
```

It takes about a second and prints:

```
network [2] -> [2], 82 parameters
82 epochs, validation accuracy 99.0 %
faulty with a probability of 100.0 %
```

The numbers can differ a little on other processors.

## What happens

The pictures show a slightly harder task, three spirals, after 1, 3 and 40 epochs. The background is what the network thinks of every point:

![Three pictures of a network that learns to separate three spirals](pictures/learning.png)

1. **Data.** A sample is a tensor of numbers, here two. Networks learn best from numbers of about -1 to 1. A part of the data is kept for validation: only samples that the network has never seen show how good it is.
2. **Network.** `Dense` layers combine all values with weights, `ReLU` between them makes curved borders possible. The last layer has one output per class.
3. **Training.** `Fit` shows the network small groups of samples again and again and changes the weights so that the loss, a measure of the error, gets smaller. One pass over all samples is an epoch. With validation data, the best weights are kept.
4. **Use.** `Classify` returns the most likely class, `Scores` the probability of every class. Both are safe for concurrent use while no training runs, for example in a web server.

## If it does not learn

| What you see | What to try |
| --- | --- |
| The loss hardly falls | A higher `LearningRate`, more epochs, scaled inputs |
| The loss jumps or becomes NaN | A lower `LearningRate`, `ClipNorm: 1` |
| Training loss low, validation loss high | More data, `Patience`, `WeightDecay`, a smaller network |
| Always the same class | Check labels and scaling; one class may be much more frequent than the others |

## Next

- Images: [images](images.md), and [fine-tuning](finetuning.md) if you have few photos
- Time series and texts: [sequences](sequences.md)
- All settings of `Fit`: [training](training.md)
- You know PyTorch: [the counterpart of every name](pytorch.md)
- Everything else: [all guides](README.md)
