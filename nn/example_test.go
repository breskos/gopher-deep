package nn_test

import (
	"context"
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// A network learns when exactly one of two inputs is set.
func Example() {
	x, _ := tensor.FromRows([][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}})
	set, err := data.Classification(x, []int{0, 1, 1, 0})
	if err != nil {
		panic(err)
	}
	net, err := nn.New(nn.Config{
		Input:  []int{2},
		Layers: []nn.Layer{nn.Dense(16), nn.Tanh(), nn.Dense(2)},
		Labels: []string{"same", "different"},
		Rand:   rand.New(rand.NewPCG(1, 2)),
	})
	if err != nil {
		panic(err)
	}
	if _, err := nn.Fit(context.Background(), net, set, nil, nn.FitConfig{Epochs: 300, LearningRate: 0.03}); err != nil {
		panic(err)
	}
	for i := range 4 {
		sample, _ := x.Row(i)
		label, err := net.Classify(sample)
		fmt.Println(sample.Data(), label, err)
	}
	// Output:
	// [0 0] same <nil>
	// [0 1] different <nil>
	// [1 0] different <nil>
	// [1 1] same <nil>
}

// The rate halves every ten epochs.
func ExampleStepDecay() {
	schedule := nn.StepDecay(10, 0.5)
	fmt.Println(schedule(0, 0.01), schedule(10, 0.01), schedule(25, 0.01))
	// Output: 0.01 0.005 0.0025
}
