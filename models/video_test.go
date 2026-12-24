package models

import (
	"context"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// accuracy trains on one set and returns the accuracy on another one.
func accuracy(t *testing.T, input []int, layers []nn.Layer, set, test data.Dataset, cfg nn.FitConfig) float64 {
	t.Helper()
	n, _ := train(t, input, layers, set, cfg)
	e, err := nn.Evaluate(context.Background(), n, test)
	if err != nil {
		t.Fatal(err)
	}
	return e.Accuracy
}

func classes(t *testing.T, x *tensor.Tensor, c []int) data.Dataset {
	t.Helper()
	set, err := data.Classification(x, c)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func TestVideo(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
	make := func(n int, seed uint64) data.Dataset {
		x, moves, err := synth.Movements(n, 6, 12, seed)
		if err != nil {
			t.Fatal(err)
		}
		return classes(t, x, moves)
	}
	set, test, in := make(800, 1), make(300, 2), []int{6, 1, 12, 12}
	fit := nn.FitConfig{Epochs: 12, LearningRate: 0.004}
	good := accuracy(t, in, Video(4, 8), set, test, fit)
	// The simple method looks at every frame but not at their order.
	simple := accuracy(t, in, []nn.Layer{nn.Twins(nn.Flatten(), nn.Dense(32), nn.ReLU()), nn.MeanSteps(), nn.Dense(4)}, set, test, fit)
	t.Logf("directions: %.3f, without the order %.3f", good, simple)
	if good < 0.93 || simple > 0.6 {
		t.Errorf("directions: %.3f, without the order %.3f", good, simple)
	}
}

func TestVolumes(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
	const size = 12
	x, kinds, parts, err := synth.Volumes(1000, size, 1)
	if err != nil {
		t.Fatal(err)
	}
	y, others, places, err := synth.Volumes(200, size, 2)
	if err != nil {
		t.Fatal(err)
	}
	in := []int{1, size, size, size}
	good := accuracy(t, in, CNN(3), classes(t, x, kinds), classes(t, y, others), nn.FitConfig{Epochs: 20, LearningRate: 0.002})
	simple := accuracy(t, in, []nn.Layer{nn.Flatten(), nn.Dense(3)}, classes(t, x, kinds), classes(t, y, others), nn.FitConfig{Epochs: 12})
	t.Logf("things: %.3f, a single layer %.3f", good, simple)
	if good < 0.88 || good < simple+0.2 {
		t.Errorf("things: %.3f, a single layer %.3f", good, simple)
	}
	// Mark the values that belong to a thing, and which thing.
	good = accuracy(t, in, UNet(4, 6, 2), classes(t, x, parts), classes(t, y, places), nn.FitConfig{Epochs: 6, BatchSize: 8, LearningRate: 0.005})
	nothing := 0
	for _, p := range places {
		if p == 0 {
			nothing++
		}
	}
	simple = float64(nothing) / float64(len(places))
	t.Logf("marked: %.4f, always nothing %.4f", good, simple)
	if 1-good > (1-simple)/3 {
		t.Errorf("marked: %.4f, always nothing %.4f", good, simple)
	}
}
