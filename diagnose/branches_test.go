package diagnose

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// The best epoch by another measure is not the one with the lowest loss.
func TestOverfittingAfterAnotherEpoch(t *testing.T) {
	h := &nn.History{BestEpoch: 0, Stop: nn.StopPatience}
	for i, v := range [][2]float64{{1, 1}, {0.5, 0.6}, {0.3, 0.4}, {0.1, 0.9}} {
		h.Epochs = append(h.Epochs, nn.EpochStats{Epoch: i, TrainLoss: v[0], ValLoss: v[1], HasVal: true, LearningRate: 0.001})
	}
	found := Explain(h, nil)
	if len(found) != 1 || found[0].Kind != "overfitting" {
		t.Errorf("%v", found)
	}
}

func TestInspectOfFrozenAndBrokenNetworks(t *testing.T) {
	n, set := network(t, []int{2}, nn.Dense(3), nn.ReLU(), nn.Dense(3)), spirals(t, 30)
	for _, p := range n.Params()[:2] { // the first layer
		p.Frozen = true
	}
	r, err := Inspect(ctx, n, set, nil)
	if err != nil {
		t.Fatal(err)
	}
	if r.Layers[0].Gradient != 0 || r.Layers[2].Gradient == 0 {
		t.Errorf("gradients %v and %v", r.Layers[0].Gradient, r.Layers[2].Gradient)
	}
	// Samples that do not fit the network.
	x, _ := tensor.New(4, 5)
	wide, err := data.Regression(x, x)
	if err != nil {
		t.Fatal(err)
	}
	if r, err := Inspect(ctx, n, wide, nil); err == nil {
		t.Errorf("%+v for samples of the wrong shape", r)
	}
}

func TestProfileStops(t *testing.T) {
	gone, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Profile(gone, network(t, []int{2}, nn.Dense(3)), 2); err != context.Canceled {
		t.Errorf("canceled: %v", err)
	}
}

func TestSaveOfABrokenReport(t *testing.T) {
	// A regression without values cannot be shown.
	r := &Report{Regression: &evaluation.Regression{}}
	if err := r.Save(filepath.Join(t.TempDir(), "report.html")); err == nil {
		t.Error("no error")
	}
}
