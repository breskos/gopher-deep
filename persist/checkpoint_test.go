package persist

import (
	"context"
	"errors"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
)

// A training that is interrupted twice must end like one without interruption.
func TestCheckpoint(t *testing.T) {
	set, err := synth.SpiralSet(200, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	train, val, err := data.Split(set, 0.3, synth.Rand(2))
	if err != nil {
		t.Fatal(err)
	}
	net := func() *nn.Network {
		n, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(16), nn.BatchNorm(), nn.ReLU(), nn.Dropout(0.1), nn.Dense(3)}, Rand: synth.Rand(3)})
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	for name, opt := range map[string]func() nn.Optimizer{
		"adam": nn.DefaultAdam, "nesterov": func() nn.Optimizer { return nn.Nesterov(0.9) },
		"rmsprop": func() nn.Optimizer { return nn.RMSprop(0.99) }, "adagrad": nn.Adagrad, "sgd": nn.SGD,
	} {
		run := func(path string, stopAfter ...int) (*nn.Network, *nn.History) {
			t.Helper()
			var n *nn.Network
			var h *nn.History
			for _, stop := range append(stopAfter, 100) {
				ctx, cancel := context.WithCancel(context.Background())
				steps := 0
				n = net()
				h, err = nn.Fit(ctx, n, train, val, nn.FitConfig{
					Epochs: 12, Optimizer: opt(), LearningRate: 0.01, Average: 0.9, WarmupSteps: 10, Patience: 9, Rand: synth.Rand(4), Checkpoint: Checkpoint(path),
					OnStep: func(nn.StepStats) bool { // in the middle of an epoch
						if steps++; steps == stop {
							cancel()
						}
						return true
					},
				})
				cancel()
				if stop < 100 && !errors.Is(err, context.Canceled) || stop == 100 && err != nil {
					t.Fatalf("%s: %v", name, err)
				}
			}
			return n, h
		}
		dir := t.TempDir()
		a, ha := run(filepath.Join(dir, "a"))
		b, hb := run(filepath.Join(dir, "b"), 13, 22)
		for i, p := range a.Params() {
			if !slices.Equal(p.Value.Data(), b.Params()[i].Value.Data()) {
				t.Errorf("%s: %s differs after an interruption", name, p.Name)
			}
		}
		if len(ha.Epochs) != len(hb.Epochs) || ha.BestEpoch != hb.BestEpoch || ha.Stop != hb.Stop {
			t.Errorf("%s: %d epochs, best %d; with interruptions %d, %d", name, len(ha.Epochs), ha.BestEpoch, len(hb.Epochs), hb.BestEpoch)
		}
		// A finished training is not repeated.
		if c, _ := run(filepath.Join(dir, "a")); !slices.Equal(c.Params()[0].Value.Data(), a.Params()[0].Value.Data()) {
			t.Errorf("%s: loading a finished training changed the result", name)
		}
	}
}

func TestCheckpointErrors(t *testing.T) {
	dir := t.TempDir()
	set, err := synth.SpiralSet(40, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	fit := func(hidden int, path string, opt nn.Optimizer) error {
		n, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(hidden), nn.Dense(2)}, Rand: rand.New(rand.NewPCG(1, 1))})
		if err != nil {
			t.Fatal(err)
		}
		_, err = nn.Fit(context.Background(), n, set, nil, nn.FitConfig{Epochs: 1, Optimizer: opt, Checkpoint: Checkpoint(path)})
		return err
	}
	path := filepath.Join(dir, "run")
	if err := fit(4, path, nil); err != nil {
		t.Fatal(err)
	}
	if err := fit(5, path, nil); err == nil {
		t.Error("the checkpoint of another network was accepted")
	}
	if err := fit(4, path, nn.Momentum(0.9)); err == nil {
		t.Error("the checkpoint of another optimizer was accepted")
	}
	broken := filepath.Join(dir, "broken")
	if err := os.WriteFile(broken, []byte("no checkpoint"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := fit(4, broken, nil); !errors.Is(err, ErrFormat) {
		t.Errorf("a broken file gives %v", err)
	}
	if err := fit(4, filepath.Join(dir, "missing", "run"), nil); err == nil {
		t.Error("a folder that does not exist was accepted")
	}
}
