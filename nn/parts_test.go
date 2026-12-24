package nn

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/tensor"
)

// Every number of workers must give the same network, bit for bit.
func TestShards(t *testing.T) {
	set, err := synth.Digits(40, 1)
	if err != nil {
		t.Fatal(err)
	}
	train := func(shards, workers int) ([]float32, float64) {
		n, err := New(Config{Input: []int{1, 28, 28}, Rand: synth.Rand(1), Layers: []Layer{
			Conv(4, 3), BatchNorm(), ReLU(), MaxPool(4), Flatten(), Dropout(0.2), Dense(10)}})
		if err != nil {
			t.Fatal(err)
		}
		h, err := Fit(context.Background(), n, set, set, FitConfig{
			Epochs: 2, BatchSize: 13, Accumulate: 2, Shards: shards, Workers: workers, Rand: synth.Rand(2)})
		if err != nil {
			t.Fatal(err)
		}
		var all []float32
		for _, p := range n.Params() {
			all = append(all, p.Value.Data()...)
		}
		return all, h.Epochs[1].ValLoss
	}
	for _, shards := range []int{0, 1, 4} {
		want, loss := train(shards, 1)
		for _, workers := range []int{0, 3, 8} {
			if got, l := train(shards, workers); !slices.Equal(got, want) || l != loss {
				t.Errorf("%d shards: another result with %d workers", shards, workers)
			}
		}
	}
	if _, err := Fit(context.Background(), nil, set, nil, FitConfig{Shards: -1}); err == nil {
		t.Error("negative shards must be an error")
	}
}

func TestParts(t *testing.T) {
	build := func(input int, layers ...Layer) *Network {
		n, err := New(Config{Input: []int{input}, Layers: layers, Rand: synth.Rand(1)})
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	small := build(2, Dense(16), ReLU(), Dense(3))
	if p := small.parts(32, true); p != 1 {
		t.Errorf("%d parts for a tiny network", p)
	}
	large := build(1024, Dense(1024), ReLU(), Dense(1024))
	if p := large.parts(64, false); p != maxParts {
		t.Errorf("%d parts for predictions of a large network, want %d", p, maxParts)
	}
	// Adding up the gradients of a dense network costs as much as it saves.
	if p := large.parts(8, true); p != 1 {
		t.Errorf("%d parts to train a dense network with small batches", p)
	}
	if p := large.parts(1024, true); p < 2 {
		t.Errorf("%d parts to train a dense network with large batches", p)
	}
	x, err := tensor.New(64, 1024)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(i%7) - 3
	}
	all, err := large.PredictBatch(x)
	if err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{0, 31, 63} {
		row, _ := x.Row(i)
		y, err := large.Predict(row)
		if err != nil {
			t.Fatal(err)
		}
		for k, v := range y {
			if got := all.Data()[i*1024+k]; math.Abs(float64(got-v)) > 1e-4 {
				t.Fatalf("sample %d, output %d: %v in a batch, %v alone", i, k, got, v)
			}
		}
	}
}
