package models

import (
	"context"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/sound"
)

// A network must recognize artificial words, and it must hear the same if the
// sound arrives in small pieces.
func TestWords(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
	f, err := sound.NewFeatures(sound.Config{Rate: synth.WordRate, Bands: 24, Step: 20 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	words := func(n int, seed uint64) (data.Dataset, [][]float32) {
		clips, classes := synth.Words(n, seed)
		set, err := data.InMemory(data.Func(n, func(i int) (data.Sample, error) {
			x, err := f.Compute(&sound.Clip{Rate: synth.WordRate, Samples: clips[i]})
			return data.Sample{X: x, Class: classes[i]}, err
		}))
		if err != nil {
			t.Fatal(err)
		}
		return set, clips
	}
	train, _ := words(300, 1)
	test, clips := words(200, 2)
	mean, deviation, err := data.Moments(train)
	if err != nil {
		t.Fatal(err)
	}
	n, err := nn.New(nn.Config{
		Input: f.Shape(time.Second), Labels: synth.WordNames, Rand: synth.Rand(1),
		Layers: append([]nn.Layer{nn.Normalize(mean, deviation)}, TCN(len(synth.WordNames), 24, 4)...),
	})
	if err != nil {
		t.Fatal(err)
	}
	noisy := data.Apply(train, synth.Rand(2), sound.Delay(3), sound.Mask(4, 3))
	if _, err := nn.Fit(context.Background(), n, noisy, nil, nn.FitConfig{Epochs: 12, BatchSize: 16, LearningRate: 0.003, Rand: synth.Rand(3)}); err != nil {
		t.Fatal(err)
	}
	e, err := nn.Evaluate(context.Background(), n, test)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("accuracy %.3f", e.Accuracy)
	// Processors round sums in another order, so training takes another path: 0.99 on arm64
	// and 0.935 on amd64.
	if e.Accuracy < 0.93 {
		t.Errorf("accuracy %.3f", e.Accuracy)
	}

	stepper, err := n.NewStepper()
	if err != nil {
		t.Fatal(err)
	}
	b, err := test.Batch([]int{0})
	if err != nil {
		t.Fatal(err)
	}
	want, err := n.PredictBatch(b.X)
	if err != nil {
		t.Fatal(err)
	}
	var got []float32
	err = f.NewStream().Write(clips[0], func(row []float32) error {
		got, err = stepper.Step(row...)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range want.Data() {
		if d := got[i] - v; d > 1e-3 || d < -1e-3 {
			t.Fatalf("in pieces %v, at once %v", got, want.Data())
		}
	}
}

func TestTCN(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{40, 3}, Layers: TCN(2, 8, 3), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, 120)
	for i := range x {
		x[i] = float32(i%7) / 7
	}
	result := func() float32 {
		s, err := n.NewStepper()
		if err != nil {
			t.Fatal(err)
		}
		var y []float32
		for i := range 40 {
			if y, err = s.Step(x[3*i : 3*i+3]...); err != nil {
				t.Fatal(err)
			}
		}
		return y[0]
	}
	// Two filters of three steps per level see 4·(2^3-1) = 28 steps of the past.
	before := result()
	x[3*(39-29)] += 5
	if result() != before {
		t.Error("a step that is too old changes the result")
	}
	x[3*(39-28)] += 5
	if result() == before {
		t.Error("the oldest step does not matter")
	}
}
