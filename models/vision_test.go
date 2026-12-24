package models

import (
	"context"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
)

// A vision transformer must do better than one dense layer, which sees all
// pixels but not how they belong together.
func TestVisionTransformer(t *testing.T) {
	set, err := synth.Digits(3000, 1)
	if err != nil {
		t.Fatal(err)
	}
	train, test, err := data.Cut(set, 0.2)
	if err != nil {
		t.Fatal(err)
	}
	accuracy := func(layers []nn.Layer) float64 {
		rng := synth.Rand(1)
		n, err := nn.New(nn.Config{Input: []int{1, 28, 28}, Layers: layers, Rand: rng})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := nn.Fit(context.Background(), n, train, nil, nn.FitConfig{Epochs: 8, BatchSize: 32, LearningRate: 0.002, WarmupSteps: 50, Schedule: nn.CosineDecay(8), Rand: rng}); err != nil {
			t.Fatal(err)
		}
		e, err := nn.Evaluate(context.Background(), n, test)
		if err != nil {
			t.Fatal(err)
		}
		return e.Accuracy
	}
	vision := accuracy(VisionTransformer(10, 7, TransformerConfig{Width: 48}))
	simple := accuracy([]nn.Layer{nn.Flatten(), nn.Dense(10)})
	t.Logf("vision transformer %.3f, one layer %.3f", vision, simple)
	if vision < 0.85 || vision < simple+0.05 {
		t.Error("the transformer learns too little")
	}
	n, err := nn.New(nn.Config{Input: []int{3, 16, 32}, Layers: VisionTransformer(2, 8, TransformerConfig{Rotary: true})})
	if err != nil || n.Output()[0] != 2 {
		t.Errorf("%v %v", n, err)
	}
	if _, err := nn.New(nn.Config{Input: []int{3, 16, 16}, Layers: VisionTransformer(2, 0, TransformerConfig{})}); err == nil {
		t.Error("patches without pixels")
	}
}
