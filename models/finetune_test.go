package models

import (
	"context"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

// otherCamera returns digits that look different from synth.Digits: pale, with
// a gray background. (For inverted images, the same training is worse than a new
// network, see docs/finetuning.md.)
func otherCamera(t *testing.T, n int, seed uint64) data.Dataset {
	t.Helper()
	set, err := synth.Digits(n, seed)
	if err != nil {
		t.Fatal(err)
	}
	set, err = data.InMemory(data.Apply(set, nil, func(_ *rand.Rand, x *tensor.Tensor) {
		for i, v := range x.Data() {
			x.Data()[i] = 0.3 + 0.4*v
		}
	}))
	if err != nil {
		t.Fatal(err)
	}
	return set
}

// A network that knows digits must adapt to images of another camera with a few
// examples better than a new network learns them.
func TestFineTuning(t *testing.T) {
	if testing.Short() {
		t.Skip("trains real networks")
	}
	t.Parallel()
	ctx := context.Background()
	newNet := func() *nn.Network {
		n, err := nn.New(nn.Config{Input: []int{1, synth.DigitSize, synth.DigitSize}, Layers: CNN(10), Rand: synth.Rand(1)})
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	fit := func(n *nn.Network, set data.Dataset, epochs int) {
		if _, err := nn.Fit(ctx, n, set, nil, nn.FitConfig{Epochs: epochs, BatchSize: 16, LearningRate: 0.002, Rand: synth.Rand(2)}); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(t.TempDir(), "digits.safetensors")
	first := newNet()
	known, err := synth.Digits(2000, 1)
	if err != nil {
		t.Fatal(err)
	}
	fit(first, known, 5)
	if err := persist.SaveNetwork(path, first); err != nil {
		t.Fatal(err)
	}

	few, test := otherCamera(t, 60, 2), otherCamera(t, 1000, 3)
	accuracy := func(prepare func(n *nn.Network)) float64 {
		n := newNet()
		prepare(n)
		fit(n, few, 30)
		e, err := nn.Evaluate(ctx, n, test)
		if err != nil {
			t.Fatal(err)
		}
		return e.Accuracy
	}
	pretrained := func(n *nn.Network) {
		if _, err := persist.LoadPretrained(path, n, nil); err != nil {
			t.Fatal(err)
		}
	}
	unchanged, err := nn.Evaluate(ctx, first, test)
	if err != nil {
		t.Fatal(err)
	}
	scratch := accuracy(func(*nn.Network) {})
	all := accuracy(pretrained)
	frozen := accuracy(func(n *nn.Network) {
		pretrained(n)
		if err := n.Freeze("0", "3"); err != nil { // the convolutions
			t.Fatal(err)
		}
	})
	lora := accuracy(func(n *nn.Network) {
		pretrained(n)
		if err := n.AddLoRA(4, synth.Rand(4)); err != nil {
			t.Fatal(err)
		}
	})
	t.Logf("accuracy with 60 images: unchanged %.3f, new %.3f, pretrained %.3f, frozen convolutions %.3f, LoRA %.3f", unchanged.Accuracy, scratch, all, frozen, lora)
	for name, a := range map[string]float64{"pretrained": all, "frozen": frozen, "LoRA": lora} {
		if a < scratch+0.1 {
			t.Errorf("%s: accuracy %.3f, a new network has %.3f", name, a, scratch)
		}
	}
}
