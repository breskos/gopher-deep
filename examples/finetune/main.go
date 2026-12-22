// Command finetune adapts a network that knows digits to pale images of
// another camera with only 60 examples.
package main

import (
	"context"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	dir, err := os.MkdirTemp("", "finetune")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(dir) }()
	path := filepath.Join(dir, "digits.safetensors")

	known, err := synth.Digits(2000, 1)
	if err != nil {
		return err
	}
	few, err := pale(60, 2)
	if err != nil {
		return err
	}
	test, err := pale(1000, 3)
	if err != nil {
		return err
	}

	// The first network learns from many ordinary images.
	first, err := newNet()
	if err != nil {
		return err
	}
	if err := fit(ctx, first, known, 5); err != nil {
		return err
	}
	if err := persist.SaveNetwork(path, first); err != nil {
		return err
	}
	if err := report(ctx, "without further training", first, test); err != nil {
		return err
	}

	scratch, err := newNet()
	if err != nil {
		return err
	}
	if err := fit(ctx, scratch, few, 30); err != nil {
		return err
	}
	if err := report(ctx, "new network, 60 images", scratch, test); err != nil {
		return err
	}

	adapted, err := newNet()
	if err != nil {
		return err
	}
	missing, err := persist.LoadPretrained(path, adapted, nil)
	if err != nil {
		return err
	}
	if len(missing) > 0 {
		return fmt.Errorf("no weights for %v", missing)
	}
	if err := adapted.AddLoRA(4, rand.New(rand.NewPCG(3, 3))); err != nil {
		return err
	}
	if err := fit(ctx, adapted, few, 30); err != nil {
		return err
	}
	adapted.MergeLoRA()
	return report(ctx, "LoRA, 60 images", adapted, test)
}

func newNet() (*nn.Network, error) {
	return nn.New(nn.Config{
		Input:  []int{1, synth.DigitSize, synth.DigitSize},
		Layers: models.CNN(10),
		Rand:   rand.New(rand.NewPCG(1, 1)),
	})
}

func fit(ctx context.Context, net *nn.Network, set data.Dataset, epochs int) error {
	_, err := nn.Fit(ctx, net, set, nil, nn.FitConfig{
		Epochs: epochs, BatchSize: 16, LearningRate: 0.002, Rand: rand.New(rand.NewPCG(2, 2)),
	})
	return err
}

func report(ctx context.Context, name string, net *nn.Network, test data.Dataset) error {
	e, err := nn.Evaluate(ctx, net, test)
	if err != nil {
		return err
	}
	fmt.Printf("%-26s %5.1f %% of the pale images\n", name, 100*e.Accuracy)
	return nil
}

// pale returns digits with little contrast on a gray background.
func pale(n int, seed uint64) (data.Dataset, error) {
	set, err := synth.Digits(n, seed)
	if err != nil {
		return nil, err
	}
	return data.InMemory(data.Apply(set, nil, func(_ *rand.Rand, x *tensor.Tensor) {
		for i, v := range x.Data() {
			x.Data()[i] = 0.3 + 0.4*v
		}
	}))
}
