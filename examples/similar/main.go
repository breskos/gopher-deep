// Command similar learns to compare handwritten digits without knowing which
// digit is which, and then finds the most similar ones.
package main

import (
	"context"
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/explain"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	ctx, rng := context.Background(), rand.New(rand.NewPCG(1, 2))
	all, err := synth.Digits(4000, 1)
	if err != nil {
		return err
	}
	train, test, err := data.Cut(all, 0.25)
	if err != nil {
		return err
	}
	// Two changed copies of every image belong together. That is all the network
	// is told.
	views, err := data.Views(train, 2, rng, data.Crop(0.7), data.Rotate(15), data.Noise(0.1))
	if err != nil {
		return err
	}
	net, err := nn.New(nn.Config{Input: []int{2, 1, 28, 28}, Layers: []nn.Layer{nn.Twins(models.CNN(32)...)}, Rand: rng})
	if err != nil {
		return err
	}
	const epochs = 15
	if _, err := nn.Fit(ctx, net, views, nil, nn.FitConfig{
		Epochs: epochs, BatchSize: 128, Loss: nn.Contrastive(0.2), Rand: rng, Schedule: nn.CosineDecay(epochs),
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %2d  loss %.3f\n", s.Epoch, s.TrainLoss)
			return true
		},
	}); err != nil {
		return err
	}

	// The shared layers alone turn one image into a row of 32 values.
	encoder, err := net.Tower(0)
	if err != nil {
		return err
	}
	rows, want, err := nn.Outputs(ctx, encoder, test)
	if err != nil {
		return err
	}
	share, err := evaluation.NearestNeighbor.Value(rows, want)
	if err != nil {
		return err
	}
	fmt.Printf("\nmost similar image shows the same digit: %.0f %%, by chance 10 %%\n\n", 100*share)

	index, err := explain.NewIndex(rows)
	if err != nil {
		return err
	}
	for i := range 5 {
		row, err := rows.Row(i)
		if err != nil {
			return err
		}
		matches, err := index.Search(row.Data(), 6) // the first is the image itself
		if err != nil {
			return err
		}
		fmt.Printf("a %d is similar to", want.Classes[i])
		for _, m := range matches[1:] {
			fmt.Printf("  %d", want.Classes[m.Row])
		}
		fmt.Println()
	}
	return nil
}
