// Command forecast predicts the electricity demand of a town three hours ahead
// from the last 24 hours.
package main

import (
	"context"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/breskos/gopher-deep/data"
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
	const steps, ahead = 24, 3
	// One row per hour: demand, two values for the time of day, weekend.
	series, err := synth.Demand(24*200, 1)
	if err != nil {
		return err
	}
	all, err := data.Windows(series, steps, ahead, 0) // forecast column 0
	if err != nil {
		return err
	}
	// The test data must be later than the training data.
	train, test, err := data.Cut(all, 0.2)
	if err != nil {
		return err
	}

	rng := rand.New(rand.NewPCG(1, 2))
	net, err := nn.New(nn.Config{Input: []int{steps, 4}, Layers: models.GRU(1, 32), Rand: rng})
	if err != nil {
		return err
	}
	if _, err := nn.Fit(context.Background(), net, train, nil, nn.FitConfig{
		Epochs:       12,
		LearningRate: 0.005,
		ClipNorm:     1,
		Schedule:     nn.CosineDecay(12),
		Rand:         rng,
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %2d  loss %.4f\n", s.Epoch, s.TrainLoss)
			return true
		},
	}); err != nil {
		return err
	}
	e, err := nn.Evaluate(context.Background(), net, test)
	if err != nil {
		return err
	}
	fmt.Printf("\ntypical error on the test data: %.3f\n\n", math.Sqrt(e.Loss))

	fmt.Println("       * demand   o forecast")
	for i := range 48 {
		b, err := test.Batch([]int{i})
		if err != nil {
			return err
		}
		x, err := b.X.Row(0)
		if err != nil {
			return err
		}
		y, err := net.Predict(x)
		if err != nil {
			return err
		}
		line := []byte(strings.Repeat(" ", 61))
		line[column(b.Y.Data()[0])] = '*'
		line[column(y[0])] = 'o'
		fmt.Printf("%4d h %s\n", i, strings.TrimRight(string(line), " "))
	}
	return nil
}

func column(v float32) int { return min(max(int(30+12*v), 0), 60) }
