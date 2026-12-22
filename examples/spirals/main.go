// Command spirals trains a small network to tell three interleaved spirals
// apart, saves it, loads it again and draws what it has learned.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

var arms = []string{"red", "green", "blue"}

func main() {
	out := flag.String("out", "spirals.safetensors", "where to store the trained network")
	flag.Parse()
	if err := run(*out); err != nil {
		log.Fatal(err)
	}
}

func run(path string) error {
	rng := rand.New(rand.NewPCG(1, 2))
	points, names := spirals(3000, rng)

	// Class names become indices; labels lists the names in order.
	classes, labels := data.Classes(names)
	x, err := tensor.FromRows(points)
	if err != nil {
		return err
	}
	all, err := data.Classification(x, classes)
	if err != nil {
		return err
	}
	train, val, err := data.Split(all, 0.2, rng)
	if err != nil {
		return err
	}

	net, err := nn.New(nn.Config{
		Input: []int{2},
		Layers: []nn.Layer{
			nn.Dense(64), nn.ReLU(),
			nn.Dense(64), nn.ReLU(),
			nn.Dense(len(labels)),
		},
		Labels: labels,
		Rand:   rng,
	})
	if err != nil {
		return err
	}
	if err := net.WriteSummary(os.Stdout); err != nil {
		return err
	}

	history, err := nn.Fit(context.Background(), net, train, val, nn.FitConfig{
		LearningRate: 0.003,
		Patience:     10,
		Rand:         rng,
		OnEpoch: func(s nn.EpochStats) bool {
			if s.Epoch%5 == 0 {
				fmt.Printf("epoch %3d  loss %.4f  validation %.1f %%\n", s.Epoch, s.TrainLoss, 100*s.ValAccuracy)
			}
			return true
		},
	})
	if err != nil {
		return err
	}
	fmt.Printf("%s, best epoch %d\n", history.Stop, history.BestEpoch)

	if err := persist.SaveNetwork(path, net); err != nil {
		return err
	}
	loaded, err := persist.LoadNetwork(path)
	if err != nil {
		return err
	}
	return draw(loaded)
}

// spirals returns noisy points on three spiral arms.
func spirals(n int, rng *rand.Rand) (points [][]float64, names []string) {
	for i := range n {
		arm := i % len(arms)
		r := rng.Float64()
		angle := 2*math.Pi*float64(arm)/float64(len(arms)) + 2.5*math.Pi*r
		points = append(points, []float64{
			r*math.Cos(angle) + 0.015*rng.NormFloat64(),
			r*math.Sin(angle) + 0.015*rng.NormFloat64(),
		})
		names = append(names, arms[arm])
	}
	return points, names
}

// draw prints the class of every point of a grid.
func draw(net *nn.Network) error {
	for y := 1.0; y >= -1; y -= 0.1 {
		for x := -1.0; x <= 1; x += 0.05 {
			point, err := tensor.FromSlice([]float32{float32(x), float32(y)}, 2)
			if err != nil {
				return err
			}
			label, err := net.Classify(point)
			if err != nil {
				return err
			}
			fmt.Print(map[string]string{"red": "#", "green": ".", "blue": "o"}[label])
		}
		fmt.Println()
	}
	return nil
}
