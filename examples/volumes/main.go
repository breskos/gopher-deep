// Command volumes learns from data with a third dimension: it finds things in noisy
// scans, or tells in which direction something moves in a video.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"strings"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
)

func main() {
	what := flag.String("what", "scans", "scans or videos")
	epochs := flag.Int("epochs", 10, "passes over the training data")
	flag.Parse()
	run := map[string]func(int) error{"scans": scans, "videos": videos}[*what]
	if run == nil {
		log.Fatalf("unknown data %q", *what)
	}
	if err := run(*epochs); err != nil {
		log.Fatal(err)
	}
}

func fit(input []int, layers []nn.Layer, labels []string, train, test data.Dataset, epochs int) (*nn.Network, error) {
	rng, ctx := rand.New(rand.NewPCG(1, 2)), context.Background()
	net, err := nn.New(nn.Config{Input: input, Layers: layers, Labels: labels, Rand: rng})
	if err != nil {
		return nil, err
	}
	fmt.Println(net)
	if _, err := nn.Fit(ctx, net, train, nil, nn.FitConfig{Epochs: epochs, BatchSize: 16, LearningRate: 0.004, Rand: rng, Progress: os.Stderr}); err != nil {
		return nil, err
	}
	e, err := nn.Evaluate(ctx, net, test)
	if err != nil {
		return nil, err
	}
	fmt.Printf("%.1f %% of the answers for new data are right\n", 100*e.Accuracy)
	return net, nil
}

// videos tells directions. [frames, channels, height, width]
func videos(epochs int) error {
	const frames, size = 8, 16
	sets := make([]data.Dataset, 2)
	for i, n := range []int{1500, 300} {
		x, moves, err := synth.Movements(n, frames, size, uint64(i+1))
		if err != nil {
			return err
		}
		if sets[i], err = data.Classification(x, moves); err != nil {
			return err
		}
	}
	_, err := fit([]int{frames, 1, size, size}, models.Video(len(synth.MoveNames), 8), synth.MoveNames, sets[0], sets[1], epochs)
	return err
}

// scans marks every value that belongs to a thing. [channels, depth, height, width]
func scans(epochs int) error {
	const size = 16
	sets, labels := make([]data.Dataset, 2), append([]string{"nothing"}, synth.SolidNames...)
	for i, n := range []int{600, 100} {
		x, _, parts, err := synth.Volumes(n, size, uint64(i+1))
		if err != nil {
			return err
		}
		if sets[i], err = data.Classification(x, parts); err != nil {
			return err
		}
	}
	net, err := fit([]int{1, size, size, size}, models.UNet(len(labels), 8, 2), labels, sets[0], sets[1], epochs)
	if err != nil {
		return err
	}
	// Show the middle layer of the first new scan and what the network finds.
	b, err := sets[1].Batch([]int{0})
	if err != nil {
		return err
	}
	scores, err := net.PredictBatch(b.X)
	if err != nil {
		return err
	}
	for y := range size {
		var scan, found strings.Builder
		for x := range size {
			at := (size/2*size+y)*size + x
			scan.WriteByte(" .:*#"[min(max(int(5*b.X.Data()[at]), 0), 4)])
			best := 0
			for c := range labels {
				if scores.Data()[at*len(labels)+c] > scores.Data()[at*len(labels)+best] {
					best = c
				}
			}
			found.WriteByte(" BRP"[best])
		}
		fmt.Println(scan.String(), "|", found.String())
	}
	fmt.Println("left: the scan, right: what the network marks (Ball, Rod, Plate)")
	return nil
}
