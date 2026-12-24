// This example trains a network on several computers. Copy the program to all of them, and
// give all the same secret. One leads, and the others join it:
//
//	export CLUSTER_SECRET=$(openssl rand -hex 16)
//	go run ./examples/cluster -lead :7070 -size 2
//	go run ./examples/cluster -join 192.168.1.10:7070
//
// To try it out, use two terminals on one computer, with -workers 2 for both and -join
// localhost:7070. Without -lead and -join, it trains alone, for a comparison.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"os"
	"os/signal"
	"time"

	"github.com/breskos/gopher-deep/cluster"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
)

func main() {
	log.SetFlags(0)
	lead := flag.String("lead", "", "wait at this address for the others, such as :7070")
	join := flag.String("join", "", "address of the computer that leads")
	size := flag.Int("size", 2, "number of computers, for the one that leads")
	power := flag.Float64("power", 1, "share of the work: 2 for a computer that is twice as fast")
	compress := flag.Bool("compress", false, "send half as much, for slow networks")
	epochs := flag.Int("epochs", 3, "passes over the training data")
	workers := flag.Int("workers", 0, "number of cores, 0 for all")
	seed := flag.Uint64("seed", 1, "start of the random numbers")
	checkpoint := flag.String("checkpoint", "", "file of the one that leads, to continue after a break")
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	cfg := nn.FitConfig{
		Epochs: *epochs, BatchSize: 64, LearningRate: 0.003, Schedule: nn.CosineDecay(*epochs),
		Workers: *workers, Rand: rand.New(rand.NewPCG(*seed, 2)), Progress: os.Stderr,
	}
	if *checkpoint != "" {
		cfg.Checkpoint = persist.Checkpoint(*checkpoint)
	}
	settings := cluster.Config{Secret: os.Getenv("CLUSTER_SECRET"), Power: *power, Compress: *compress}
	var team *cluster.Team
	var err error
	switch {
	case *lead != "":
		log.Printf("waiting for %d others", *size-1)
		team, err = cluster.Lead(ctx, *lead, *size, settings)
	case *join != "":
		team, err = cluster.Join(ctx, *join, settings)
	}
	if err != nil {
		log.Fatal(err)
	}
	if team != nil {
		log.Printf("connected, this is computer %d of 0 to %d", team.Rank(), team.Size()-1)
		cfg.Team = team
		if team.Rank() > 0 {
			cfg.Progress = io.Discard // one report is enough
		}
	}
	if err := train(ctx, cfg); err != nil {
		log.Fatal(err)
	}
	if team != nil {
		_ = team.Close()
	}
}

func train(ctx context.Context, cfg nn.FitConfig) error {
	set, err := synth.Digits(6000, 1) // the same on every computer
	if err != nil {
		return err
	}
	test, err := synth.Digits(1000, 2)
	if err != nil {
		return err
	}
	net, err := nn.New(nn.Config{Input: []int{1, 28, 28}, Layers: models.ResNet(10, 1, 16), Rand: cfg.Rand})
	if err != nil {
		return err
	}
	start := time.Now()
	if _, err := nn.Fit(ctx, net, set, nil, cfg); err != nil {
		return err
	}
	took := time.Since(start)
	e, err := nn.Evaluate(ctx, net, test)
	if err != nil {
		return err
	}
	fmt.Printf("%.1f %% of %d test images are right after %v\n", 100*e.Accuracy, e.Samples, took.Round(time.Millisecond))
	return nil
}
