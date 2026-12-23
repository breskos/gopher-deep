// Command server trains a small network and answers predictions over HTTP.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"os/signal"

	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/serve"
)

func main() {
	address := flag.String("address", "localhost:8080", "where to listen")
	flag.Parse()
	// Ctrl-C ends the server after the open requests.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, *address); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, address string) error {
	rng := rand.New(rand.NewPCG(1, 2))
	set, err := synth.SpiralSet(300, 3, 1)
	if err != nil {
		return err
	}
	net, err := nn.New(nn.Config{
		Input:  []int{2},
		Layers: []nn.Layer{nn.Dense(32), nn.Tanh(), nn.Dense(32), nn.Tanh(), nn.Dense(3)},
		Labels: []string{"red", "green", "blue"},
		Rand:   rng,
	})
	if err != nil {
		return err
	}
	if _, err := nn.Fit(ctx, net, set, nil, nn.FitConfig{Epochs: 60, LearningRate: 0.01, Rand: rng}); err != nil {
		return err
	}

	drift, err := serve.NewDrift(set, 1000)
	if err != nil {
		return err
	}
	limits, err := serve.NewLimits(set, 0.5)
	if err != nil {
		return err
	}
	feedback, err := serve.NewFeedback(1000, nil) // a file instead of nil keeps the corrections
	if err != nil {
		return err
	}
	handler, err := serve.NewHandler(net, serve.Config{Version: "v1", Drift: drift, Limits: limits, Feedback: feedback})
	if err != nil {
		return err
	}
	defer handler.Close()
	fmt.Printf("Try:\n\n  curl -d '{\"input\": [0.5, 0.2]}' http://%s/predict\n  curl -d '{\"input\": [50, 20]}' http://%s/predict\n  curl http://%s/metrics\n\n", address, address, address)
	return serve.ListenAndServe(ctx, address, handler)
}
