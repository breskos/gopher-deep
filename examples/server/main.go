// Command server trains a small network and answers predictions over HTTP.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"net/http"
	"os"
	"os/signal"
	"time"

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
	handler, err := serve.NewHandler(net, serve.Config{Drift: drift})
	if err != nil {
		return err
	}
	defer handler.Close()
	server := &http.Server{Addr: address, Handler: handler, ReadTimeout: 10 * time.Second, WriteTimeout: 10 * time.Second}
	go func() {
		<-ctx.Done()
		wait, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = server.Shutdown(wait)
	}()
	fmt.Printf("Listening. Try:\n\n  curl -d '{\"input\": [0.5, 0.2]}' http://%s/predict\n  curl http://%s/metrics\n\n", address, address)
	if err := server.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}
