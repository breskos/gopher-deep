package gpu_test

import (
	"context"
	"errors"
	"log"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/gpu"
	"github.com/breskos/gopher-deep/nn"
)

// Trains on the graphics card if there is one, and on the CPU otherwise.
func ExampleOpen() {
	train := func(net *nn.Network, set, val data.Dataset) error {
		var cfg nn.FitConfig
		card, err := gpu.Open()
		switch {
		case err == nil:
			defer card.Close()
			cfg.Device = card
		case errors.Is(err, gpu.ErrNoCard):
			log.Print("no graphics card, using the CPU")
		default:
			return err
		}
		_, err = nn.Fit(context.Background(), net, set, val, cfg)
		return err
	}
	_ = train
}
