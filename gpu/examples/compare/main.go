// Command compare trains the same network on the processor and on the graphics
// card and tells which one is faster on this computer.
package main

import (
	"errors"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"slices"
	"time"

	"github.com/breskos/gopher-deep/gpu"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

const (
	classes = 10
	tokens  = 1000
)

// networks are the choices for the flag -network. Every call makes new layers,
// because a layer belongs to one network.
var networks = map[string]func() nn.Config{
	"dense": func() nn.Config {
		return nn.Config{Input: []int{784}, Layers: []nn.Layer{nn.Dense(1024), nn.ReLU(), nn.Dense(1024), nn.ReLU(), nn.Dense(classes)}}
	},
	"cnn":       func() nn.Config { return nn.Config{Input: []int{3, 32, 32}, Layers: models.CNN(classes)} },
	"resnet18":  func() nn.Config { return nn.Config{Input: []int{3, 224, 224}, Layers: models.ResNet18(classes)} },
	"mobilenet": func() nn.Config { return nn.Config{Input: []int{3, 224, 224}, Layers: models.MobileNet(classes)} },
	"transformer": func() nn.Config {
		return nn.Config{Input: []int{128}, Layers: models.LanguageModel(tokens, models.TransformerConfig{Width: 256, Heads: 8, Blocks: 4})}
	},
}

func main() {
	name := flag.String("network", "resnet18", "dense, cnn, resnet18, mobilenet or transformer")
	batch := flag.Int("batch", 16, "samples per training step")
	steps := flag.Int("steps", 10, "training steps to measure")
	flag.Parse()
	if err := run(*name, *batch, *steps); err != nil {
		log.Fatal(err)
	}
}

func run(name string, batch, steps int) error {
	network, ok := networks[name]
	if !ok || batch < 1 || steps < 1 {
		return fmt.Errorf("unknown network %q, or a batch or number of steps below 1", name)
	}
	cpu, err := train(network(), nil, batch, steps)
	if err != nil {
		return err
	}
	fmt.Printf("%-20s %8.1f samples per second\n", "processor", cpu)

	card, err := gpu.Open()
	if errors.Is(err, gpu.ErrNoCard) {
		fmt.Println(err)
		return nil
	}
	if err != nil {
		return err
	}
	defer card.Close()
	fast, err := train(network(), card, batch, steps)
	if err != nil {
		return err
	}
	fmt.Printf("%-20s %8.1f samples per second\n", card.Name(), fast)
	if fast > cpu {
		fmt.Printf("The card is %.1f times as fast.\n", fast/cpu)
	} else {
		fmt.Println("The card does not pay off here. Try a larger batch or network.")
	}
	return nil
}

// train returns the number of samples per second. The samples are noise, since
// only the time matters.
func train(cfg nn.Config, device grad.Device, batch, steps int) (float64, error) {
	cfg.Rand = rand.New(rand.NewPCG(1, 1))
	net, err := nn.New(cfg)
	if err != nil {
		return 0, err
	}
	trainer, err := nn.NewTrainer(net, nn.FitConfig{Device: device})
	if err != nil {
		return 0, err
	}
	x, err := tensor.New(slices.Concat([]int{batch}, cfg.Input)...)
	if err != nil {
		return 0, err
	}
	for i := range x.Data() {
		x.Data()[i] = float32(cfg.Rand.IntN(tokens))
		if len(cfg.Input) == 3 {
			x.Data()[i] /= tokens
		}
	}
	var start time.Time
	for step := range steps + 1 {
		if step == 1 { // the first step prepares memory and shaders
			start = time.Now()
		}
		_, err := trainer.Step(func(t *grad.Tape) *grad.Var {
			y := trainer.Forward(t, t.Const(x))
			rows := batch
			if len(y.Shape()) == 3 { // an answer for every token
				rows *= y.Dim(1)
			}
			return t.CrossEntropy(y, make([]int, rows))
		})
		if err != nil {
			return 0, err
		}
	}
	return float64(batch*steps) / time.Since(start).Seconds(), nil
}
