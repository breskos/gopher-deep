// Command custom-layer shows how to write a layer of your own: a gated block
// that learns which of its values to let through.
package main

import (
	"context"
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// gated computes scale · value(x) · sigmoid(gate(x)). It combines two existing
// layers with a parameter of its own.
type gated struct {
	size        int
	value, gate nn.Layer
	scale       *grad.Param
}

// Build creates the inner layers and parameters.
func (g *gated) Build(b *nn.Builder, in []int) ([]int, error) {
	if g.scale != nil {
		return nil, nn.ErrBuilt
	}
	g.value, g.gate = nn.Dense(g.size), nn.Dense(g.size)
	if _, err := b.Build("value", g.value, in); err != nil {
		return nil, err
	}
	g.scale = b.Constant("scale", 1, g.size)
	return b.Build("gate", g.gate, in)
}

// Forward needs no error checks: the tape keeps the first error. Gradients
// are computed automatically.
func (g *gated) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	y := t.Mul(g.value.Forward(t, x), t.Sigmoid(g.gate.Forward(t, x)))
	return t.Mul(y, t.Param(g.scale))
}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	// The target is a product of two inputs, chosen by the sign of a third.
	rng := rand.New(rand.NewPCG(1, 1))
	var inputs, targets [][]float64
	for range 2000 {
		a, b, c := rng.Float64()*2-1, rng.Float64()*2-1, rng.Float64()*2-1
		y := a * b
		if c < 0 {
			y = a
		}
		inputs, targets = append(inputs, []float64{a, b, c}), append(targets, []float64{y})
	}
	x, err := tensor.FromRows(inputs)
	if err != nil {
		return err
	}
	y, err := tensor.FromRows(targets)
	if err != nil {
		return err
	}
	all, err := data.Regression(x, y)
	if err != nil {
		return err
	}
	train, test, err := data.Split(all, 0.2, rng)
	if err != nil {
		return err
	}

	net, err := nn.New(nn.Config{
		Input:  []int{3},
		Layers: []nn.Layer{&gated{size: 32}, &gated{size: 32}, nn.Dense(1)},
		Rand:   rng,
	})
	if err != nil {
		return err
	}
	for _, p := range net.Params() {
		fmt.Printf("%-16s %v\n", p.Name, p.Value.Shape())
	}
	if _, err := nn.Fit(context.Background(), net, train, nil, nn.FitConfig{LearningRate: 0.005, Epochs: 60, Rand: rng}); err != nil {
		return err
	}
	e, err := nn.Evaluate(context.Background(), net, test)
	if err != nil {
		return err
	}
	fmt.Printf("mean squared error on %d test samples: %.5f\n", e.Samples, e.Loss)
	return nil
}
