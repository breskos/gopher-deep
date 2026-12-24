// Command equation trains a network to solve a differential equation: it learns u(x) with
// u”(x) = -π² sin(πx) between 0 and 1, and u(0) = u(1) = 0. The loss contains the second
// derivative of the network by its input, which grad.Tape.Grad computes. The solution is
// sin(πx); the program compares the network with it.
package main

import (
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func main() {
	steps := flag.Int("steps", 3000, "training steps")
	flag.Parse()
	if err := run(*steps); err != nil {
		log.Fatal(err)
	}
}

func run(steps int) error {
	rng := rand.New(rand.NewPCG(1, 2))
	net, err := nn.New(nn.Config{
		Input:  []int{1},
		Layers: []nn.Layer{nn.Dense(32), nn.Tanh(), nn.Dense(32), nn.Tanh(), nn.Dense(1)},
		Rand:   rng,
	})
	if err != nil {
		return err
	}
	const points = 64
	opt := nn.DefaultAdam()
	t := grad.NewTape()
	x, err := tensor.New(points+2, 1)
	if err != nil {
		return err
	}
	for step := range steps {
		// Random points inside, and the two ends.
		for i := range points {
			x.Data()[i] = rng.Float32()
		}
		x.Data()[points], x.Data()[points+1] = 0, 1
		for _, p := range net.Params() {
			p.ZeroGrad()
		}
		t.Reset()
		xv := t.Const(x)
		t.Track(xv) // Grad derives by it
		u := net.Forward(t, xv)
		// The samples do not influence each other, so the derivative of the sum is the
		// derivative of every u by its own x.
		du := t.Grad(t.Sum(u), xv)[0]
		ddu := t.Grad(t.Sum(du), xv)[0]
		want, err := tensor.New(points, 1)
		if err != nil {
			return err
		}
		for i := range points {
			want.Data()[i] = float32(-math.Pi * math.Pi * math.Sin(math.Pi*float64(x.Data()[i])))
		}
		inside := t.MSE(t.Slice(ddu, 0, 0, points), t.Const(want))
		ends := t.Mean(t.Mul(t.Slice(u, 0, points, points+2), t.Slice(u, 0, points, points+2)))
		loss := t.Add(t.Scale(inside, 1/(math.Pi*math.Pi*math.Pi*math.Pi)), t.Scale(ends, 10))
		if err := t.Backward(loss); err != nil {
			return err
		}
		lr := 0.005
		if step > steps*2/3 {
			lr = 0.001
		}
		for i, p := range net.Params() {
			opt.Step(i, p.Value.Data(), p.Grad.Data(), lr)
		}
		if step%500 == 0 || step == steps-1 {
			fmt.Printf("step %4d: loss %.6f\n", step, loss.Item())
		}
	}

	// Compare with sin(πx).
	fmt.Println("\n    x   network    sin(πx)")
	worst := 0.0
	for i := range 11 {
		v := float32(i) / 10
		in, err := tensor.FromSlice([]float32{v}, 1)
		if err != nil {
			return err
		}
		got, err := net.Predict(in)
		if err != nil {
			return err
		}
		want := math.Sin(math.Pi * float64(v))
		worst = max(worst, math.Abs(float64(got[0])-want))
		fmt.Printf("  %.1f   %7.4f    %7.4f  %s\n", v, got[0], want, strings.Repeat("█", max(0, int(math.Round(float64(got[0])*30)))))
	}
	fmt.Printf("\nlargest difference: %.4f\n", worst)
	return nil
}
