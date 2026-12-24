// Command fourier filters a noisy signal with the fast Fourier transform. The signal holds two
// tones of 3 and 7 periods per second; random noise lies on top. First a fixed filter keeps
// only the frequencies up to 12. Then the program learns a filter: a gain for every
// frequency, trained by gradients that flow through RFFT and IRFFT. It finds the two tones
// by itself.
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

const (
	n     = 256 // values per second
	freqs = n/2 + 1
)

func main() {
	steps := flag.Int("steps", 300, "training steps of the learned filter")
	flag.Parse()
	if err := run(*steps); err != nil {
		log.Fatal(err)
	}
}

// signals returns batch noisy signals and the clean ones: two tones with random strength and
// shift.
func signals(rng *rand.Rand, batch int) (noisy, clean *tensor.Tensor, err error) {
	if noisy, err = tensor.New(batch, n); err != nil {
		return nil, nil, err
	}
	if clean, err = tensor.New(batch, n); err != nil {
		return nil, nil, err
	}
	for b := range batch {
		a3, a7 := 0.5+rng.Float64(), 0.5+rng.Float64()
		s3, s7 := rng.Float64()*2*math.Pi, rng.Float64()*2*math.Pi
		for i := range n {
			x := float64(i) / n
			v := a3*math.Sin(2*math.Pi*3*x+s3) + a7*math.Sin(2*math.Pi*7*x+s7)
			clean.Data()[b*n+i] = float32(v)
			noisy.Data()[b*n+i] = float32(v + rng.NormFloat64())
		}
	}
	return noisy, clean, nil
}

// distance returns the root of the mean squared difference.
func distance(a, b []float32) float64 {
	var s float64
	for i := range a {
		d := float64(a[i] - b[i])
		s += d * d
	}
	return math.Sqrt(s / float64(len(a)))
}

// filter multiplies every frequency of x by its gain.
func filter(t *grad.Tape, x, gains *grad.Var) *grad.Var {
	c := t.RFFT(x)
	return t.IRFFT(grad.Complex{Re: t.Mul(c.Re, gains), Im: t.Mul(c.Im, gains)}, n)
}

func run(steps int) error {
	rng := rand.New(rand.NewPCG(3, 7))
	noisy, clean, err := signals(rng, 1)
	if err != nil {
		return err
	}
	fmt.Printf("noise before filtering:       %.3f\n", distance(noisy.Data(), clean.Data()))

	// A fixed filter: frequencies up to 12 stay, the others go.
	keep, err := tensor.New(freqs)
	if err != nil {
		return err
	}
	for k := range 13 {
		keep.Data()[k] = 1
	}
	t := grad.NewTape(grad.NoGrad())
	fixed := filter(t, t.Const(noisy), t.Const(keep))
	fmt.Printf("after keeping 0 to 12:        %.3f\n", distance(fixed.Data(), clean.Data()))

	// A learned filter: a gain for every frequency, all 1 at first.
	start, err := tensor.New(freqs)
	if err != nil {
		return err
	}
	for k := range start.Data() {
		start.Data()[k] = 1
	}
	gains := grad.NewParam("gains", start)
	opt := nn.DefaultAdam()
	train := grad.NewTape()
	for step := range steps {
		x, y, err := signals(rng, 32)
		if err != nil {
			return err
		}
		gains.ZeroGrad()
		train.Reset()
		loss := train.MSE(filter(train, train.Const(x), train.Param(gains)), train.Const(y))
		if err := train.Backward(loss); err != nil {
			return err
		}
		opt.Step(0, gains.Value.Data(), gains.Grad.Data(), 0.02)
		if step%100 == 0 || step == steps-1 {
			fmt.Printf("step %3d: loss %.4f\n", step, loss.Item())
		}
	}
	t = grad.NewTape(grad.NoGrad())
	learned := filter(t, t.Const(noisy), t.Const(gains.Value))
	fmt.Printf("after the learned filter:     %.3f\n\n", distance(learned.Data(), clean.Data()))

	fmt.Println("learned gains of the frequencies 0 to 15:")
	for k := range 16 {
		g := gains.Value.Data()[k]
		fmt.Printf("  %2d  %5.2f  %s\n", k, g, strings.Repeat("█", max(0, int(math.Round(float64(g)*30)))))
	}
	return nil
}
