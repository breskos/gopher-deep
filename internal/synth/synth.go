// Package synth generates synthetic data sets with known properties for
// quality tests and examples. The same seed gives the same data.
package synth

import (
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

// Rand returns the random source of a seed.
func Rand(seed uint64) *rand.Rand { return rand.New(rand.NewPCG(seed, seed^0x5eed)) }

// Spirals returns n points in the plane on interleaved spiral arms, one per
// class, with a little noise. No straight line separates the classes, so a
// network needs hidden layers.
func Spirals(n, classes int, seed uint64) (*tensor.Tensor, []int, error) {
	x, err := tensor.New(n, 2)
	if err != nil {
		return nil, nil, err
	}
	rng := Rand(seed)
	class := make([]int, n)
	for i := range class {
		class[i] = i % classes
		r := rng.Float64()
		angle := 2*math.Pi*float64(class[i])/float64(classes) + 1.25*2*math.Pi*r
		x.Data()[2*i] = float32(r*math.Cos(angle) + rng.NormFloat64()*0.015)
		x.Data()[2*i+1] = float32(r*math.Sin(angle) + rng.NormFloat64()*0.015)
	}
	return x, class, nil
}

// Friedman1 returns the Friedman #1 regression benchmark: ten inputs in
// [0, 1), of which only the first five matter, and a target with noise of
// deviation 1. The target is standardized roughly to mean 0 and deviation 1.
func Friedman1(n int, seed uint64) (x, y *tensor.Tensor, err error) {
	if x, err = tensor.New(n, 10); err != nil {
		return nil, nil, err
	}
	if y, err = tensor.New(n, 1); err != nil {
		return nil, nil, err
	}
	rng := Rand(seed)
	for i := range n {
		r := x.Data()[i*10 : (i+1)*10]
		for j := range r {
			r[j] = float32(rng.Float64())
		}
		f := func(j int) float64 { return float64(r[j]) }
		v := 10*math.Sin(math.Pi*f(0)*f(1)) + 20*(f(2)-0.5)*(f(2)-0.5) + 10*f(3) + 5*f(4) + rng.NormFloat64()
		y.Data()[i] = float32((v - 14.4) / 5)
	}
	return x, y, nil
}

// SpiralSet returns Spirals as a data set.
func SpiralSet(n, classes int, seed uint64) (data.Dataset, error) {
	x, c, err := Spirals(n, classes, seed)
	if err != nil {
		return nil, err
	}
	return data.Classification(x, c)
}
