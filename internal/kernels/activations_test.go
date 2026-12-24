package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestActivations(t *testing.T) {
	softplus := func(v float64) float64 { return max(v, 0) + math.Log1p(math.Exp(-math.Abs(v))) }
	sigmoid := func(v float64) float64 { return 1 / (1 + math.Exp(-v)) }
	mish := func(v float64) float64 { return v * math.Tanh(softplus(v)) }
	mishSlope := func(v float64) float64 {
		s := 1 / math.Cosh(softplus(v))
		return math.Tanh(softplus(v)) + v*sigmoid(v)*s*s
	}
	hard := func(v float64) float64 { return v * min(max(v+3, 0), 6) / 6 }
	hardSlope := func(v float64) float64 {
		switch {
		case v <= -3:
			return 0
		case v >= 3:
			return 1
		}
		return (2*v + 3) / 6
	}
	for name, c := range map[string]struct {
		f           Func
		want, slope func(float64) float64
	}{"softplus": {Softplus, softplus, sigmoid}, "mish": {Mish, mish, mishSlope}, "hardswish": {HardSwish, hard, hardSlope}} {
		var x, one []float32
		for v := float32(-80); v < 80; v += 0.0371 {
			x, one = append(x, v), append(one, 1)
		}
		y, g := make([]float32, len(x)), make([]float32, len(x))
		Apply(c.f, y, x)
		ApplyGrad(c.f, g, one, x, y)
		for i, v := range x {
			if w := c.want(float64(v)); math.Abs(float64(y[i])-w) > 8e-7*math.Abs(w)+1e-37 {
				t.Fatalf("%s(%v) = %v, want %v", name, v, y[i], w)
			}
			if w := c.slope(float64(v)); math.Abs(float64(g[i])-w) > 1e-6*max(math.Abs(w), 0.1) {
				t.Fatalf("slope of %s at %v = %v, want %v", name, v, g[i], w)
			}
		}
		edges := []float32{float32(math.Inf(1)), 1e30, float32(math.NaN())}
		out := make([]float32, 3)
		if Apply(c.f, out, edges); !math.IsInf(float64(out[0]), 1) || out[1] != 1e30 || !math.IsNaN(float64(out[2])) {
			t.Errorf("%s of %v = %v", name, edges, out)
		}
	}
}

func TestPReLU(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 9))
	x, slope := random(rng, 24), []float64{0.2, -0.5, 1.5}
	check(t, "PReLU", len(x), [][]float64{x, slope}, func(y []float64) { PReLU(y, x, slope, 4) },
		func(gy, _ []float64) [][]float64 {
			gx, gs := zeros(x), zeros(slope)
			PReLUGrad(gx, nil, gy, x, slope, 4)
			PReLUGrad(nil, gs, gy, x, slope, 4)
			return [][]float64{gx, gs}
		})
}
