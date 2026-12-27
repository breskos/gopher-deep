package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

// naive computes a convolution directly from its definition.
func naive(c Conv, x, w, b []float64) []float64 {
	y := make([]float64, c.OutC*c.OutH()*c.OutW())
	for o := range c.OutC {
		for oy := range c.OutH() {
			for ox := range c.OutW() {
				s := b[o]
				for ch := range c.InC {
					for ky := range c.Size {
						for kx := range c.Size {
							py, px := oy*c.Stride-c.Pad+ky, ox*c.Stride-c.Pad+kx
							if py >= 0 && py < c.H && px >= 0 && px < c.W {
								s += x[(ch*c.H+py)*c.W+px] * w[((o*c.InC+ch)*c.Size+ky)*c.Size+kx]
							}
						}
					}
				}
				y[(o*c.OutH()+oy)*c.OutW()+ox] = s
			}
		}
	}
	return y
}

func TestConv2D(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 1))
	for _, c := range []Conv{
		{InC: 2, H: 5, W: 6, OutC: 3, Size: 3, Stride: 1, Pad: 1},
		{InC: 1, H: 7, W: 5, OutC: 2, Size: 3, Stride: 2, Pad: 0},
		{InC: 2, H: 4, W: 4, OutC: 2, Size: 1, Stride: 2, Pad: 0},
		{InC: 1, H: 3, W: 2, OutC: 2, Size: 2, Stride: 1, Pad: 3}, // some patches lie outside
		{InC: 3, H: 4, W: 5, OutC: 2, Size: 1, Stride: 1},         // computed without gathering pixels
		{InC: 1, H: 6, W: 5, OutC: 1, Size: 3, Stride: 1, Pad: 1}, // one channel, one filter
		{InC: 1, H: 3, W: 2, OutC: 1, Size: 2, Stride: 1, Pad: 3},
		{InC: 1, H: 5, W: 5, OutC: 1, Size: 3, Stride: 2, Pad: 1},
	} {
		x, w, b := random(rng, c.InC*c.H*c.W), random(rng, c.OutC*c.patch()), random(rng, c.OutC)
		want := naive(c, x, w, b)
		forward, back := c.Scratch()
		run := func(y []float64) { Conv2D(c, y, x, w, b, make([]float64, forward)) }
		y := make([]float64, len(want))
		run(y)
		for i := range y {
			if math.Abs(y[i]-want[i]) > 1e-12 {
				t.Fatalf("%+v: value %d is %g, want %g", c, i, y[i], want[i])
			}
		}
		check(t, "Conv2D", len(y), [][]float64{x, w, b}, run, func(gy, _ []float64) [][]float64 {
			gx, gw, gb := zeros(x), zeros(w), zeros(b)
			Conv2DGrad(c, gx, gw, gb, gy, x, w, make([]float64, back))
			return [][]float64{gx, gw, gb}
		})
	}
}

func TestPool(t *testing.T) {
	x := random(rand.New(rand.NewPCG(6, 2)), 2*5*7)
	p := Pool{N: 2, H: 5, W: 7, Size: 2, Stride: 2}
	size := 2 * p.OutH() * p.OutW()
	from := make([]int32, size)
	check(t, "MaxPool", size, [][]float64{x}, func(y []float64) { MaxPool(p, y, x, from) },
		func(gy, _ []float64) [][]float64 {
			g := zeros(x)
			MaxPoolGrad(g, gy, from)
			return [][]float64{g}
		})
	check(t, "AvgPool", size, [][]float64{x}, func(y []float64) { AvgPool(p, y, x) },
		func(gy, _ []float64) [][]float64 {
			g := zeros(x)
			AvgPoolGrad(p, g, gy)
			return [][]float64{g}
		})
	y := make([]float64, size)
	MaxPool(p, y, x, nil)
	if want := max(x[0], x[1], x[7], x[8]); y[0] != want {
		t.Errorf("maximum %g, want %g", y[0], want)
	}
	AvgPool(p, y, x)
	if want := (x[0] + x[1] + x[7] + x[8]) / 4; math.Abs(y[0]-want) > 1e-12 {
		t.Errorf("mean %g, want %g", y[0], want)
	}
}

func TestBatchNorm(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 3))
	const n, c, size = 3, 2, 4
	x, gain, shift := random(rng, n*c*size), random(rng, c), random(rng, c)
	for _, batch := range []bool{true, false} {
		mean, variance := []float64{0.3, -0.2}, []float64{1.5, 0.7}
		forward := func(y []float64) {
			if batch {
				Moments(mean, variance, x, n, c, size)
			}
			BatchNorm(y, x, mean, variance, gain, shift, n, c, size)
		}
		check(t, "BatchNorm", len(x), [][]float64{x, gain, shift}, forward, func(gy, _ []float64) [][]float64 {
			forward(make([]float64, len(x))) // restores the moments
			gx, gg, gs := zeros(x), zeros(gain), zeros(shift)
			BatchNormGrad(gx, gg, gs, gy, x, mean, variance, gain, n, c, size, n*size, batch, nil)
			return [][]float64{gx, gg, gs}
		})
	}
	y, one := make([]float64, len(x)), []float64{1, 1}
	mean, variance := make([]float64, c), make([]float64, c)
	Moments(mean, variance, x, n, c, size)
	BatchNorm(y, x, mean, variance, one, make([]float64, c), n, c, size)
	Moments(mean, variance, y, n, c, size)
	if math.Abs(mean[1]) > 1e-12 || math.Abs(variance[1]-1) > 1e-4 {
		t.Errorf("normalized values have mean %g and variance %g", mean[1], variance[1])
	}
}

// A filter for a single channel takes a shorter way, which must not change a bit,
// except with the vector kernels of package simd on amd64, which round sums of
// products once.
func TestConvOfOneChannel(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 5))
	c := Conv{InC: 1, H: 9, W: 21, OutC: 1, Size: 3, Stride: 1, Pad: 1}
	x, w := random32(rng, c.H*c.W), random32(rng, 9)
	forward, _ := c.Scratch()
	y, want, scratch := make([]float32, forward/9), make([]float32, forward/9), make([]float32, forward)
	Conv2D(c, y, x, w, nil, scratch)
	gather(c, scratch, x)
	MatMul(want, w, scratch, 1, 9, len(want))
	for i := range y {
		if y[i] != want[i] && (roundsLikeAxpy || math.Abs(float64(y[i]-want[i])) > 1e-6) {
			t.Fatalf("value %d is %v, want %v", i, y[i], want[i])
		}
	}
}

// The short way for windows of 2×2 chooses the same values, also among equal ones.
func TestMaxPool2(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 6))
	for _, p := range []Pool{{N: 2, H: 6, W: 8, Size: 2, Stride: 2}, {N: 3, H: 5, W: 7, Size: 2, Stride: 2}, {N: 1, H: 2, W: 2, Size: 2, Stride: 2}} {
		x := make([]float32, p.N*p.H*p.W)
		for i := range x {
			x[i] = float32(rng.IntN(4))
		}
		y, from := make([]float32, p.N*p.OutH()*p.OutW()), make([]int32, p.N*p.OutH()*p.OutW())
		MaxPool(p, y, x, from)
		i := 0
		for n := range p.N {
			for oy := range p.OutH() {
				for ox := range p.OutW() {
					o := (n*p.H+2*oy)*p.W + 2*ox
					best := o
					for _, j := range []int{o + 1, o + p.W, o + p.W + 1} {
						if x[j] > x[best] {
							best = j
						}
					}
					if y[i] != x[best] || int(from[i]) != best {
						t.Fatalf("%+v: window %d is %v from %d, want %v from %d", p, i, y[i], from[i], x[best], best)
					}
					i++
				}
			}
		}
	}
}

func TestReLUGrad(t *testing.T) {
	inf := float32(math.Inf(1))
	x := []float32{1, -1, 0, float32(math.Copysign(0, -1)), 1e-45, -1e-45, inf, -inf}
	want := []float32{1, 0, 0, 0, 1, 0, 1, 0}
	g, ones := make([]float32, len(x)), []float32{1, 1, 1, 1, 1, 1, 1, 1}
	ApplyGrad(ReLU, g, ones, x, x)
	for i := range x {
		if g[i] != want[i] {
			t.Errorf("gradient at %v is %v, want %v", x[i], g[i], want[i])
		}
	}
}
