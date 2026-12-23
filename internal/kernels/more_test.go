package kernels

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Large matrices are copied into blocks first, in every implementation.
func TestMatMulOfLargeMatrices(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 3))
	const m, k, n = 18, 260, 259
	if !worthPacking(m, k, n) {
		t.Fatal("too small for the test")
	}
	a, b := random32(rng, m*k), random32(rng, k*n)
	c := make([]float32, m*n)
	MatMul(c, a, b, m, k, n)
	a64, b64, c64 := make([]float64, m*k), make([]float64, k*n), make([]float64, m*n)
	for i, v := range a {
		a64[i] = float64(v)
	}
	for i, v := range b {
		b64[i] = float64(v)
	}
	MatMul(c64, a64, b64, m, k, n)
	for i := range m {
		for j := range n {
			var want float64
			for p := range k {
				want += a64[i*k+p] * b64[p*n+j]
			}
			if math.Abs(c64[i*n+j]-want) > 1e-10 || math.Abs(float64(c[i*n+j])-want) > 1e-3 {
				t.Fatalf("value %d,%d is %v and %v, want %v", i, j, c[i*n+j], c64[i*n+j], want)
			}
		}
	}
}

// The result must not depend on the number of goroutines.
func TestLinearInParallel(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 4))
	const m, in, out = 64, 130, 70
	x, w, b := random32(rng, m*in), random32(rng, in*out), random32(rng, out)
	one, four := make([]float32, m*out), make([]float32, m*out)
	Linear(1, one, x, w, b, m, in, out)
	Linear(4, four, x, w, b, m, in, out)
	if Workers(4).Serial(m, in*out) {
		t.Fatal("too small for the test")
	}
	if !slices.Equal(one, four) {
		t.Error("four goroutines give another result")
	}
}

// Windows of other sizes, with steps and a border, compared with the definition.
func TestMaxPoolSizes(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 5))
	for _, p := range []Pool{{N: 2, H: 7, W: 6, Size: 3, Stride: 2, Pad: 1}, {N: 1, H: 5, W: 5, Size: 3, Stride: 1}, {N: 2, H: 4, W: 6, Size: 2, Stride: 1, Pad: 1}} {
		x := random(rng, p.N*p.H*p.W)
		size := p.N * p.OutH() * p.OutW()
		y, from := make([]float64, size), make([]int32, size)
		MaxPool(p, y, x, from)
		for i := range y {
			n, oy, ox := i/(p.OutH()*p.OutW()), i/p.OutW()%p.OutH(), i%p.OutW()
			want := math.Inf(-1)
			for r := oy*p.Stride - p.Pad; r < oy*p.Stride-p.Pad+p.Size; r++ {
				for c := ox*p.Stride - p.Pad; c < ox*p.Stride-p.Pad+p.Size; c++ {
					if r >= 0 && r < p.H && c >= 0 && c < p.W {
						want = max(want, x[(n*p.H+r)*p.W+c])
					}
				}
			}
			if y[i] != want || x[from[i]] != want {
				t.Fatalf("%+v: window %d is %v, want %v", p, i, y[i], want)
			}
		}
		again := make([]float64, size)
		MaxPool(p, again, x, nil)
		if !slices.Equal(again, y) {
			t.Errorf("%+v: another result without the places", p)
		}
		check(t, "MaxPool", size, [][]float64{x}, func(y []float64) { MaxPool(p, y, x, nil) }, func(gy, _ []float64) [][]float64 {
			g := zeros(x)
			MaxPoolGrad(g, gy, from)
			return [][]float64{g}
		})
	}
}

// Ignored keys get no weight, and gradients stay right.
func TestAttentionIgnores(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 6))
	a := Attention{Steps: 3, Keys: 3, Size: 4, Heads: 2, Causal: true, Ignore: []bool{true, false, true}}
	q, k, v := random(rng, 12), random(rng, 12), random(rng, 12)
	w := make([]float64, a.Weights())
	forward := func(y []float64) {
		n, _ := a.Scratch()
		AttentionForward(a, y, q, k, v, w, make([]float64, n))
	}
	check(t, "Attention", 12, [][]float64{q, k, v}, forward, func(gy, _ []float64) [][]float64 {
		_, n := a.Scratch()
		gq, gk, gv := zeros(q), zeros(k), zeros(v)
		AttentionBackward(a, gq, gk, gv, gy, q, k, v, w, make([]float64, n))
		return [][]float64{gq, gk, gv}
	})
	y := make([]float64, 12)
	forward(y)
	// The first query sees only the ignored first key, the others only the second.
	if want := []float64{0, 0, 0, 0, 1, 0, 0, 1, 0}; !slices.Equal(w[:9], want) || !slices.Equal(y[:4], make([]float64, 4)) {
		t.Errorf("weights %v, result %v", w[:9], y)
	}
	// The gradient of the values alone.
	_, n := a.Scratch()
	gv := zeros(v)
	AttentionBackward(a, nil, nil, gv, y, q, k, v, w, make([]float64, n))
	if slices.Equal(gv, zeros(v)) {
		t.Error("no gradient for the values")
	}
}

func TestErfAndGELUFarFromZero(t *testing.T) {
	x := []float64{-6, -4.5, -1, -0.005, 0, 0.005, 0.7, 4.5, 6}
	for _, f := range []Func{Erf, GELU} {
		check(t, "Apply", len(x), [][]float64{x}, func(y []float64) { Apply(f, y, x) }, func(gy, y []float64) [][]float64 {
			g := zeros(x)
			ApplyGrad(f, g, gy, x, y)
			return [][]float64{g}
		})
	}
	y := make([]float64, len(x))
	Apply(Erf, y, x)
	if math.Abs(y[6]-0.6778011938) > 1e-9 {
		t.Errorf("erf(0.7) = %v", y[6])
	}
}

// nn uses these numbers to decide how many goroutines are worth it.
func TestWork(t *testing.T) {
	if w := (Attention{Steps: 3, Keys: 5, Size: 8, Heads: 2}).Work(); w != 240 {
		t.Errorf("attention: %d", w)
	}
	if ReLU.Work() >= GELU.Work() {
		t.Error("ReLU is not cheaper than GELU")
	}
}
