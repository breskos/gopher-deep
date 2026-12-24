package kernels

import (
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"

	"github.com/breskos/gopher-deep/internal/gradcheck"
)

const tolerance = 1e-6

func random(rng *rand.Rand, n int) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = rng.NormFloat64()
	}
	return x
}

// check verifies the gradients of a kernel. forward fills y, backward receives
// the gradient of a weighted sum of y and returns the gradients of inputs.
func check(t *testing.T, name string, size int, inputs [][]float64, forward func(y []float64), backward func(gy, y []float64) [][]float64) {
	t.Helper()
	weights := random(rand.New(rand.NewPCG(7, 7)), size)
	loss := func() float64 {
		y := make([]float64, size)
		forward(y)
		return dot(y, weights)
	}
	y := make([]float64, size)
	forward(y)
	for i, g := range backward(weights, y) {
		if err := gradcheck.Check(loss, inputs[i], g); err > tolerance {
			t.Errorf("%s: gradient of input %d is off by %g", name, i, err)
		}
	}
}

func zeros(x []float64) []float64 { return make([]float64, len(x)) }

func TestLinear(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	for _, m := range []int{1, 4} {
		const in, out = 19, 5
		x, w, b := random(rng, m*in), random(rng, out*in), random(rng, out)
		y := make([]float64, m*out)
		Linear(1, y, x, w, b, m, in, out)
		for i := range m {
			for j := range out {
				want := b[j]
				for k := range in {
					want += x[i*in+k] * w[j*in+k]
				}
				if math.Abs(y[i*out+j]-want) > 1e-12 {
					t.Fatalf("y[%d,%d] = %g, want %g", i, j, y[i*out+j], want)
				}
			}
		}
		check(t, "Linear", m*out, [][]float64{x, w, b},
			func(y []float64) { Linear(1, y, x, w, b, m, in, out) },
			func(gy, _ []float64) [][]float64 {
				gx, gw, gb := zeros(x), zeros(w), zeros(b)
				LinearGrad(1, gx, gw, gb, gy, x, w, make([]float64, m*out), m, in, out)
				return [][]float64{gx, gw, gb}
			})
	}
}

func TestProduct(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 3))
	const m, k, n = 3, 5, 4
	a, b := random(rng, m*k), random(rng, k*n)
	y := make([]float64, m*n)
	Product(1, y, a, b, m, k, n)
	var want float64
	for p := range k {
		want += a[2*k+p] * b[p*n+1]
	}
	if math.Abs(y[2*n+1]-want) > 1e-12 {
		t.Errorf("y[2,1] = %g, want %g", y[2*n+1], want)
	}
	check(t, "Product", m*n, [][]float64{a, b},
		func(y []float64) { Product(1, y, a, b, m, k, n) },
		func(gy, _ []float64) [][]float64 {
			ga, gb := zeros(a), zeros(b)
			ProductGrad(1, ga, gb, gy, a, b, make([]float64, m*k), m, k, n)
			return [][]float64{ga, gb}
		})
}

func TestTranspose(t *testing.T) {
	const m, n = 37, 21
	a := random(rand.New(rand.NewPCG(1, 2)), m*n)
	b, c := zeros(a), zeros(a)
	Transpose(b, a, m, n)
	Transpose(c, b, n, m)
	for i := range a {
		if a[i] != c[i] || b[(i%n)*m+i/n] != a[i] {
			t.Fatalf("value %d is wrong", i)
		}
	}
}

func TestBinary(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 1))
	for _, nb := range []int{12, 4, 1} {
		a, b := random(rng, 12), random(rng, nb)
		for i := range b {
			b[i] += math.Copysign(1, b[i]) // keep divisors away from zero
		}
		both := func(back func(ga, gb, gy, y []float64)) func(gy, y []float64) [][]float64 {
			return func(gy, y []float64) [][]float64 {
				ga, gb := zeros(a), zeros(b)
				back(ga, gb, gy, y)
				return [][]float64{ga, gb}
			}
		}
		in := [][]float64{a, b}
		check(t, "Add", 12, in, func(y []float64) { Add(y, a, b) },
			both(func(ga, gb, gy, _ []float64) { AddGrad(ga, gb, gy, 1) }))
		check(t, "Sub", 12, in, func(y []float64) { Sub(y, a, b) },
			both(func(ga, gb, gy, _ []float64) { AddGrad(ga, gb, gy, -1) }))
		check(t, "Mul", 12, in, func(y []float64) { Mul(y, a, b) },
			both(func(ga, gb, gy, _ []float64) { MulGrad(ga, gb, gy, a, b) }))
		check(t, "Div", 12, in, func(y []float64) { Div(y, a, b) },
			both(func(ga, gb, gy, y []float64) { DivGrad(ga, gb, gy, y, b) }))
	}
}

func TestApply(t *testing.T) {
	x := random(rand.New(rand.NewPCG(3, 1)), 20)
	pos := make([]float64, len(x))
	for i, v := range x {
		pos[i] = math.Abs(v) + 0.1
	}
	for _, f := range []Func{ReLU, Sigmoid, Tanh, Exp, Log, Sqrt, GELU, SiLU, Abs, Softplus, Mish, HardSwish} {
		in := x
		if f == Log || f == Sqrt {
			in = pos
		}
		check(t, "Apply", len(in), [][]float64{in}, func(y []float64) { Apply(f, y, in) },
			func(gy, y []float64) [][]float64 {
				g := zeros(in)
				ApplyGrad(f, g, gy, in, y)
				return [][]float64{g}
			})
	}
}

func TestSoftmax(t *testing.T) {
	x := random(rand.New(rand.NewPCG(4, 1)), 12)
	grad := func(back func(gx, gy, y []float64, n int)) func(gy, y []float64) [][]float64 {
		return func(gy, y []float64) [][]float64 {
			g := zeros(x)
			back(g, gy, y, 4)
			return [][]float64{g}
		}
	}
	check(t, "Softmax", 12, [][]float64{x}, func(y []float64) { Softmax(y, x, 4) }, grad(SoftmaxGrad[float64]))
	check(t, "LogSoftmax", 12, [][]float64{x}, func(y []float64) { LogSoftmax(y, x, 4) }, grad(LogSoftmaxGrad[float64]))

	y := make([]float32, 3)
	Softmax(y, []float32{1e30, -1e30, 1e30}, 3)
	if y[0] != 0.5 || y[1] != 0 || y[2] != 0.5 {
		t.Errorf("huge values: %v", y)
	}
}

func TestLosses(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 1))
	x, want := random(rng, 12), random(rng, 12)
	classes := []int{2, -1, 0}
	g := zeros(x)
	CrossEntropyGrad(g, 1, x, classes, 4)
	if err := gradcheck.Check(func() float64 { return CrossEntropy(x, classes, 4) }, x, g); err > tolerance {
		t.Errorf("CrossEntropy: off by %g", err)
	}
	if l := CrossEntropy(make([]float64, 4), []int{1}, 4); math.Abs(l-math.Log(4)) > 1e-12 {
		t.Errorf("CrossEntropy of equal values: %g, want log 4", l)
	}
	if l := CrossEntropy(x[:4], []int{-1}, 4); l != 0 {
		t.Errorf("all rows ignored: %g", l)
	}
	gx, gw := zeros(x), zeros(x)
	MSEGrad(gx, gw, 1, x, want)
	mse := func() float64 { return MSE(x, want) }
	if err := max(gradcheck.Check(mse, x, gx), gradcheck.Check(mse, want, gw)); err > tolerance {
		t.Errorf("MSE: off by %g", err)
	}
}

// The bits of a result must not depend on how many rows are computed together,
// or parallel training would not be reproducible.
func TestProductsAreIndependentOfRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 1))
	for _, k := range []int{1, 3, 8, 9, 37} {
		const m, n = 7, 23
		a, b := make([]float32, m*k), make([]float32, n*k)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
		}
		for i := range b {
			b[i] = float32(rng.NormFloat64())
		}
		all := make([]float32, m*n)
		MatMulT(all, a, b, m, n, k)
		bT, plain := make([]float32, n*k), make([]float32, m*n)
		Transpose(bT, b, n, k)
		MatMul(plain, a, bT, m, k, n)
		for i := range m {
			one, two := make([]float32, n), make([]float32, n)
			MatMulT(one, a[i*k:(i+1)*k], b, 1, n, k)
			MatMul(two, a[i*k:(i+1)*k], bT, 1, k, n)
			for j := range n {
				var want float64
				for p := range k {
					want += float64(a[i*k+p]) * float64(b[j*k+p])
				}
				if one[j] != all[i*n+j] || math.Abs(float64(one[j])-want) > 1e-5 {
					t.Fatalf("MatMulT, k=%d, value %d,%d: alone %v, together %v, exact %v", k, i, j, one[j], all[i*n+j], want)
				}
				if two[j] != plain[i*n+j] || math.Abs(float64(two[j])-want) > 1e-5 {
					t.Fatalf("MatMul, k=%d, value %d,%d: alone %v, together %v, exact %v", k, i, j, two[j], plain[i*n+j], want)
				}
			}
		}
	}
}

func TestWorkers(t *testing.T) {
	for _, w := range []Workers{0, 1, 3, 100} {
		for _, n := range []int{0, 1, 7, 1000} {
			var done [1000]atomic.Int32
			w.Do(n, minWork, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					done[i].Add(1)
				}
			})
			w.Each(n, func(worker, i int) {
				if worker < 0 || worker >= max(int(w), 1) {
					t.Errorf("worker %d of %d", worker, w)
				}
				done[i].Add(1)
			})
			for i := range done {
				if got := done[i].Load(); i < n && got != 2 || i >= n && got != 0 {
					t.Fatalf("%d workers, %d items: item %d was visited %d times", w, n, i, got)
				}
			}
		}
	}
}

func BenchmarkMatMul(b *testing.B) {
	for _, k := range []int{8, 72, 256} {
		for name, f := range map[string]func(c, a, b []float32, k int){
			"MatMulT": func(c, a, b []float32, k int) { MatMulT(c, a, b, 256, 256, k) },
			"MatMul":  func(c, a, b []float32, k int) { MatMul(c, a, b, 256, k, 256) },
		} {
			b.Run(name+strconv.Itoa(k), func(b *testing.B) {
				const n = 256
				x, y, z := make([]float32, n*k), make([]float32, n*k), make([]float32, n*n)
				for i := range x {
					x[i], y[i] = float32(i%7), float32(i%5)
				}
				b.ResetTimer()
				for range b.N {
					f(z, x, y, k)
				}
				b.ReportMetric(2*n*n*float64(k)*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
			})
		}
	}
}

func TestTargetLosses(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 1))
	x, want := random(rng, 12), random(rng, 12)
	for i := range want {
		want[i] = math.Abs(want[i]) / 4
	}
	clear(want[4:8]) // a row without weight
	in := [][]float64{x}
	one := func(f func(gx []float64, g float64)) func(gy, _ []float64) [][]float64 {
		return func(gy, _ []float64) [][]float64 {
			g := zeros(x)
			f(g, gy[0])
			return [][]float64{g}
		}
	}
	check(t, "SoftCrossEntropy", 1, in, func(y []float64) { y[0] = SoftCrossEntropy(x, want, 4) },
		one(func(gx []float64, g float64) { SoftCrossEntropyGrad(gx, g, x, want, 4) }))
	check(t, "BinaryCrossEntropy", 1, in, func(y []float64) { y[0] = BinaryCrossEntropy(x, want) },
		one(func(gx []float64, g float64) { BinaryCrossEntropyGrad(gx, g, x, want) }))
	check(t, "Huber", 1, in, func(y []float64) { y[0] = Huber(x, want, 0.7) },
		one(func(gx []float64, g float64) { HuberGrad(gx, g, x, want, 0.7) }))
	check(t, "LeakyReLU", 12, in, func(y []float64) { LeakyReLU(y, x, 0.1) },
		func(gy, _ []float64) [][]float64 {
			g := zeros(x)
			LeakyReLUGrad(g, gy, x, 0.1)
			return [][]float64{g}
		})
	if got := BinaryCrossEntropy([]float64{800, -800}, []float64{1, 0}); got != 0 {
		t.Errorf("sure and right answers cost %g", got)
	}
}

// ways adds up the probability of all paths that spell the labels.
func ways(p []float64, labels []int, n int) float64 {
	steps := len(p) / n
	var sum float64
	path := make([]int, steps)
	for {
		var got []int
		likely, last := 1.0, 0
		for t, c := range path {
			likely *= p[t*n+c]
			if c != 0 && c != last {
				got = append(got, c)
			}
			last = c
		}
		if slices.Equal(got, labels) {
			sum += likely
		}
		t := 0
		for ; t < steps; t++ {
			if path[t]++; path[t] < n {
				break
			}
			path[t] = 0
		}
		if t == steps {
			return sum
		}
	}
}

func TestCTC(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 1))
	for _, labels := range [][]int{{1, 2}, {1, 1}, {2}, {2, 1, 2}, {}, {1, 2, 1, 2, 1}} {
		x := random(rng, 5*3)
		p := zeros(x)
		Softmax(p, x, 3)
		g := zeros(x)
		got := CTC(g, x, labels, 3)
		if want := -math.Log(ways(p, labels, 3)); math.Abs(got-want) > 1e-9 {
			t.Errorf("%v: %v, want %v", labels, got, want)
		}
		if err := gradcheck.Check(func() float64 { return CTC(nil, x, labels, 3) }, x, g); err > tolerance {
			t.Errorf("%v: gradient off by %g", labels, err)
		}
	}
	if l := CTC(nil, random(rng, 6), []int{1, 1}, 3); !math.IsInf(l, 1) {
		t.Errorf("two steps cannot spell a label twice: %v", l)
	}
	if l := CTC[float64](nil, nil, nil, 3); !math.IsInf(l, 1) {
		t.Errorf("no steps: %v", l)
	}
	// Extreme values must stay finite.
	x := make([]float64, 300*3)
	for i := range x {
		x[i] = 80 * float64(i%3)
	}
	g := zeros(x)
	if l := CTC(g, x, []int{1, 2, 1, 1}, 3); math.IsInf(l, 0) || math.IsNaN(l) || slices.ContainsFunc(g, math.IsNaN) {
		t.Errorf("extreme values: %v", l)
	}
}

func TestPinball(t *testing.T) {
	rng := rand.New(rand.NewPCG(10, 1))
	x, want := random(rng, 12), random(rng, 4)
	levels := []float64{0.1, 0.5, 0.8}
	g := zeros(x)
	PinballGrad(g, 1, x, want, levels)
	if err := gradcheck.Check(func() float64 { return Pinball(x, want, levels) }, x, g); err > tolerance {
		t.Errorf("gradient off by %g", err)
	}
}
