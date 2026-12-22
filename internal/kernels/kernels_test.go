package kernels

import (
	"math"
	"math/rand/v2"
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
		return Dot(y, weights)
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
		Linear(y, x, w, b, m, in, out)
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
			func(y []float64) { Linear(y, x, w, b, m, in, out) },
			func(gy, _ []float64) [][]float64 {
				gx, gw, gb := zeros(x), zeros(w), zeros(b)
				LinearGrad(gx, gw, gb, gy, x, w, m, in, out)
				return [][]float64{gx, gw, gb}
			})
	}
}

func TestMatMul(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 3))
	const m, k, n = 3, 5, 4
	a, b := random(rng, m*k), random(rng, k*n)
	y := make([]float64, m*n)
	MatMul(y, a, b, m, k, n)
	var want float64
	for p := range k {
		want += a[2*k+p] * b[p*n+1]
	}
	if math.Abs(y[2*n+1]-want) > 1e-12 {
		t.Errorf("y[2,1] = %g, want %g", y[2*n+1], want)
	}
	check(t, "MatMul", m*n, [][]float64{a, b},
		func(y []float64) { MatMul(y, a, b, m, k, n) },
		func(gy, _ []float64) [][]float64 {
			ga, gb := zeros(a), zeros(b)
			MatMulGrad(ga, gb, gy, a, b, m, k, n)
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
	for _, f := range []Func{ReLU, Sigmoid, Tanh, Exp, Log, Sqrt} {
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

func BenchmarkMatMulT(b *testing.B) {
	const n = 256
	x, y, z := make([]float32, n*n), make([]float32, n*n), make([]float32, n*n)
	for i := range x {
		x[i], y[i] = float32(i%7), float32(i%5)
	}
	for range b.N {
		MatMulT(z, x, y, n, n, n)
	}
	b.ReportMetric(2*n*n*n*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
}
