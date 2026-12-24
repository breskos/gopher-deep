package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestExp(t *testing.T) {
	var x []float32
	for v := float32(-110); v < 95; v += 0.0137 {
		x = append(x, v)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 20000 {
		x = append(x, float32(rng.NormFloat64()*0.01), float32(rng.NormFloat64()*5))
	}
	inf := float32(math.Inf(1))
	x = append(x, 0, inf, -inf, float32(math.NaN()), math.MaxFloat32, -math.MaxFloat32, 88.72, 88.73)
	y := make([]float32, len(x))
	check := func(name string, limit float64, want func(float64) float64) {
		t.Helper()
		worst := 0.0
		for i, v := range x {
			w := want(float64(v))
			if math.IsNaN(w) != math.IsNaN(float64(y[i])) {
				t.Fatalf("%s(%v) = %v, want %v", name, v, y[i], w)
			}
			if math.IsNaN(w) || float32(w) == y[i] {
				continue
			}
			const tiny = 1.2e-38 // smaller numbers have fewer digits
			if math.Abs(w) < tiny && math.Abs(float64(y[i])) < tiny {
				continue
			}
			d := math.Abs(float64(y[i])-w) / math.Abs(w)
			if worst = max(worst, d); !(d < limit) {
				t.Fatalf("%s(%v) = %v, want %v", name, v, y[i], w)
			}
		}
		t.Logf("%s: largest relative error %.1e", name, worst)
	}
	exps(y, x)
	check("exp", 2e-7, math.Exp)
	for i, v := range x {
		y[i] = exp32(v)
	}
	check("exp32", 2e-7, math.Exp)
	sigmoid := func(v float64) float64 { return 1 / (1 + math.Exp(-v)) }
	sigmoid32(y, x)
	check("sigmoid", 3e-7, sigmoid)
	tanh32(y, x)
	check("tanh", 3e-7, math.Tanh)
	erf32(y, x)
	check("erf", 2e-7, math.Erf)
	x = x[:len(x)-7] // without infinity and its like
	y = y[:len(x)]
	silu32(y, x)
	for i, v := range x {
		if d := math.Abs(float64(y[i]) - float64(v)*sigmoid(float64(v))); !(d <= 3e-7*math.Abs(float64(v))) {
			t.Fatalf("silu(%v) = %v", v, y[i])
		}
	}
	silu32(y[:2], []float32{-1e30, 1e30})
	if y[0] > 0 || y[0] < -1e-6 && y[0] != y[0] || y[1] != 1e30 {
		t.Errorf("silu of large numbers: %v", y[:2])
	}
}

// Neither the position of a value nor the number of values matters.
func TestExpPositions(t *testing.T) {
	x := make([]float32, 700)
	for i := range x {
		x[i] = float32(i%37)/3 - 6
	}
	for name, f := range map[string]func(y, x []float32){"exp": exps, "sigmoid": sigmoid32, "tanh": tanh32, "silu": silu32} {
		all := make([]float32, len(x))
		f(all, x)
		for _, part := range [][2]int{{0, 1}, {3, 18}, {5, 300}, {250, 700}, {699, 700}, {7, 7}} {
			y := make([]float32, part[1]-part[0]+1)
			y[len(y)-1] = 7
			f(y[:len(y)-1], x[part[0]:part[1]])
			for i, v := range y[:len(y)-1] {
				if v != all[part[0]+i] {
					t.Fatalf("%s: value %d of part %v is %v, want %v", name, i, part, v, all[part[0]+i])
				}
			}
			if y[len(y)-1] != 7 {
				t.Fatalf("%s writes beyond the end", name)
			}
		}
	}
}

func TestSoftmaxOfMasks(t *testing.T) {
	inf := float32(math.Inf(-1))
	y := make([]float32, 4)
	Softmax(y, []float32{1, inf, 1, -3.4e38}, 4)
	if y[0] != 0.5 || y[1] != 0 || y[2] != 0.5 || y[3] != 0 {
		t.Error(y)
	}
}

func BenchmarkFunctions(b *testing.B) {
	x, y := make([]float32, 4096), make([]float32, 4096)
	for i := range x {
		x[i] = float32(i%100)/10 - 5
	}
	for _, f := range []struct {
		name string
		f    Func
	}{{"exp", Exp}, {"sigmoid", Sigmoid}, {"tanh", Tanh}, {"silu", SiLU}, {"gelu", GELU}, {"erf", Erf}, {"softplus", Softplus}, {"mish", Mish}, {"hardswish", HardSwish}} {
		b.Run(f.name, func(b *testing.B) {
			for b.Loop() {
				Apply(f.f, y, x)
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*len(x)), "ns/value")
		})
	}
	b.Run("softmax", func(b *testing.B) {
		for b.Loop() {
			Softmax(y, x, 64)
		}
		b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*len(x)), "ns/value")
	})
}
