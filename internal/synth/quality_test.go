package synth

import (
	"context"
	"math"
	"sync"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/nn"
)

func quality(t *testing.T) {
	t.Helper()
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
}

func must[T any](t *testing.T) func(T, error) T {
	return func(v T, err error) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
}

func TestSpirals(t *testing.T) {
	quality(t)
	set := must[data.Dataset](t)
	train, val, test := set(SpiralSet(3000, 3, 1)), set(SpiralSet(300, 3, 2)), set(SpiralSet(1500, 3, 3))
	n := must[*nn.Network](t)(nn.New(nn.Config{
		Input:  []int{2},
		Layers: []nn.Layer{nn.Dense(64), nn.ReLU(), nn.Dense(64), nn.ReLU(), nn.Dense(3)},
		Labels: []string{"a", "b", "c"},
		Rand:   Rand(1),
	}))
	h := must[*nn.History](t)(nn.Fit(context.Background(), n, train, val, nn.FitConfig{Epochs: 100, LearningRate: 0.005, Patience: 20, Rand: Rand(2)}))
	e := must[nn.Evaluation](t)(nn.Evaluate(context.Background(), n, test))
	t.Logf("test accuracy %.4f after %d epochs", e.Accuracy, len(h.Epochs))
	if e.Accuracy < 0.98 {
		t.Errorf("test accuracy %.4f, want at least 0.98", e.Accuracy)
	}
}

func TestFriedman1(t *testing.T) {
	quality(t)
	load := func(n int, seed uint64) (data.Dataset, []float32) {
		x, y, err := Friedman1(n, seed)
		if err != nil {
			t.Fatal(err)
		}
		return must[data.Dataset](t)(data.Regression(x, y)), y.Data()
	}
	train, _ := load(3000, 1)
	val, _ := load(500, 2)
	test, y := load(2000, 3)
	n := must[*nn.Network](t)(nn.New(nn.Config{
		Input:  []int{10},
		Layers: []nn.Layer{nn.Dense(64), nn.ReLU(), nn.Dense(32), nn.ReLU(), nn.Dense(1)},
		Rand:   Rand(1),
	}))
	must[*nn.History](t)(nn.Fit(context.Background(), n, train, val, nn.FitConfig{Epochs: 100, LearningRate: 0.003, WeightDecay: 1e-3, Patience: 10, Rand: Rand(2)}))
	e := must[nn.Evaluation](t)(nn.Evaluate(context.Background(), n, test))
	mean := kernels.Sum(y) / float64(len(y))
	var variance float64
	for _, v := range y {
		variance += (float64(v) - mean) * (float64(v) - mean)
	}
	r2 := 1 - e.Loss*float64(len(y))/variance
	t.Logf("R² %.4f", r2)
	if r2 < 0.9 { // the noise limits R² to about 0.96
		t.Errorf("R² %.4f, want at least 0.9", r2)
	}
}

// spiralAccuracy trains a small network on the spirals with the kernels of
// the library in the given precision and returns the test accuracy.
func spiralAccuracy[T kernels.Float](x, tx []float32, c, tc []int, seed uint64) float64 {
	const hidden, classes, batch, epochs = 32, 3, 30, 60
	rng := Rand(seed)
	sizes := []int{2, hidden, hidden, classes}
	type param struct{ w, g, m, v []T }
	var params []*param
	for l := 1; l < len(sizes); l++ {
		in, out := sizes[l-1], sizes[l]
		for _, n := range []int{in * out, out} {
			p := &param{make([]T, n), make([]T, n), make([]T, n), make([]T, n)}
			if n == in*out {
				limit := math.Sqrt(6 / float64(in+out))
				for i := range p.w {
					p.w[i] = T((2*rng.Float64() - 1) * limit)
				}
			}
			params = append(params, p)
		}
	}
	// forward returns the inputs of every layer and the final output.
	forward := func(in []T, n int) [][]T {
		acts := [][]T{in}
		for l := 1; l < len(sizes); l++ {
			y := make([]T, n*sizes[l])
			kernels.Linear(1, y, in, params[2*l-2].w, params[2*l-1].w, n, sizes[l-1], sizes[l])
			if l < len(sizes)-1 {
				kernels.Apply(kernels.ReLU, y, y)
			}
			acts, in = append(acts, y), y
		}
		return acts
	}
	points := func(x []float32, idx []int) []T {
		b := make([]T, 0, 2*len(idx))
		for _, i := range idx {
			b = append(b, T(x[2*i]), T(x[2*i+1]))
		}
		return b
	}
	step := 0
	for range epochs {
		order := rng.Perm(len(c))
		for o := 0; o+batch <= len(order); o += batch {
			idx := order[o : o+batch]
			target := make([]int, batch)
			for k, i := range idx {
				target[k] = c[i]
			}
			acts := forward(points(x, idx), batch)
			top := len(sizes) - 1
			g := make([]T, batch*classes)
			kernels.CrossEntropyGrad(g, 1, acts[top], target, classes)
			for l := top; l > 0; l-- {
				if l < top {
					d := make([]T, len(g))
					kernels.ApplyGrad(kernels.ReLU, d, g, acts[l], acts[l])
					g = d
				}
				gx := make([]T, len(acts[l-1]))
				kernels.LinearGrad(1, gx, params[2*l-2].g, params[2*l-1].g, g, acts[l-1], params[2*l-2].w, make([]T, batch*sizes[l]), batch, sizes[l-1], sizes[l])
				g = gx
			}
			step++
			c1, c2 := 1-math.Pow(0.9, float64(step)), 1-math.Pow(0.999, float64(step))
			for _, p := range params {
				for i, g := range p.g {
					p.m[i] = 0.9*p.m[i] + 0.1*g
					p.v[i] = 0.999*p.v[i] + 0.001*g*g
					p.w[i] -= T(0.01 * float64(p.m[i]) / c1 / (math.Sqrt(float64(p.v[i])/c2) + 1e-8))
				}
				clear(p.g)
			}
		}
	}
	all := make([]int, len(tc))
	for i := range all {
		all[i] = i
	}
	acts := forward(points(tx, all), len(all))
	out, right := acts[len(acts)-1], 0
	for i, want := range tc {
		best := 0
		for k := range classes {
			if out[i*classes+k] > out[i*classes+best] {
				best = k
			}
		}
		if best == want {
			right++
		}
	}
	return float64(right) / float64(len(tc))
}

// The library computes in float32. This test shows that float64 would not give
// better networks: the same small network is trained in both precisions.
func TestFloat32IsPreciseEnough(t *testing.T) {
	quality(t)
	x, c, err := Spirals(900, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	tx, tc, err := Spirals(6000, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	const seeds = 5
	var a32, a64 [seeds]float64
	var wg sync.WaitGroup
	for s := range seeds {
		wg.Add(2)
		go func() { defer wg.Done(); a32[s] = spiralAccuracy[float32](x.Data(), tx.Data(), c, tc, uint64(s)) }()
		go func() { defer wg.Done(); a64[s] = spiralAccuracy[float64](x.Data(), tx.Data(), c, tc, uint64(s)) }()
	}
	wg.Wait()
	m32, m64 := kernels.Sum(a32[:])/seeds, kernels.Sum(a64[:])/seeds
	t.Logf("mean accuracy: float32 %.4f %.4f, float64 %.4f %.4f", m32, a32, m64, a64)
	if math.Abs(m32-m64) > 0.005 || m32 < 0.95 {
		t.Errorf("mean accuracy: float32 %.4f, float64 %.4f", m32, m64)
	}
}
