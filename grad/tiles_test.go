package grad

import (
	"math"
	"math/rand/v2"
	"testing"
)

// Long attention is computed in tiles; with a watcher, which needs the weights, it is not.
// Both give the same results and gradients.
func TestTiledAttention(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 8))
	q, k, v := param(t, rng, 2, 140, 16), param(t, rng, 2, 140, 8), param(t, rng, 2, 140, 8)
	ignore := make([]bool, 2*140)
	ignore[5] = true
	cfg := AttentionConfig{Heads: 4, KeyHeads: 2, Causal: true, Ignore: ignore}
	run := func(opts ...Option) (y []float32, grads [][]float32) {
		for _, p := range []*Param{q, k, v} {
			p.ZeroGrad()
		}
		tp := NewTape(opts...)
		out := tp.AttentionWith(tp.Param(q), tp.Param(k), tp.Param(v), cfg)
		loss := tp.Sum(tp.Mul(out, out))
		if err := tp.Backward(loss); err != nil {
			t.Fatal(err)
		}
		for _, p := range []*Param{q, k, v} {
			grads = append(grads, append([]float32(nil), p.Grad.Data()...))
		}
		return append([]float32(nil), out.Data()...), grads
	}
	y, g := run()
	wy, wg := run(WatchAttention(func(AttentionWeights) {}))
	near := func(name string, a, b []float32) {
		t.Helper()
		for i := range a {
			if math.Abs(float64(a[i]-b[i])) > 1e-4*max(1, math.Abs(float64(b[i]))) {
				t.Fatalf("%s[%d] is %v, want %v", name, i, a[i], b[i])
			}
		}
	}
	near("y", y, wy)
	for i := range g {
		near("gradient", g[i], wg[i])
	}
	// Without gradients, on one goroutine.
	tp := NewTape(NoGrad(), Workers(1))
	near("y without gradients", tp.AttentionWith(tp.Const(q.Value), tp.Const(k.Value), tp.Const(v.Value), cfg).Data(), wy)
}
