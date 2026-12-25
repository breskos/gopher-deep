package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

// Attention in tiles computes what the whole attention computes.
func TestTiled(t *testing.T) {
	ignore := make([]bool, 170)
	for i := range ignore {
		ignore[i] = i%7 == 3
	}
	all := make([]bool, 9)
	for i := range all {
		all[i] = true
	}
	for _, a := range []Attention{
		{Steps: 3, Keys: 4, Size: 6, Heads: 2},
		{Steps: 150, Keys: 150, Size: 32, Heads: 2, Causal: true},
		{Steps: 130, Keys: 170, Size: 24, Heads: 3, Causal: true, Past: 40, Window: 70, KeyHeads: 1},
		{Steps: 100, Keys: 170, Size: 16, Heads: 2, Ignore: ignore},
		{Steps: 5, Keys: 9, Size: 8, Heads: 1, Ignore: all},
		{Steps: 70, Keys: 70, Size: 8, Heads: 1, Causal: true, Scale: 0.3},
		{Steps: 20, Keys: 600, Size: 8, Heads: 1}, // several tiles of keys
	} {
		rng := rand.New(rand.NewPCG(9, 9))
		fill := func(n int) []float32 {
			x := make([]float32, n)
			for i := range x {
				x[i] = rng.Float32()*2 - 1
			}
			return x
		}
		ks := a.KeySize()
		q, k, v, gy := fill(a.Steps*a.Size), fill(a.Keys*ks), fill(a.Keys*ks), fill(a.Steps*a.Size)
		forward, grad := a.Scratch()
		want, w := make([]float32, len(q)), make([]float32, a.Weights())
		AttentionForward(a, want, q, k, v, w, make([]float32, forward))
		wq, wk, wv := make([]float32, len(q)), make([]float32, len(k)), make([]float32, len(v))
		AttentionBackward(a, wq, wk, wv, gy, q, k, v, w, make([]float32, grad))

		forward, grad, kept := a.TiledScratch()
		got, sums := make([]float32, len(q)), make([]float32, kept)
		TiledForward(a, got, q, k, v, sums, make([]float32, forward))
		gq, gk, gv := make([]float32, len(q)), make([]float32, len(k)), make([]float32, len(v))
		TiledBackward(a, gq, gk, gv, gy, q, k, v, got, sums, make([]float32, grad))
		for _, c := range []struct {
			name      string
			got, want []float32
		}{{"y", got, want}, {"gq", gq, wq}, {"gk", gk, wk}, {"gv", gv, wv}} {
			for i := range c.want {
				if d := math.Abs(float64(c.got[i] - c.want[i])); d > 2e-5*max(1, math.Abs(float64(c.want[i]))) || math.IsNaN(float64(c.got[i])) {
					t.Fatalf("%+v: %s[%d] is %v, want %v", a, c.name, i, c.got[i], c.want[i])
				}
			}
		}
		// The heads divided among workers give the same bits.
		for _, workers := range []Workers{1, 3} {
			heads, sums2 := make([]float32, len(q)), make([]float32, kept)
			TiledHeads(workers, a, heads, q, k, v, sums2, make([]float32, a.Heads*forward))
			for i := range got {
				if heads[i] != got[i] {
					t.Fatalf("%+v, %d workers: y[%d] is %v, want %v", a, workers, i, heads[i], got[i])
				}
			}
			for i := range sums {
				if sums2[i] != sums[i] {
					t.Fatalf("%+v, %d workers: kept[%d] differs", a, workers, i)
				}
			}
		}
		// Only some gradients.
		gq2 := make([]float32, len(q))
		TiledBackward(a, gq2, nil, nil, gy, q, k, v, got, sums, make([]float32, grad))
		gv2 := make([]float32, len(v))
		TiledBackward(a, nil, nil, gv2, gy, q, k, v, got, sums, make([]float32, grad))
		for i := range gq {
			if gq2[i] != gq[i] {
				t.Fatalf("%+v: gq alone differs", a)
			}
		}
		for i := range gv {
			if gv2[i] != gv[i] {
				t.Fatalf("%+v: gv alone differs", a)
			}
		}
	}
	var y [2]float64
	expRow(y[:], []float64{1, 2}, 2)
	if math.Abs(y[0]-math.Exp(-1)) > 1e-15 || y[1] != 1 {
		t.Errorf("expRow = %v", y)
	}
}

func BenchmarkTiled(b *testing.B) {
	a := Attention{Steps: 512, Keys: 512, Size: 256, Heads: 4, Causal: true}
	rng := rand.New(rand.NewPCG(1, 2))
	q, k, v := random32(rng, a.Steps*a.Size), random32(rng, a.Keys*a.Size), random32(rng, a.Keys*a.Size)
	y := make([]float32, len(q))
	gq, gk, gv := make([]float32, len(q)), make([]float32, len(k)), make([]float32, len(v))
	b.Run("whole", func(b *testing.B) {
		f, g := a.Scratch()
		w, fs, gs := make([]float32, a.Weights()), make([]float32, f), make([]float32, g)
		for range b.N {
			AttentionForward(a, y, q, k, v, w, fs)
			AttentionBackward(a, gq, gk, gv, y, q, k, v, w, gs)
		}
	})
	b.Run("tiles", func(b *testing.B) {
		f, g, n := a.TiledScratch()
		kept, fs, gs := make([]float32, n), make([]float32, f), make([]float32, g)
		for range b.N {
			TiledForward(a, y, q, k, v, kept, fs)
			TiledBackward(a, gq, gk, gv, y, q, k, v, y, kept, gs)
		}
	})
}
