package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestAttention(t *testing.T) {
	for _, a := range []Attention{
		{Steps: 3, Keys: 4, Size: 6, Heads: 2},
		{Steps: 4, Keys: 4, Size: 3, Heads: 1, Causal: true},
	} {
		rng := rand.New(rand.NewPCG(4, 4))
		q, k, v := random(rng, a.Steps*a.Size), random(rng, a.Keys*a.Size), random(rng, a.Keys*a.Size)
		w := make([]float64, a.Weights())
		forward := func(y []float64) {
			n, _ := a.Scratch()
			AttentionForward(a, y, q, k, v, w, make([]float64, n))
		}
		check(t, "Attention", a.Steps*a.Size, [][]float64{q, k, v}, forward, func(gy, _ []float64) [][]float64 {
			_, n := a.Scratch()
			gq, gk, gv := zeros(q), zeros(k), zeros(v)
			AttentionBackward(a, gq, gk, gv, gy, q, k, v, w, make([]float64, n))
			return [][]float64{gq, gk, gv}
		})
		for h := range a.Heads {
			for i := range a.Steps {
				row := w[(h*a.Steps+i)*a.Keys:][:a.Keys]
				if math.Abs(Sum(row)-1) > 1e-12 {
					t.Errorf("weights %v do not add up to 1", row)
				}
				if a.Causal && i+1 < a.Keys && Sum(row[i+1:]) != 0 {
					t.Errorf("query %d looks ahead: %v", i, row)
				}
			}
		}
	}
}

func TestLayerNorm(t *testing.T) {
	const m, n = 3, 5
	rng := rand.New(rand.NewPCG(5, 5))
	x, gain, shift := random(rng, m*n), random(rng, n), random(rng, n)
	check(t, "LayerNorm", m*n, [][]float64{x, gain, shift},
		func(y []float64) { LayerNorm(y, x, gain, shift, n, 0.01) },
		func(gy, _ []float64) [][]float64 {
			gx, gg, gs := zeros(x), zeros(gain), zeros(shift)
			LayerNormGrad(gx, gg, gs, gy, x, gain, n, 0.01)
			return [][]float64{gx, gg, gs}
		})
}

func TestGroupNorm(t *testing.T) {
	rng := rand.New(rand.NewPCG(12, 1))
	x, gain, shift := random(rng, 24), random(rng, 4), random(rng, 4)
	check(t, "GroupNorm", 24, [][]float64{x, gain, shift},
		func(y []float64) { GroupNorm(y, x, gain, shift, 2) },
		func(gy, _ []float64) [][]float64 {
			gx, gg, gs := zeros(x), zeros(gain), zeros(shift)
			GroupNormGrad(gx, gg, gs, gy, x, gain, 2)
			return [][]float64{gx, gg, gs}
		})
}

func TestRotate(t *testing.T) {
	x := random(rand.New(rand.NewPCG(13, 1)), 24)
	check(t, "Rotate", 24, [][]float64{x},
		func(y []float64) { Rotate(y, x, 8, NewAngles(5, 3, RotarySpeeds(4, 10000)), false) },
		func(gy, _ []float64) [][]float64 {
			gx := zeros(x)
			Rotate(gx, gy, 8, NewAngles(5, 3, RotarySpeeds(4, 10000)), true)
			return [][]float64{gx}
		})
}
