package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestRecurrent(t *testing.T) {
	const m = 3
	for _, r := range []Recurrent{{Steps: 4, In: 2, Hidden: 3}, {LSTM: true, Steps: 4, In: 2, Hidden: 3}} {
		rng := rand.New(rand.NewPCG(9, 1))
		g := r.Gates() * r.Hidden
		x := random(rng, m*r.Steps*r.In)
		w := Weights[float64]{random(rng, g*r.In), random(rng, g*r.Hidden), random(rng, g), random(rng, g)}
		cache := make([]float64, r.Cache(m))
		forward := func(y []float64) { RecurrentForward(r, y, x, w, m, cache) }
		check(t, "Recurrent", m*r.Steps*r.Hidden, [][]float64{x, w.WX, w.WH, w.BX, w.BH}, forward,
			func(gy, y []float64) [][]float64 {
				forward(make([]float64, len(y)))
				gx, gw := zeros(x), Weights[float64]{zeros(w.WX), zeros(w.WH), zeros(w.BX), zeros(w.BH)}
				RecurrentBackward(r, gx, gw, gy, w, m, cache, make([]float64, r.Scratch(m)))
				return [][]float64{gx, gw.WX, gw.WH, gw.BX, gw.BH}
			})
	}
}

// The expected values follow from the formulas for one step with one value.
func TestRecurrentFormulas(t *testing.T) {
	s := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	x := []float64{2, -1}
	run := func(r Recurrent, w Weights[float64]) []float64 {
		y := make([]float64, 2)
		RecurrentForward(r, y, x, w, 1, make([]float64, r.Cache(1)))
		return y
	}
	gru := run(Recurrent{Steps: 2, In: 1, Hidden: 1}, Weights[float64]{[]float64{.1, .2, .3}, []float64{.4, .5, .6}, []float64{.7, .8, .9}, []float64{1, 1.1, 1.2}})
	h := 0.0
	for i, x := range x {
		r, z := s(.1*x+.7+.4*h+1), s(.2*x+.8+.5*h+1.1)
		h = (1-z)*math.Tanh(.3*x+.9+r*(.6*h+1.2)) + z*h
		if math.Abs(gru[i]-h) > 1e-12 {
			t.Errorf("GRU, step %d: %g, want %g", i, gru[i], h)
		}
	}
	lstm := run(Recurrent{LSTM: true, Steps: 2, In: 1, Hidden: 1}, Weights[float64]{[]float64{.1, .2, .3, .4}, []float64{.5, .6, .7, .8}, []float64{0, 1, 0, 0}, []float64{0, 0, 0, .5}})
	h, c := 0.0, 0.0
	for i, x := range x {
		c = s(.2*x+.6*h+1)*c + s(.1*x+.5*h)*math.Tanh(.3*x+.7*h)
		h = s(.4*x+.8*h+.5) * math.Tanh(c)
		if math.Abs(lstm[i]-h) > 1e-12 {
			t.Errorf("LSTM, step %d: %g, want %g", i, lstm[i], h)
		}
	}
}
