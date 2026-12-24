package nn

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// TestLargeSteps trains a layer that is large enough to be divided among
// goroutines. The number of them must not change a single bit.
func TestLargeSteps(t *testing.T) {
	for name, optimizer := range map[string]func() Optimizer{
		"SGD": SGD, "momentum": func() Optimizer { return Momentum(0.9) }, "nesterov": func() Optimizer { return Nesterov(0.9) },
		"adam": DefaultAdam, "rmsprop": func() Optimizer { return RMSprop(0.99) }, "adagrad": Adagrad,
		"lion": func() Optimizer { return Lion(0.9, 0.99) }, "LAMB": LAMB, "muon": Muon,
	} {
		var first []float32
		for _, workers := range []int{1, 3, 8} {
			rng := rand.New(rand.NewPCG(1, 2))
			n, err := New(Config{Input: []int{300}, Layers: []Layer{Dense(500), Tanh(), Dense(1)}, Rand: rng})
			if err != nil {
				t.Fatal(err)
			}
			tr, err := NewTrainer(n, FitConfig{Optimizer: optimizer(), LearningRate: 0.001, WeightDecay: 0.1, ClipNorm: 0.5, Workers: workers, Shards: 1, Rand: rng})
			if err != nil {
				t.Fatal(err)
			}
			x, err := tensor.New(4, 300)
			if err != nil {
				t.Fatal(err)
			}
			for i := range x.Data() {
				x.Data()[i] = float32(rng.NormFloat64())
			}
			for range 3 {
				if _, err := tr.Step(func(tp *grad.Tape) *grad.Var {
					y := tr.Forward(tp, tp.Const(x))
					return tp.Mean(tp.Mul(y, y))
				}); err != nil {
					t.Fatal(err)
				}
			}
			w := n.Params()[0].Value.Data()
			if first == nil {
				first = slices.Clone(w)
			} else if !slices.Equal(first, w) {
				t.Errorf("%s: %d workers give other weights", name, workers)
			}
		}
	}
}
