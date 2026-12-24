package nn

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
)

// trained returns a network that has seen a few batches, so that all normalizations have
// statistics of their own.
func trained(t *testing.T, input []int, layers ...Layer) (*Network, data.Dataset) {
	t.Helper()
	rng := rand.New(rand.NewPCG(3, 4))
	n := mustNew(t, input, layers...)
	x := random(t, rng, append([]int{48}, input...)...)
	for i := range x.Data() {
		x.Data()[i] = 3*x.Data()[i] + 1
	}
	y := random(t, rng, append([]int{48}, n.Output()...)...)
	set, err := data.Regression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Fit(context.Background(), n, set, nil, FitConfig{Epochs: 3, BatchSize: 16, LearningRate: 0.01, Rand: rng}); err != nil {
		t.Fatal(err)
	}
	return n, set
}

func types(specs []spec) (out []string) {
	for _, s := range specs {
		out = append(out, s.Type)
		out = append(out, types(s.Layers)...)
	}
	return out
}

func TestOptimize(t *testing.T) {
	for name, c := range map[string]struct {
		input  []int
		layers []Layer
		left   int // normalizations that must stay
	}{
		"image":   {[]int{3, 8, 8}, []Layer{Conv(16, 3, NoBias()), BatchNorm(), ReLU(), Residual(Conv(16, 3), BatchNorm(), ReLU(), Conv(16, 3, Groups(4)), BatchNorm()), Flatten(), Dense(32), BatchNorm(), Tanh(), Dense(4)}, 0},
		"change":  {[]int{3, 8, 8}, []Layer{Residual(Conv(24, 3, Stride(2)), BatchNorm()), BatchNorm(), GlobalAvgPool()}, 1},
		"steps":   {[]int{12, 5}, []Layer{Conv1D(24, 3, NoBias(), PastOnly()), BatchNorm(OverSteps()), ReLU(), Dense(16), BatchNorm(OverSteps()), Dense(16), BatchNorm(), MeanSteps(), Dense(3)}, 1},
		"volume":  {[]int{2, 6, 6, 6}, []Layer{Conv(8, 3), BatchNorm(), ReLU(), GlobalAvgPool(), Dense(3)}, 0},
		"nothing": {[]int{40}, []Layer{BatchNorm(), Dense(30), GELU(), Dense(2)}, 1},
	} {
		n, set := trained(t, c.input, c.layers...)
		b, err := set.Batch([]int{0, 1, 2, 3, 4, 5, 6, 7})
		if err != nil {
			t.Fatal(err)
		}
		want, err := n.PredictBatch(b.X)
		if err != nil {
			t.Fatal(err)
		}
		var spread float64
		for _, v := range want.Data() {
			spread = max(spread, math.Abs(float64(v)))
		}
		off := func(m *Network) (worst float64) {
			got, err := m.PredictBatch(b.X)
			if err != nil {
				t.Fatal(name, err)
			}
			for i, v := range got.Data() {
				worst = max(worst, math.Abs(float64(v-want.Data()[i])))
			}
			return worst / spread
		}
		fast, err := n.Optimize()
		if err != nil {
			t.Fatal(name, err)
		}
		left := 0
		for _, kind := range types(specsOf(fast.body.layers)) {
			if kind == "batchnorm" {
				left++
			}
		}
		if d := off(fast); d > 1e-4 || left != c.left {
			t.Errorf("%s: off by %v, %d normalizations left, want %d", name, d, left, c.left)
		}
		small, err := n.Optimize(Int8())
		if err != nil {
			t.Fatal(name, err)
		}
		if d := off(small); d > 0.1 || kernels.Int8Fast() && d == 0 {
			t.Errorf("%s: int8 is off by %v", name, d)
		}
		if again := off(n); again != 0 {
			t.Errorf("%s: the original has changed", name)
		}
	}
}

func TestInt8Networks(t *testing.T) {
	if !kernels.Int8Fast() {
		t.Skip("no instructions for int8")
	}
	n, set := trained(t, []int{3, 8, 8}, Conv(16, 3), BatchNorm(), ReLU(), Flatten(), Dense(32), ReLU(), Dense(16))
	kept, err := n.Optimize(Int8("6", "0"))
	if err != nil {
		t.Fatal(err)
	}
	if kept.convs[0].small != nil || kept.dense[0].layer.small == nil || kept.dense[1].layer.small != nil {
		t.Error("the wrong layers are rounded")
	}
	small, err := n.Optimize(Int8())
	if err != nil {
		t.Fatal(err)
	}
	// Gradients use the exact weights.
	b, err := set.Batch([]int{0})
	if err != nil {
		t.Fatal(err)
	}
	merged, err := n.Optimize()
	if err != nil {
		t.Fatal(err)
	}
	slopes := func(n *Network) []float32 {
		tape := grad.NewTape()
		x := tape.Const(b.X)
		tape.Track(x)
		if err := tape.Backward(tape.Mean(n.Forward(tape, x))); err != nil {
			t.Fatal(err)
		}
		return slices.Clone(x.Grad())
	}
	if !slices.Equal(slopes(small), slopes(merged)) {
		t.Error("rounding changes the gradients")
	}
	if _, err := Fit(context.Background(), small, set, nil, FitConfig{}); !errors.Is(err, ErrInt8) {
		t.Errorf("Fit: %v", err)
	}
	if _, err := NewTrainer(small, FitConfig{}); !errors.Is(err, ErrInt8) {
		t.Errorf("NewTrainer: %v", err)
	}
	if err := small.AddLoRA(2, nil); !errors.Is(err, ErrInt8) {
		t.Errorf("AddLoRA: %v", err)
	}
	if _, err := n.Optimize(Int8("9")); err == nil {
		t.Error("an unknown layer is accepted")
	}
	p := small.NewPredictor()
	one, err := set.Batch([]int{1})
	if err != nil {
		t.Fatal(err)
	}
	sample, err := one.X.Reshape(3, 8, 8)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Predict(sample); err != nil {
		t.Fatal(err)
	}
	if a := testing.AllocsPerRun(50, func() { _, _ = p.Predict(sample) }); a > 1 && !raceDetector { // which empties a sync.Pool at random
		t.Errorf("%v allocations per prediction", a)
	}
	n.Params()[0].Value.Data()[0] = float32(math.NaN())
	if _, err := n.Optimize(Int8()); err == nil {
		t.Error("weights that are not finite are accepted")
	}
	custom := mustNew(t, []int{2}, custom{})
	if _, err := custom.Optimize(); !errors.Is(err, ErrCustomLayer) {
		t.Errorf("a custom layer: %v", err)
	}
}

// custom is a layer that is not part of the package.
type custom struct{}

func (custom) Build(_ *Builder, in []int) ([]int, error)   { return in, nil }
func (custom) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return t.Tanh(x) }
