package nn

import (
	"context"
	"errors"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

func xor(t testing.TB) data.Dataset {
	t.Helper()
	x, err := tensor.FromRows([][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}})
	if err != nil {
		t.Fatal(err)
	}
	set, err := data.Classification(x, []int{0, 1, 1, 0})
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func xorNet(t testing.TB) *Network {
	t.Helper()
	n, err := New(Config{Input: []int{2}, Layers: []Layer{Dense(16), Tanh(), Dense(2)}, Labels: []string{"same", "different"}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func TestFitLearnsXOR(t *testing.T) {
	for name, cfg := range map[string]FitConfig{
		"adam":     {LearningRate: 0.02},
		"momentum": {Optimizer: Momentum(0.9), LearningRate: 0.1},
		"sgd":      {Optimizer: SGD(), LearningRate: 0.5, Schedule: StepDecay(200, 0.9)},
		"warm-up":  {LearningRate: 0.02, WarmupSteps: 50},
		"clipped":  {LearningRate: 0.02, ClipNorm: 0.1, WeightDecay: 1e-3, Schedule: CosineDecay(400)},
	} {
		n := xorNet(t)
		cfg.Epochs, cfg.Rand = 300, seeded(2)
		h, err := Fit(context.Background(), n, xor(t), nil, cfg)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		e, err := Evaluate(context.Background(), n, xor(t))
		if err != nil {
			t.Fatal(err)
		}
		if e.Accuracy != 1 || e.Loss > 0.1 || h.Stop != StopEpochs || len(h.Epochs) != 300 {
			t.Errorf("%s: %+v, stopped: %s", name, e, h.Stop)
		}
	}
}

func TestFitRegression(t *testing.T) {
	x := random(t, seeded(3), 64, 3)
	y, _ := tensor.New(64)
	for i := range y.Data() {
		r := x.Data()[i*3:]
		y.Data()[i] = 2*r[0] - r[1] + 0.5
	}
	set, err := data.Regression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	n, err := New(Config{Input: []int{3}, Layers: []Layer{Dense(1)}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Fit(context.Background(), n, set, set, FitConfig{LearningRate: 0.05, Rand: seeded(1)}); err != nil {
		t.Fatal(err)
	}
	w, b := n.Params()[0].Value.Data(), n.Params()[1].Value.Data()
	for i, want := range []float32{2, -1, 0, 0.5} {
		if got := append(slices.Clone(w), b...)[i]; math.Abs(float64(got-want)) > 0.01 {
			t.Errorf("weight %d: %v, want %v", i, got, want)
		}
	}
}

func TestFitIsReproducible(t *testing.T) {
	train := func() []float32 {
		n, err := New(Config{Input: []int{2}, Layers: []Layer{Dense(8), ReLU(), Dropout(0.2), Dense(2)}, Rand: seeded(1)})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Fit(context.Background(), n, xor(t), nil, FitConfig{Epochs: 20, BatchSize: 2, Rand: seeded(2)}); err != nil {
			t.Fatal(err)
		}
		return n.Params()[0].Value.Data()
	}
	if a, b := train(), train(); !slices.Equal(a, b) {
		t.Error("two runs with the same seeds differ")
	}
}

func TestFitKeepsBestWeights(t *testing.T) {
	n := xorNet(t)
	best := math.Inf(1)
	h, err := Fit(context.Background(), n, xor(t), xor(t), FitConfig{
		Epochs: 200, LearningRate: 0.5, Patience: 15, Rand: seeded(2), // too fast on purpose
		OnEpoch: func(s EpochStats) bool { best = min(best, s.ValLoss); return true },
	})
	if err != nil {
		t.Fatal(err)
	}
	e, _ := Evaluate(context.Background(), n, xor(t))
	if e.Loss != best || h.Epochs[h.BestEpoch].ValLoss != best {
		t.Errorf("loss %g, best epoch had %g", e.Loss, best)
	}
	if h.Stop != StopPatience || len(h.Epochs) != h.BestEpoch+16 {
		t.Errorf("stopped after %d epochs, best %d: %s", len(h.Epochs), h.BestEpoch, h.Stop)
	}
}

func TestFitStops(t *testing.T) {
	h, err := Fit(context.Background(), xorNet(t), xor(t), nil, FitConfig{OnEpoch: func(s EpochStats) bool { return s.Epoch < 2 }})
	if err != nil || h.Stop != StopCallback || len(h.Epochs) != 3 {
		t.Errorf("callback: %v %+v", err, h)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Fit(ctx, xorNet(t), xor(t), nil, FitConfig{}); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled: %v", err)
	}
	if _, err := Evaluate(ctx, xorNet(t), xor(t)); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled evaluation: %v", err)
	}
}

func TestFitSurvivesNaN(t *testing.T) {
	n := xorNet(t)
	x, _ := tensor.FromRows([][]float64{{math.NaN(), 0}, {0, 1}})
	bad, _ := data.Classification(x, []int{0, 1})
	h, err := Fit(context.Background(), n, bad, nil, FitConfig{Epochs: 3, BatchSize: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(h.Epochs) != 3 || h.Epochs[0].Skipped != 1 || !finite(h.Epochs[2].TrainLoss) {
		t.Errorf("one bad sample: %+v", h)
	}
	h, err = Fit(context.Background(), n, bad, nil, FitConfig{BatchSize: 2})
	if err != nil || h.Stop != StopDiverged {
		t.Errorf("only bad batches: %v %+v", err, h)
	}
	for _, p := range n.Params() {
		for _, v := range p.Value.Data() {
			if !finite(float64(v)) {
				t.Fatal("the network was destroyed")
			}
		}
	}
}

type brokenSet struct{ data.Dataset }

func (brokenSet) Batch([]int) (data.Batch, error) { return data.Batch{}, errors.New("disk error") }

func TestFitErrors(t *testing.T) {
	ctx, n, good := context.Background(), xorNet(t), xor(t)
	three, _ := data.Classification(random(t, seeded(1), 4, 3), []int{0, 1, 1, 0})
	class5, _ := data.Classification(random(t, seeded(1), 4, 2), []int{0, 1, 5, 0})
	target, _ := data.Regression(random(t, seeded(1), 4, 2), random(t, seeded(1), 4, 3))
	for name, c := range map[string]struct {
		train, val data.Dataset
		cfg        FitConfig
	}{
		"no data":             {nil, nil, FitConfig{}},
		"patience without va": {good, nil, FitConfig{Patience: 1}},
		"input shape":         {three, nil, FitConfig{}},
		"validation shape":    {good, three, FitConfig{}},
		"class out of range":  {class5, nil, FitConfig{}},
		"validation class":    {good, class5, FitConfig{}},
		"target shape":        {target, nil, FitConfig{}},
		"broken set":          {brokenSet{good}, nil, FitConfig{}},
		"broken validation":   {good, brokenSet{good}, FitConfig{}},
	} {
		if _, err := Fit(ctx, n, c.train, c.val, c.cfg); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := Evaluate(ctx, n, nil); err == nil {
		t.Error("Evaluate without data: no error")
	}
}

// The expected values follow from the formulas in the papers, computed by hand
// for a parameter that starts at 1 with the gradients 0.5 and -1.
func TestOptimizerSteps(t *testing.T) {
	for name, c := range map[string]struct {
		opt  Optimizer
		want []float64
	}{
		"sgd":      {SGD(), []float64{0.95, 1.05}},
		"momentum": {Momentum(0.9), []float64{0.95, 1.005}},
		"adam":     {DefaultAdam(), []float64{0.9, 0.9 + 0.1*0.05500/0.19/math.Sqrt((0.999*0.00025+0.001)/0.001999)}},
	} {
		w := []float32{1}
		for i, g := range []float32{0.5, -1} {
			c.opt.Step(0, w, []float32{g}, 0.1)
			if math.Abs(float64(w[0])-c.want[i]) > 1e-6 {
				t.Errorf("%s, step %d: %v, want %v", name, i, w[0], c.want[i])
			}
		}
	}
}

func TestCustomLoss(t *testing.T) {
	calls := 0
	loss := func(tp *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		calls++
		return tp.Scale(CrossEntropy(tp, out, b), 2)
	}
	if _, err := Fit(context.Background(), xorNet(t), xor(t), xor(t), FitConfig{Epochs: 2, Loss: loss}); err != nil {
		t.Fatal(err)
	}
	if calls != 4 {
		t.Errorf("loss was called %d times, want 4", calls)
	}
}

func TestInvalidArguments(t *testing.T) {
	set := xor(t)
	for name, cfg := range map[string]FitConfig{
		"Epochs": {Epochs: -1}, "BatchSize": {BatchSize: -1}, "LearningRate": {LearningRate: -0.1},
		"WarmupSteps": {WarmupSteps: -1}, "WeightDecay": {WeightDecay: math.NaN()}, "Patience": {Patience: -1},
		"MinDelta": {MinDelta: -1}, "ClipNorm": {ClipNorm: math.Inf(1)}, "Workers": {Workers: -1},
	} {
		if _, err := Fit(context.Background(), xorNet(t), set, nil, cfg); err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := Fit(context.Background(), nil, set, nil, FitConfig{}); err == nil {
		t.Error("Fit without a network: no error")
	}
	if _, err := Evaluate(context.Background(), nil, set); err == nil {
		t.Error("Evaluate without a network: no error")
	}
	if _, err := New(Config{Input: []int{2}, Layers: []Layer{Dense(3)}, Labels: []string{"a", "b", "a"}}); err == nil {
		t.Error("a label was accepted twice")
	}
}

func TestPredictorScores(t *testing.T) {
	n, err := New(Config{Input: []int{2}, Layers: []Layer{Dense(2)}, Labels: []string{"a", "b"}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	x := random(t, seeded(2), 2)
	want, err := n.Scores(x)
	if err != nil {
		t.Fatal(err)
	}
	got, err := n.NewPredictor().Scores(x)
	if err != nil || !maps.Equal(got, want) || math.Abs(float64(got["a"]+got["b"])-1) > 1e-6 {
		t.Errorf("%v %v, want %v", got, err, want)
	}
	if _, err := xorNet(t).NewPredictor().Scores(random(t, seeded(2), 3)); err == nil {
		t.Error("wrong shape: no error")
	}
}

// Files of newer versions may contain settings that this one does not know.
func TestRestoreUnknownSetting(t *testing.T) {
	_, err := Restore([]byte(`{"input":[2],"layers":[{"type":"relu","slope":0.1}]}`), nil)
	if err == nil || !strings.Contains(err.Error(), "slope") {
		t.Errorf("got %v", err)
	}
}
