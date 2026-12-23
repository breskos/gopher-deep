package nn

import (
	"bytes"
	"context"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

func TestOptimizersLearnXOR(t *testing.T) {
	for name, cfg := range map[string]FitConfig{
		"nesterov": {Optimizer: Nesterov(0.9), LearningRate: 0.1},
		"rmsprop":  {Optimizer: RMSprop(0.99), LearningRate: 0.01},
		"adagrad":  {Optimizer: Adagrad(), LearningRate: 0.1},
		"cycle":    {LearningRate: 0.05, Schedule: OneCycle(300)},
		"average":  {LearningRate: 0.02, Average: 0.99},
		"prefetch": {LearningRate: 0.02, BatchSize: 1, Prefetch: 2},
	} {
		n := xorNet(t)
		cfg.Epochs, cfg.Rand = 300, seeded(2)
		if _, err := Fit(context.Background(), n, xor(t), nil, cfg); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if e, err := Evaluate(context.Background(), n, xor(t)); err != nil || e.Accuracy != 1 || e.Loss > 0.1 {
			t.Errorf("%s: %+v %v", name, e, err)
		}
	}
}

// Four batches of one sample with added gradients are one batch of four.
func TestAccumulate(t *testing.T) {
	train := func(cfg FitConfig) []float32 {
		n := xorNet(t)
		cfg.Epochs, cfg.Rand, cfg.Optimizer = 10, seeded(2), SGD()
		if _, err := Fit(context.Background(), n, xor(t), nil, cfg); err != nil {
			t.Fatal(err)
		}
		return n.Params()[0].Value.Data()
	}
	a, b := train(FitConfig{BatchSize: 4}), train(FitConfig{BatchSize: 1, Accumulate: 4})
	for i := range a {
		if math.Abs(float64(a[i]-b[i])) > 1e-6 {
			t.Fatalf("value %d: %v and %v", i, a[i], b[i])
		}
	}
}

func TestMetricsAndCallbacks(t *testing.T) {
	calls := 0.0
	rising := Metric{Name: "calls", Higher: true, Value: func(out *tensor.Tensor, want data.Batch) (float64, error) {
		if !slices.Equal(out.Shape(), []int{4, 2}) || len(want.Classes) != 4 {
			t.Errorf("metric got %v and %v", out, want.Classes)
		}
		calls++
		return min(calls, 5), nil
	}}
	undefined := Metric{Name: "undefined", Value: func(*tensor.Tensor, data.Batch) (float64, error) { return math.NaN(), nil }}
	var out bytes.Buffer
	steps := 0
	h, err := Fit(context.Background(), xorNet(t), xor(t), xor(t), FitConfig{
		Epochs: 50, BatchSize: 2, Rand: seeded(1), Metrics: []Metric{rising, undefined}, Monitor: "calls", Patience: 3, Progress: &out,
		OnStep: func(s StepStats) bool {
			if s.Step != steps%2 || s.Steps != 2 || s.Epoch != steps/2 || !(s.Loss > 0) || !(s.GradNorm > 0) || s.LearningRate != 0.001 {
				t.Errorf("step %d: %+v", steps, s)
			}
			steps++
			return true
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if h.BestEpoch != 4 || len(h.Epochs) != 8 || h.Stop != StopPatience || steps != 16 {
		t.Errorf("best epoch %d of %d, %s, %d steps", h.BestEpoch, len(h.Epochs), h.Stop, steps)
	}
	if m := h.Epochs[2].Metrics; m["calls"] != 3 || len(m) != 1 {
		t.Errorf("metrics %v", m)
	}
	if lines := strings.Split(out.String(), "\n"); len(lines) != 9 || !strings.HasPrefix(lines[0], "epoch 1/50  loss ") || !strings.Contains(lines[0], "calls 1.0000") {
		t.Errorf("progress:\n%s", out.String())
	}

	h, err = Fit(context.Background(), xorNet(t), xor(t), nil, FitConfig{BatchSize: 1, OnStep: func(s StepStats) bool { return s.Step < 2 }})
	if err != nil || h.Stop != StopCallback || len(h.Epochs) != 1 {
		t.Errorf("OnStep did not stop: %+v %v", h, err)
	}
	for name, cfg := range map[string]FitConfig{
		"unknown monitor":        {Monitor: "f1"},
		"metric twice":           {Metrics: []Metric{rising, rising}},
		"metric without a value": {Metrics: []Metric{{Name: "x"}}},
		"average":                {Average: 1},
	} {
		if _, err := Fit(context.Background(), xorNet(t), xor(t), xor(t), cfg); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := Fit(context.Background(), xorNet(t), xor(t), nil, FitConfig{Metrics: []Metric{rising}}); err == nil {
		t.Error("metrics without validation data: no error")
	}
}

func TestLosses(t *testing.T) {
	value := func(l Loss, out []float32, shape []int, b data.Batch) float64 {
		t.Helper()
		x, err := tensor.FromSlice(out, shape...)
		if err != nil {
			t.Fatal(err)
		}
		tp := grad.NewTape(grad.NoGrad())
		v := l(tp, tp.Const(x), b)
		if tp.Err() != nil {
			return math.NaN()
		}
		return v.Item()
	}
	y := func(v ...float32) data.Batch {
		x, err := tensor.FromSlice(v, len(v))
		if err != nil {
			t.Fatal(err)
		}
		return data.Batch{Y: x}
	}
	near := func(name string, got, want float64) {
		t.Helper()
		if !(math.Abs(got-want) < 1e-5) {
			t.Errorf("%s: %g, want %g", name, got, want)
		}
	}
	near("absolute", value(MeanAbsoluteError, []float32{1, 5}, []int{2, 1}, y(2, 2)), 2)
	near("huber", value(Huber(1), []float32{1.5, 5}, []int{2, 1}, y(2, 2)), (0.125+2.5)/2)
	near("binary", value(BinaryCrossEntropy, []float32{0, 0}, []int{1, 2}, y(1, 0)), math.Ln2)

	logits, shape := []float32{1, 2, 0.5, -1, 3, 0}, []int{2, 3}
	classes := data.Batch{Classes: []int{0, 1}}
	plain := value(CrossEntropy, logits, shape, classes)
	near("no weights", value(CrossEntropyWith(CrossEntropyConfig{}), logits, shape, classes), plain)
	near("probabilities", value(CrossEntropyWith(CrossEntropyConfig{}), logits, shape, y(1, 0, 0, 0, 1, 0)), plain)
	one := func(r, c int) float64 {
		return value(CrossEntropy, logits[3*r:3*r+3], []int{1, 3}, data.Batch{Classes: []int{c}})
	}
	near("weights", value(CrossEntropyWith(CrossEntropyConfig{Weights: []float64{3, 1, 1}}), logits, shape, classes), (3*one(0, 0)+one(1, 1))/4)
	near("ignored row", value(CrossEntropyWith(CrossEntropyConfig{}), logits, shape, data.Batch{Classes: []int{-1, 1}}), one(1, 1))
	smooth := 0.9 * plain
	for r := range 2 {
		for c := range 3 {
			smooth += 0.1 / 3 * one(r, c) / 2
		}
	}
	near("smoothing", value(CrossEntropyWith(CrossEntropyConfig{Smoothing: 0.1}), logits, shape, classes), smooth)

	for name, bad := range map[string]float64{
		"weights":    value(CrossEntropyWith(CrossEntropyConfig{Weights: []float64{1}}), logits, shape, classes),
		"smoothing":  value(CrossEntropyWith(CrossEntropyConfig{Smoothing: 1}), logits, shape, classes),
		"class":      value(CrossEntropyWith(CrossEntropyConfig{}), logits, shape, data.Batch{Classes: []int{0, 3}}),
		"no targets": value(CrossEntropyWith(CrossEntropyConfig{}), logits, shape, data.Batch{}),
		"number":     value(CrossEntropyWith(CrossEntropyConfig{}), logits, shape, data.Batch{Classes: []int{0}}),
		"no values":  value(Huber(1), logits, shape, classes),
	} {
		if !math.IsNaN(bad) {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestFindLearningRate(t *testing.T) {
	n := xorNet(t)
	before := slices.Clone(n.Params()[0].Value.Data())
	r, err := FindLearningRate(context.Background(), n, xor(t), 100, FitConfig{Rand: seeded(1), BatchSize: 3})
	if err != nil {
		t.Fatal(err)
	}
	if r.Best < 1e-3 || r.Best > 0.9 || len(r.Rates) != len(r.Losses) {
		t.Errorf("suggests %g after %d steps", r.Best, len(r.Rates))
	}
	if !slices.Equal(before, n.Params()[0].Value.Data()) {
		t.Error("the search changed the network")
	}
	if _, err := FindLearningRate(context.Background(), n, xor(t), 5, FitConfig{}); err == nil {
		t.Error("too few steps: no error")
	}
}

func TestTrace(t *testing.T) {
	n := xorNet(t)
	x, _ := tensor.New(3, 2)
	tp := grad.NewTape(grad.NoGrad())
	var shapes [][]int
	y := n.Trace(tp, tp.Const(x), func(layer int, y *grad.Var) {
		if layer != len(shapes) {
			t.Errorf("layer %d", layer)
		}
		shapes = append(shapes, y.Shape()[1:])
	})
	if err := tp.Err(); err != nil || y.Dim(1) != 2 {
		t.Fatal(err)
	}
	for i, l := range n.Layers() {
		if !slices.Equal(l.Output, shapes[i]) {
			t.Errorf("%+v returns %v", l, shapes[i])
		}
	}
	if l := n.Layers()[0]; l.Name != "0" || l.Type != "dense" || l.Params != 48 {
		t.Errorf("%+v", l)
	}
	out, want, err := Outputs(context.Background(), n, xor(t))
	if err != nil || out.Dim(0) != 4 || len(want.Classes) != 4 {
		t.Errorf("%v %v %v", out, want, err)
	}
}
