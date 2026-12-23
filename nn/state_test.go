package nn

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// notebook keeps the state of a training in memory. It can fail.
type notebook struct {
	state      *TrainingState
	load, save error
}

func (m *notebook) Load() (*TrainingState, error) { return m.state, m.load }
func (m *notebook) Save(s *TrainingState) error {
	if m.save != nil {
		return m.save
	}
	c := &TrainingState{Info: slices.Clone(s.Info), Values: map[string][]float32{}}
	for name, v := range s.Values {
		c.Values[name] = slices.Clone(v)
	}
	m.state = c
	return nil
}

// A training that is interrupted and continued must give the same weights as one
// without the interruption, with every optimizer.
func TestCheckpoint(t *testing.T) {
	for name, opt := range map[string]func() Optimizer{
		"sgd": SGD, "momentum": func() Optimizer { return Momentum(0.9) }, "adam": DefaultAdam, "rmsprop": func() Optimizer { return RMSprop(0.9) }, "adagrad": Adagrad,
	} {
		train := func(c Checkpoint, stopAfter int) (map[string][]float32, *History, error) {
			n := xorNet(t)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			h, err := Fit(ctx, n, xor(t), xor(t), FitConfig{
				Epochs: 12, BatchSize: 16, LearningRate: 0.01, Average: 0.9, Optimizer: opt(), Checkpoint: c, Rand: seeded(3),
				OnEpoch: func(s EpochStats) bool {
					if s.Epoch+1 == stopAfter {
						cancel()
					}
					return true
				},
			})
			return weights(n), h, err
		}
		want, history, err := train(&notebook{}, 0)
		if err != nil {
			t.Fatal(name, err)
		}
		m := &notebook{}
		if _, _, err := train(m, 5); !errors.Is(err, context.Canceled) || m.state == nil {
			t.Fatalf("%s: interrupted with %v", name, err)
		}
		got, h, err := train(m, 0)
		if err != nil {
			t.Fatal(name, err)
		}
		if !reflect.DeepEqual(got, want) || len(h.Epochs) != len(history.Epochs) {
			t.Errorf("%s: the interruption changes the result (%d and %d epochs)", name, len(h.Epochs), len(history.Epochs))
		}
	}
}

// plain is an optimizer without a state to save.
type plain struct{}

func (plain) Step(int, []float32, []float32, float64) {}

func TestCheckpointErrors(t *testing.T) {
	full, disk := &notebook{}, errors.New("disk error")
	fit := func(c Checkpoint, opt Optimizer) error {
		_, err := Fit(context.Background(), xorNet(t), xor(t), xor(t), FitConfig{Epochs: 2, Average: 0.9, Checkpoint: c, Optimizer: opt, Rand: seeded(1)})
		return err
	}
	if err := fit(full, nil); err != nil {
		t.Fatal(err)
	}
	if err := fit(&notebook{load: disk}, nil); !errors.Is(err, disk) {
		t.Errorf("Load: %v", err)
	}
	if err := fit(&notebook{save: disk}, nil); !errors.Is(err, disk) {
		t.Errorf("Save: %v", err)
	}
	if err := fit(full, plain{}); err == nil || !strings.Contains(err.Error(), "StatefulOptimizer") {
		t.Errorf("optimizer without state: %v", err)
	}
	damage := func(change func(s *TrainingState)) error {
		m := &notebook{}
		if err := m.Save(full.state); err != nil {
			t.Fatal(err)
		}
		change(m.state)
		return fit(m, nil)
	}
	name := prefixWeights + xorNet(t).Params()[0].Name
	for what, err := range map[string]error{
		"no info":        damage(func(s *TrainingState) { s.Info = []byte("{") }),
		"no history":     damage(func(s *TrainingState) { s.Info = []byte("{}") }),
		"no weights":     damage(func(s *TrainingState) { delete(s.Values, name) }),
		"short weights":  damage(func(s *TrainingState) { s.Values[name] = s.Values[name][1:] }),
		"optimizer":      damage(func(s *TrainingState) { s.Values[prefixOptimizer+"unknown.1"] = []float32{1} }),
		"optimizer slot": damage(func(s *TrainingState) { s.Values[prefixOptimizer+"mean.x"] = []float32{1} }),
	} {
		if err == nil {
			t.Errorf("%s was accepted", what)
		}
	}
	if err := fit(full, SGD()); err == nil {
		t.Error("the state of Adam was accepted for SGD")
	}
}

func TestProgress(t *testing.T) {
	var b bytes.Buffer
	p := newProgress(FitConfig{Progress: &b, Epochs: 3})
	p.step(StepStats{Steps: 10}, 1)
	if b.Len() > 0 {
		t.Errorf("a file gets the course of an epoch: %q", b.String())
	}
	p.live = true
	p.step(StepStats{Steps: 10}, 1) // the start of an epoch
	p.step(StepStats{Step: 1, Steps: 10}, 1)
	if b.Len() > 0 {
		t.Errorf("shown too early: %q", b.String())
	}
	p.shown, p.started = p.shown.Add(-time.Second), p.started.Add(-time.Second)
	p.step(StepStats{Epoch: 1, Step: 4, Steps: 10}, 0.5)
	if s := b.String(); !strings.HasPrefix(s, "\repoch 2/3 [==========          ] loss 0.5000, 1s left") {
		t.Errorf("%q", s)
	}
	long := b.Len()
	b.Reset()
	p.epoch(EpochStats{Epoch: 1, TrainLoss: 0.25, Skipped: 2}, true)
	if s := b.String(); !strings.HasPrefix(s, "\repoch 2/3  loss 0.2500  0s  2 steps skipped  best") || len(s) < long {
		t.Errorf("%q does not cover the line before", s)
	}
	// A file is not a terminal.
	f, err := os.Create(filepath.Join(t.TempDir(), "log"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	if newProgress(FitConfig{Progress: f}).live {
		t.Error("a file is taken for a terminal")
	}
}

func TestFindLearningRateErrors(t *testing.T) {
	ctx := context.Background()
	set := xor(t)
	never := func(tape *grad.Tape, out *grad.Var, _ data.Batch) *grad.Var {
		return tape.Scale(tape.Mean(out), math.Inf(1))
	}
	for name, f := range map[string]func() (*RateSearch, error){
		"network":   func() (*RateSearch, error) { return FindLearningRate(ctx, nil, set, 20, FitConfig{}) },
		"data":      func() (*RateSearch, error) { return FindLearningRate(ctx, xorNet(t), nil, 20, FitConfig{}) },
		"steps":     func() (*RateSearch, error) { return FindLearningRate(ctx, xorNet(t), set, 2, FitConfig{}) },
		"config":    func() (*RateSearch, error) { return FindLearningRate(ctx, xorNet(t), set, 20, FitConfig{BatchSize: -1}) },
		"optimizer": func() (*RateSearch, error) { return FindLearningRate(ctx, xorNet(t), set, 20, FitConfig{Optimizer: plain{}}) },
		"disk":      func() (*RateSearch, error) { return FindLearningRate(ctx, xorNet(t), brokenSet{set}, 20, FitConfig{}) },
		"infinite":  func() (*RateSearch, error) { return FindLearningRate(ctx, xorNet(t), set, 20, FitConfig{Loss: never}) },
	} {
		if r, err := f(); err == nil {
			t.Errorf("%s: %v", name, r)
		}
	}
	// The optimizer must keep the state it had before, and a loss that explodes
	// ends the search early.
	opt := Momentum(0.9)
	n := xorNet(t)
	if _, err := Fit(ctx, n, set, nil, FitConfig{Epochs: 1, Optimizer: opt, Rand: seeded(1)}); err != nil {
		t.Fatal(err)
	}
	copyOf := func() map[string][]float32 {
		c := map[string][]float32{}
		for name, v := range opt.(StatefulOptimizer).State() {
			c[name] = slices.Clone(v)
		}
		return c
	}
	before := copyOf()
	r, err := FindLearningRate(ctx, n, set, 200, FitConfig{Optimizer: opt, Rand: seeded(1), Loss: func(tape *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		return tape.Scale(CrossEntropy(tape, tape.Scale(out, 50), b), 50)
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Rates) >= 200 || !reflect.DeepEqual(copyOf(), before) {
		t.Errorf("%d steps, the state of the optimizer changed: %v", len(r.Rates), !reflect.DeepEqual(copyOf(), before))
	}
}

// Every layer must be the same after it was saved.
func TestRestoreMoreLayers(t *testing.T) {
	rng := seeded(8)
	for name, c := range map[string]struct {
		input  []int
		layers []Layer
	}{
		"image":    {[]int{2, 6, 5}, []Layer{Conv(4, 3), ReLU6(), ChannelsLast(), Dense(2)}},
		"past":     {[]int{9, 2}, []Layer{Conv1D(3, 3, PastOnly(), Dilation(2)), LayerNorm(Epsilon(1e-9)), Conv1D(2, 2, Dilation(3))}},
		"tokens":   {[]int{5}, []Layer{Embedding(6, 4, MarkPadding(1)), MeanTokens(), Dense(2)}},
		"parallel": {[]int{4}, []Layer{Skip(Dense(3)), Residual(Dense(2)), LSTMRow()}},
	} {
		n := mustNew(t, c.input, c.layers...)
		x := random(t, rng, c.input...)
		if name == "tokens" {
			copy(x.Data(), []float32{2, 3, 5, 1, 1})
		}
		checkRestore(t, n, x)
	}
	n := mustNew(t, []int{2, 2, 3}, ChannelsLast())
	x, err := tensor.FromSlice([]float32{1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60}, 2, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if y, err := n.Predict(x); err != nil || !slices.Equal(y, []float32{1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60}) {
		t.Errorf("ChannelsLast: %v %v", y, err)
	}
	six := mustNew(t, []int{3}, ReLU6())
	if y, err := six.Predict(row(t, -1, 3, 9)); err != nil || !slices.Equal(y, []float32{0, 3, 6}) {
		t.Errorf("ReLU6: %v %v", y, err)
	}
	for _, l := range []Layer{ChannelsLast(), LayerNorm(Epsilon(-1)), LayerNorm(Epsilon(math.Inf(1)))} {
		if _, err := New(Config{Input: []int{4}, Layers: []Layer{l}}); err == nil {
			t.Errorf("%T was accepted for a row", l)
		}
	}
}

// LSTMRow reads a row as a sequence.
func LSTMRow() Layer { return Sequential(Reshape(2, 1), LSTM(3), LastStep()) }

func TestOutputs(t *testing.T) {
	ctx, n := context.Background(), mustNew(t, []int{2}, Dense(3))
	x, y := random(t, seeded(1), 5, 2), random(t, seeded(2), 5, 3)
	set, err := data.Regression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	out, want, err := Outputs(ctx, n, set)
	if err != nil || out.Dim(0) != 5 || !slices.Equal(want.Y.Data(), y.Data()) {
		t.Errorf("%v %v %v", out, want, err)
	}
	none, err := data.Classification(x, make([]int, 5))
	if err != nil {
		t.Fatal(err)
	}
	for name, f := range map[string]func() error{
		"network": func() error { _, _, err := Outputs(ctx, nil, set); return err },
		"data":    func() error { _, _, err := Outputs(ctx, n, nil); return err },
		"disk":    func() error { _, _, err := Outputs(ctx, n, brokenSet{none}); return err },
	} {
		if f() == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestFitStopsAndFails(t *testing.T) {
	ctx := context.Background()
	empty, err := data.Subset(xor(t), nil)
	if err != nil {
		t.Skip("no empty data sets")
	}
	// Empty validation data counts as none.
	if h, err := Fit(ctx, xorNet(t), xor(t), empty, FitConfig{Epochs: 1}); err != nil || h.Epochs[0].HasVal {
		t.Errorf("%+v %v", h, err)
	}
	wrong := errors.New("wrong")
	metric := func(v float64, err error) Metric {
		return Metric{Name: "m", Higher: true, Value: func(*tensor.Tensor, data.Batch) (float64, error) { return v, err }}
	}
	if _, err := Fit(ctx, xorNet(t), xor(t), xor(t), FitConfig{Epochs: 1, Metrics: []Metric{metric(0, wrong)}}); !errors.Is(err, wrong) {
		t.Errorf("metric: %v", err)
	}
	// A metric that is never a number cannot improve.
	h, err := Fit(ctx, xorNet(t), xor(t), xor(t), FitConfig{Epochs: 9, Patience: 2, Monitor: "m", Metrics: []Metric{metric(math.NaN(), nil)}})
	if err != nil || h.Stop != StopPatience || len(h.Epochs) != 2 {
		t.Errorf("%v after %d epochs, %v", h.Stop, len(h.Epochs), err)
	}
	if _, err := Fit(ctx, xorNet(t), nothing{xor(t)}, nil, FitConfig{Epochs: 1}); err == nil {
		t.Error("a batch without X was accepted")
	}
	if _, err := Fit(ctx, xorNet(t), brokenSet{xor(t)}, nil, FitConfig{Epochs: 1, Prefetch: 2}); err == nil {
		t.Error("the error of a data set with Prefetch was lost")
	}
}

// nothing returns batches without an input.
type nothing struct{ data.Dataset }

func (nothing) Batch([]int) (data.Batch, error) { return data.Batch{}, nil }

func TestStateIsJSON(t *testing.T) {
	m := &notebook{}
	if _, err := Fit(context.Background(), xorNet(t), xor(t), nil, FitConfig{Epochs: 1, Checkpoint: m, Rand: rand.New(rand.NewPCG(1, 1))}); err != nil {
		t.Fatal(err)
	}
	var info map[string]any
	if err := json.Unmarshal(m.state.Info, &info); err != nil || info["epoch"] != 1.0 {
		t.Errorf("%v %v", info, err)
	}
}

func TestTemperatureIsReset(t *testing.T) {
	n := classifier(t)
	for _, v := range []float64{2, 1} {
		if err := n.SetTemperature(v); err != nil || n.Temperature() != v {
			t.Errorf("%v: %v %v", v, n.Temperature(), err)
		}
	}
}
