package nn

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// failedTape returns a tape that already holds an error.
func failedTape() *grad.Tape {
	t := grad.NewTape(grad.NoGrad())
	t.Fail(errors.New("earlier error"))
	return t
}

// built builds a layer alone for the input shape in.
func built(t *testing.T, l Layer, in ...int) Layer {
	t.Helper()
	if _, err := (&Builder{rng: seeded(1)}).Build("x", l, in); err != nil {
		t.Fatal(err)
	}
	return l
}

// TestFailedTape passes a tape with an error to layers and losses. They must keep
// the error and not crash.
func TestFailedTape(t *testing.T) {
	x := random(t, seeded(1), 2, 3)
	b := data.Batch{X: x, Y: x, Classes: []int{0, 1}}
	losses := map[string]Loss{
		"Heads":        Heads(Head{Outputs: 3}),
		"CrossEntropy": CrossEntropyWith(CrossEntropyConfig{}),
		"Distill":      Distill(nil, 1, 0.5),
	}
	for name, loss := range losses {
		tp := failedTape()
		if loss(tp, tp.Const(x), b); tp.Err() == nil {
			t.Errorf("%s lost the error", name)
		}
	}
	layers := map[string]Layer{
		"ChannelsLast": ChannelsLast(),
		"Twins":        built(t, Twins(Dense(2)), 2, 3),
		"UnitLength":   UnitLength(),
	}
	for name, l := range layers {
		tp := failedTape()
		if l.Forward(tp, tp.Const(x)); tp.Err() == nil {
			t.Errorf("%s lost the error", name)
		}
	}
	tp := failedTape()
	a := &attention{heads: 1}
	if q, k := a.turn(tp, tp.Const(x), tp.Const(x), 0); q == nil || k == nil || tp.Err() == nil {
		t.Error("turn lost the error")
	}
	s := &Stepper{tape: failedTape()}
	if s.append(Dense(1), 0, nil); s.tape.Err() == nil {
		t.Error("append lost the error")
	}
}

// TestInnerErrors makes an operation inside a layer fail.
func TestInnerErrors(t *testing.T) {
	// Twins whose inner layer does not fit.
	w := built(t, Twins(Dense(2)), 2, 3)
	tp := grad.NewTape(grad.NoGrad())
	if w.Forward(tp, tp.Const(random(t, seeded(1), 1, 2, 4))); tp.Err() == nil {
		t.Error("Twins: no error")
	}
	// Modulate with a condition of the wrong width.
	m := &modulate{}
	if _, err := (&Builder{rng: seeded(1), condition: 4}).Build("x", m, []int{3}); err != nil {
		t.Fatal(err)
	}
	tp = grad.NewTape(grad.NoGrad())
	tp.SetCondition(tp.Const(random(t, seeded(1), 1, 7)))
	if m.Forward(tp, tp.Const(random(t, seeded(1), 1, 3))); tp.Err() == nil {
		t.Error("Modulate: no error")
	}
	// A message without links.
	msg := &message{size: 2, how: grad.SumOfLinks}
	if _, err := msg.Build(&Builder{rng: seeded(1), links: 2, linkValues: 2}, []int{3, 2}); err != nil {
		t.Fatal(err)
	}
	tp = grad.NewTape(grad.NoGrad())
	if msg.Forward(tp, tp.Const(random(t, seeded(1), 1, 3, 2))); tp.Err() == nil {
		t.Error("Message: no error")
	}
	// Links whose values do not fit.
	la := LinkAttention(1)
	if _, err := la.Build(&Builder{rng: seeded(1), links: 1, linkValues: 2}, []int{3, 2}); err != nil {
		t.Fatal(err)
	}
	tp = grad.NewTape(grad.NoGrad())
	tp.SetLinks(&grad.Links{Count: 1, From: []int32{0, 1, 2}, Values: []float32{1}, Size: 2})
	if la.Forward(tp, tp.Const(random(t, seeded(1), 1, 3, 2))); tp.Err() == nil {
		t.Error("LinkAttention: no error")
	}
}

// TestSmallActivations builds, saves and restores the activations that only
// other packages used.
func TestSmallActivations(t *testing.T) {
	for _, in := range [][]int{{4}, {2, 3, 3}} {
		layers := []Layer{Softplus(), Mish(), HardSwish(), PReLU(), Flatten(), Dense(2)}
		n, err := New(Config{Input: in, Layers: layers, Rand: seeded(1)})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := layers[3].Build(&Builder{}, in); !errors.Is(err, ErrBuilt) {
			t.Errorf("PReLU built twice: %v", err)
		}
		saved, err := n.Architecture()
		if err != nil {
			t.Fatal(err)
		}
		values := map[string][]float32{}
		for _, p := range n.Params() {
			values[p.Name] = p.Value.Data()
		}
		m, err := Restore(saved, func(name string, _ []int) ([]float32, error) { return values[name], nil })
		if err != nil {
			t.Fatal(err)
		}
		x := random(t, seeded(2), in...)
		a, err := n.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		b, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range a {
			if a[i] != b[i] {
				t.Errorf("input %v: restored %v, want %v", in, b, a)
				break
			}
		}
	}
}

func TestCTCLoss(t *testing.T) {
	tp := grad.NewTape()
	out := tp.Const(random(t, seeded(1), 1, 5, 3))
	tp.Track(out)
	loss := CTC(tp, out, data.Batch{Classes: []int{1, 2}})
	if err := tp.Err(); err != nil || !(loss.Item() > 0) {
		t.Errorf("loss %v, %v", loss.Item(), err)
	}
}

func TestRestoreBadInputs(t *testing.T) {
	for _, spec := range []string{
		`{"input":[3],"layers":[{"type":"inputs","layers":[{"type":"dense"}]}]}`,
		`{"input":[3],"layers":[{"type":"inputs","layers":[{"type":"input","shape":[3],"layers":[{"type":"nothing"}]}]}]}`,
	} {
		if _, err := Restore([]byte(spec), nil); err == nil {
			t.Errorf("%s: no error", spec)
		}
	}
}

func TestPredictBatchErrors(t *testing.T) {
	n, err := New(Config{Input: []int{2}, Layers: []Layer{Embedding(3, 2), Flatten(), Dense(2)}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	bad := must(tensor.FromSlice([]float32{1, 9}, 1, 2))
	if _, err := n.PredictBatch(bad); err == nil {
		t.Error("Network.PredictBatch: an unknown token was accepted")
	}
	p := n.NewPredictor()
	if _, err := p.PredictBatch(bad); err == nil {
		t.Error("Predictor.PredictBatch: an unknown token was accepted")
	}
	if _, err := p.PredictBatch(random(t, seeded(1), 1, 3)); err == nil {
		t.Error("Predictor.PredictBatch: a wrong shape was accepted")
	}
	// Many samples are divided into portions; one of them fails.
	many := make([]float32, 2*8192)
	for i := range many {
		many[i] = 9
	}
	n.parts(8192, false) // measures the work of a sample, as PredictBatch does on several cores
	if _, err := n.predictPortions(must(tensor.FromSlice(many, 8192, 2)), 2); err == nil {
		t.Error("predictPortions: an unknown token was accepted")
	}
	if !errors.Is(shapeError("x"), tensor.ErrShape) {
		t.Error("a shape error is no tensor.ErrShape")
	}
}

func TestCacheErrors(t *testing.T) {
	ctx := context.Background()
	set, err := data.Classification(random(t, seeded(2), 4, 3), []int{0, 1, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	n, err := New(Config{Input: []int{3}, Layers: []Layer{Dense(3), Dense(2)}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	if err := n.Freeze("0"); err != nil {
		t.Fatal(err)
	}
	if n.fixedLayers(nil) != 0 {
		t.Error("layers without specs are fixed")
	}
	// The validation data fails.
	if _, err := Fit(ctx, n, set, brokenData{set}, FitConfig{Epochs: 1, CacheFrozen: true}); err == nil {
		t.Error("broken validation data: no error")
	}
	// The data has the wrong shape.
	wide, err := data.Classification(random(t, seeded(2), 4, 5), []int{0, 1, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cacheLayers(ctx, n, 1, wide, 1); err == nil {
		t.Error("wrong shape: no error")
	}
	// The data returns fewer samples than asked for.
	if _, err := cacheLayers(ctx, n, 1, shortData{set, false}, 1); err == nil {
		t.Error("short batches: no error")
	}
	// No samples at all.
	if _, err := cacheLayers(ctx, n, 1, shortData{set, true}, 1); err == nil {
		t.Error("no samples: no error")
	}
	c, err := cacheLayers(ctx, n, 1, set, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Batch(nil); err == nil {
		t.Error("an empty batch: no error")
	}
	// The frozen layers fail for some values.
	e, err := New(Config{Input: []int{3}, Layers: []Layer{Embedding(3, 2), Flatten(), Dense(2)}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	tokens, err := data.Classification(must(tensor.FromSlice([]float32{0, 1, 2, 0, 1, 9}, 2, 3)), []int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cacheLayers(ctx, e, 1, tokens, 1); err == nil {
		t.Error("unknown tokens: no error")
	}
}

// shortData returns only the first sample of every batch, or claims to have none.
type shortData struct {
	data.Dataset
	empty bool
}

func (s shortData) Len() int {
	if s.empty {
		return 0
	}
	return s.Dataset.Len()
}

func (s shortData) Batch(indices []int) (data.Batch, error) { return s.Dataset.Batch(indices[:1]) }

// An epoch whose steps were all skipped has a training loss of NaN. A checkpoint
// must keep it, although JSON knows no NaN.
func TestCheckpointSkippedEpoch(t *testing.T) {
	x, err := tensor.FromRows([][]float64{{0, 0}, {0, 1}, {1, 0}, {math.NaN(), 1}})
	if err != nil {
		t.Fatal(err)
	}
	train, err := data.Classification(x, []int{0, 1, 1, 0})
	if err != nil {
		t.Fatal(err)
	}
	c := &storage{}
	cfg := FitConfig{Epochs: 2, BatchSize: 4, Checkpoint: c, Rand: seeded(1)}
	h, err := Fit(context.Background(), xorNet(t), train, xor(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(h.Epochs) != 2 || !math.IsNaN(h.Epochs[0].TrainLoss) {
		t.Fatalf("%+v", h)
	}
	// Going on from the checkpoint restores the NaN.
	cfg.Epochs = 3
	h, err = Fit(context.Background(), xorNet(t), train, xor(t), cfg)
	if err != nil || len(h.Epochs) != 3 || !math.IsNaN(h.Epochs[1].TrainLoss) {
		t.Errorf("%+v %v", h, err)
	}
	// A damaged list of epochs.
	c.state.Info = []byte(`{"history":{"epochs":[]},"epoch":1,"skipped_epochs":[3]}`)
	if _, err := Fit(context.Background(), xorNet(t), train, xor(t), cfg); !errors.Is(err, errCheckpoint) {
		t.Errorf("damaged checkpoint: %v", err)
	}
}

// TestRestoreFailingSource lets the source of the weights fail for every
// parameter in turn. Every nested layer must pass the error on.
func TestRestoreFailingSource(t *testing.T) {
	nets := []Config{
		{Input: []int{4, 6}, Layers: []Layer{
			Attention(2), SwiGLU(8), RMSNorm(), Residual(Dense(8)), LSTM(4, Bidirectional()), Flatten(), Dense(2),
		}},
		{Input: []int{3}, Layers: []Layer{Residual(Dense(5)), Dense(2)}},
	}
	for _, cfg := range nets {
		cfg.Rand = seeded(1)
		n, err := New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		saved, err := n.Architecture()
		if err != nil {
			t.Fatal(err)
		}
		values := map[string][]float32{}
		for _, p := range n.Params() {
			values[p.Name] = p.Value.Data()
		}
		gone := errors.New("gone")
		for k := range len(values) {
			calls := 0
			_, err := Restore(saved, func(name string, _ []int) ([]float32, error) {
				if calls++; calls > k {
					return nil, gone
				}
				return values[name], nil
			})
			if !errors.Is(err, gone) {
				t.Errorf("source fails after %d values: %v", k, err)
			}
		}
	}
}

func TestBuildErrors(t *testing.T) {
	for name, l := range map[string]Layer{
		"RMSNorm": RMSNorm(), "SwiGLU": SwiGLU(4), "Inputs": Inputs(Input{Shape: []int{2}}, Input{Shape: []int{1}}),
	} {
		if _, err := New(Config{Input: []int{3}, Layers: []Layer{l}}); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if _, err := New(Config{Input: []int{3}, Layers: []Layer{l}}); !errors.Is(err, ErrBuilt) {
			t.Errorf("%s built twice: %v", name, err)
		}
	}
	for name, cfg := range map[string]Config{
		"PixelSteps":    {Input: []int{3}, Layers: []Layer{PixelSteps()}},
		"ConvTranspose": {Input: []int{1, 4, 4}, Layers: []Layer{ConvTranspose(2, 3, Stride(0))}},
	} {
		if _, err := New(cfg); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	n, err := New(Config{Input: []int{3}, Layers: []Layer{Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	if err := n.AddLoRA(math.MaxInt/2, seeded(1)); err == nil {
		t.Error("LoRA with a huge rank: no error")
	}
	// A layer after the steps that remembers them.
	s := &Network{input: []int{3}, body: &sequential{layers: []Layer{Embedding(5, 4), LastStep(), Embedding(5, 2)}}}
	if _, err := s.NewStepper(); !errors.Is(err, ErrNoStepper) {
		t.Errorf("stepper: %v", err)
	}
	st := &Stepper{tape: grad.NewTape(grad.NoGrad())}
	if st.constant([]float32{1}, 2); st.tape.Err() == nil {
		t.Error("constant of the wrong size: no error")
	}
	tp := grad.NewTape(grad.NoGrad())
	if tensorOf(tp, 0); tp.Err() == nil {
		t.Error("tensorOf without values: no error")
	}
	// A layer of the user: the network cannot measure the cost of a sample.
	c, err := New(Config{Input: []int{3}, Layers: []Layer{custom{}, Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	if p := c.parts(64, true); p != 1 {
		t.Errorf("%d parts with a layer of the user", p)
	}
}

func TestLossEdges(t *testing.T) {
	// All class weights zero: the rows keep their values.
	w := []float32{1, 0, 0, 1}
	weigh(w, 2, []float64{0, 0}, 0)
	if w[0] != 0 || w[3] != 0 {
		t.Errorf("weights %v", w)
	}
	// MatchPairs with outputs of the wrong shape.
	tp := grad.NewTape(grad.NoGrad())
	if MatchPairs(1)(tp, tp.Const(random(t, seeded(1), 3, 3)), data.Batch{}); tp.Err() == nil {
		t.Error("MatchPairs: no error")
	}
	// The teacher fails.
	teacher, err := New(Config{Input: []int{2}, Layers: []Layer{Embedding(3, 2), Flatten(), Dense(2)}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	x := must(tensor.FromSlice([]float32{1, 9}, 1, 2))
	tp = grad.NewTape(grad.NoGrad())
	if Distill(teacher, 2, 0.5)(tp, tp.Const(random(t, seeded(1), 1, 2)), data.Batch{X: x, Classes: []int{0}}); tp.Err() == nil {
		t.Error("Distill: no error")
	}
}

func TestGraphEdges(t *testing.T) {
	// The value without samples comes first.
	n, err := New(Config{Input: []int{2, 3}, Layers: []Layer{Graph(
		Node{Op: "parameter", Dims: []int{3}, Values: []float32{1, 2, 3}}, Node{Op: "subtract", In: in(1, 0)},
	)}})
	if err != nil {
		t.Fatal(err)
	}
	x := random(t, seeded(1), 2, 3)
	y, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range y {
		if want := float32(i%3+1) - x.Data()[i]; math.Abs(float64(v-want)) > 1e-6 {
			t.Errorf("value %d: %v, want %v", i, v, want)
		}
	}
	if _, err := New(Config{Input: []int{1}, Layers: []Layer{Graph(
		Node{Op: "reshape", In: in(0), Dims: []int{}},
	)}}); err == nil || !strings.Contains(err.Error(), "nothing is left") {
		t.Errorf("a graph without a result: %v", err)
	}
	d, err := New(Config{Input: []int{2, 3}, Layers: []Layer{Graph(
		Node{Op: "parameter", Dims: []int{3}, Values: []float32{1, 2, 3}}, Node{Op: "subtract", In: in(0, 1)},
	)}})
	if err != nil {
		t.Fatal(err)
	}
	if y, err = d.Predict(x); err != nil {
		t.Fatal(err)
	}
	for i, v := range y {
		if want := x.Data()[i] - float32(i%3+1); math.Abs(float64(v-want)) > 1e-6 {
			t.Errorf("value %d: %v, want %v", i, v, want)
		}
	}
	r := &graphRun{t: failedTape()}
	v := r.t.Const(x)
	if got := r.compare(v, v, true); got != v {
		t.Error("compare after an error")
	}
}

// liar is a member of a team that receives broken data from the one that leads.
type liar struct{ shared []byte }

func (liar) Rank() int                                       { return 1 }
func (liar) Size() int                                       { return 2 }
func (liar) Part(n int) (lo, hi int)                         { return n / 2, n }
func (liar) Sum(context.Context, []float32, []float64) error { return nil }
func (l liar) Share(context.Context, []byte) ([]byte, error) { return l.shared, nil }
func (liar) Close() error                                    { return nil }

func TestTeamBrokenData(t *testing.T) {
	ctx := context.Background()
	n, err := New(Config{Input: []int{2}, Layers: []Layer{Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	broken := liar{[]byte{1, 2, 3}}
	if err := shareWeights(ctx, broken, n); !errors.Is(err, errTeam) {
		t.Errorf("weights: %v", err)
	}
	cfg := FitConfig{Team: broken}
	if err := (&run{}).shareStart(ctx, &cfg); err == nil {
		t.Error("start: no error")
	}
	if err := (&EpochStats{}).share(ctx, cfg); !errors.Is(err, errTeam) {
		t.Errorf("stats: %v", err)
	}
	r := received{&TrainingState{}}
	if s, err := r.Load(); s != r.state || err != nil || r.Save(nil) != nil {
		t.Error("received")
	}
}

// Training that stops early ends the preparation of batches that waits.
func TestPrefetchStops(t *testing.T) {
	set, err := data.Classification(random(t, seeded(2), 64, 2), make([]int, 64))
	if err != nil {
		t.Fatal(err)
	}
	h, err := Fit(context.Background(), xorNet(t), set, nil, FitConfig{
		Epochs: 1, BatchSize: 2, Prefetch: 1, Rand: seeded(1), OnStep: func(StepStats) bool { return false },
	})
	if err != nil || h.Stop != StopCallback {
		t.Errorf("%+v %v", h, err)
	}
}

// TestValidationTargetsDiffer gives batches whose targets have different shapes.
func TestValidationTargetsDiffer(t *testing.T) {
	metric := Metric{Name: "m", Value: func(*tensor.Tensor, data.Batch) (float64, error) { return 0, nil }}
	_, err := Fit(context.Background(), xorNet(t), xor(t), uneven{xor(t)}, FitConfig{Epochs: 1, BatchSize: 2, Metrics: []Metric{metric}, Rand: seeded(1)})
	if err == nil {
		t.Error("no error")
	}
}

// uneven adds targets of one value to the first batch and of two to the others.
type uneven struct{ data.Dataset }

func (u uneven) Batch(indices []int) (data.Batch, error) {
	b, err := u.Dataset.Batch(indices)
	if err != nil {
		return b, err
	}
	width := 1 + min(indices[0], 1)
	b.Y = must(tensor.New(len(indices), width))
	return b, nil
}
