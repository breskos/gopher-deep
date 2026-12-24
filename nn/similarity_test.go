package nn

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// lossSlope compares the gradient of a loss with a numerical one.
func lossSlope(t *testing.T, name string, loss Loss, x *tensor.Tensor, b data.Batch) {
	t.Helper()
	p := grad.NewParam("x", x)
	value := func() float64 {
		tape := grad.NewTape(grad.NoGrad())
		return loss(tape, tape.Param(p), b).Item()
	}
	tape := grad.NewTape()
	if err := tape.Backward(loss(tape, tape.Param(p), b)); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	const step = 3e-3
	for i, v := range x.Data() {
		x.Data()[i] = v + step
		up := value()
		x.Data()[i] = v - step
		down := value()
		x.Data()[i] = v
		if num := (up - down) / (2 * step); math.Abs(num-float64(p.Grad.Data()[i])) > 1e-2*max(1, math.Abs(num)) {
			t.Errorf("%s: value %d: gradient %v, numerically %v", name, i, p.Grad.Data()[i], num)
		}
	}
}

func TestLossGradients(t *testing.T) {
	classes := []int{0, 1, 0, 2, 1, -1}
	y := random(t, seeded(5), 6, 1)
	for name, c := range map[string]struct {
		loss  Loss
		shape []int
		b     data.Batch
	}{
		"contrastive": {Contrastive(0.5), []int{6, 4}, data.Batch{Classes: classes}},
		"views":       {Contrastive(0.5), []int{3, 2, 4}, data.Batch{}},
		"pairs":       {MatchPairs(0.5), []int{6, 2, 4}, data.Batch{}},
		"pairs2":      {MatchPairs(0.5), []int{6, 2, 4}, data.Batch{Classes: classes}},
		"triplet":     {Triplet(0.5), []int{6, 4}, data.Batch{Classes: classes}},
		"quantiles":   {Quantiles(0.2, 0.8), []int{6, 2}, data.Batch{Y: y}},
		"gaussian":    {Gaussian, []int{6, 2}, data.Batch{Y: y}},
		"focal":       {Focal(2), []int{6, 3}, data.Batch{Classes: classes}},
		"dice":        {Dice, []int{6, 3}, data.Batch{Classes: classes}},
		"combined":    {Combine(CrossEntropy, Dice), []int{2, 3, 3}, data.Batch{Classes: classes}},
	} {
		// Always the same values: Triplet jumps where another sample becomes the nearest one,
		// and there is no slope at such a place.
		lossSlope(t, name, c.loss, random(t, seeded(6), c.shape...), c.b)
	}
}

func lossOf(t *testing.T, loss Loss, x *tensor.Tensor, b data.Batch) (float64, error) {
	t.Helper()
	tape := grad.NewTape(grad.NoGrad())
	l := loss(tape, tape.Const(x), b)
	return l.Item(), tape.Err()
}

func TestLossValues(t *testing.T) {
	x := random(t, seeded(6), 6, 3)
	b := data.Batch{Classes: []int{0, 1, 2, 2, -1, 0}}
	want, _ := lossOf(t, CrossEntropy, x, b)
	if got, err := lossOf(t, Focal(0), x, b); err != nil || math.Abs(got-want) > 1e-6 {
		t.Errorf("focal without gamma %v, cross-entropy %v, %v", got, want, err)
	}
	// Perfect areas.
	sure, _ := tensor.FromSlice([]float32{50, 0, 0, 0, 50, 0, 50, 0, 0}, 3, 3)
	if got, err := lossOf(t, Dice, sure, data.Batch{Classes: []int{0, 1, 0}}); err != nil || math.Abs(got) > 1e-5 {
		t.Errorf("dice of a perfect result: %v %v", got, err)
	}
	if got, err := lossOf(t, Dice, sure, data.Batch{Classes: []int{1, 0, 1}}); err != nil || got < 0.99 {
		t.Errorf("dice of a wrong result: %v %v", got, err)
	}
	// Nothing to learn from.
	for name, l := range map[string]Loss{"dice": Dice, "focal": Focal(1), "triplet": Triplet(1), "contrastive": Contrastive(1)} {
		if got, err := lossOf(t, l, sure, data.Batch{Classes: []int{-1, -1, -1}}); err != nil || got != 0 {
			t.Errorf("%s without classes: %v %v", name, got, err)
		}
	}
	// The normal distribution with deviation 1 around the target.
	y, _ := tensor.FromSlice([]float32{2}, 1, 1)
	pair, _ := tensor.FromSlice([]float32{3, 0}, 1, 2)
	if got, _ := lossOf(t, Gaussian, pair, data.Batch{Y: y}); got != 0.5 {
		t.Errorf("gaussian %v, want 0.5", got)
	}
}

func TestLossErrors(t *testing.T) {
	x, one := random(t, seeded(1), 4, 2), random(t, seeded(1), 4)
	classes := data.Batch{Classes: []int{0, 1, 0, 1}}
	for name, c := range map[string]struct {
		loss Loss
		x    *tensor.Tensor
		b    data.Batch
	}{
		"temperature":  {Contrastive(0), x, classes},
		"temperature2": {MatchPairs(math.Inf(1)), random(t, seeded(1), 4, 2, 2), classes},
		"one row":      {MatchPairs(1), x, classes},
		"single":       {Contrastive(1), one, classes},
		"count":        {Contrastive(1), x, data.Batch{Classes: []int{1}}},
		"margin":       {Triplet(0), x, classes},
		"quantiles":    {Quantiles(0.5), x, classes},
		"levels":       {Quantiles(), x, data.Batch{Y: one}},
		"gaussian":     {Gaussian, x, classes},
		"gamma":        {Focal(-1), x, classes},
		"focal":        {Focal(1), x, data.Batch{Classes: []int{0, 0, 0, 5}}},
		"dice":         {Dice, x, data.Batch{Classes: []int{0}}},
		"combine":      {Combine(), x, classes},
		"combine nil":  {Combine(Dice, nil), x, classes},
	} {
		if _, err := lossOf(t, c.loss, c.x, c.b); err == nil {
			t.Errorf("%s: no error", name)
		}
		// A tape that has failed keeps its error.
		tape := grad.NewTape()
		own := errors.New("own")
		if c.loss(tape, tape.Fail(own), c.b); !errors.Is(tape.Err(), own) {
			t.Errorf("%s: %v", name, tape.Err())
		}
	}
}

func TestTowers(t *testing.T) {
	n := mustNew(t, []int{5},
		Towers(Input{[]int{3}, []Layer{Dense(4), ReLU()}}, Input{[]int{2}, []Layer{Dense(4)}}), UnitLength())
	x := row(t, 1, 2, 3, 4, 5)
	y, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	checkRestore(t, n, x)
	for i, in := range [][]float32{{1, 2, 3}, {4, 5}} {
		tower, err := n.Tower(i)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := tower.Architecture(); err != nil {
			t.Error(err)
		}
		got, err := tower.Predict(row(t, in...))
		if err != nil {
			t.Fatal(err)
		}
		var size float64
		for _, v := range got {
			size += float64(v) * float64(v)
		}
		for k, v := range got {
			if math.Abs(float64(v)/math.Sqrt(size)-float64(y[4*i+k])) > 1e-5 {
				t.Fatalf("tower %d: %v, in the network %v", i, got, y[4*i:4*i+4])
			}
		}
	}
	rating := mustNew(t, []int{4}, Towers(Input{Shape: []int{2}}, Input{Shape: []int{2}}), Dot())
	if y, err := rating.Predict(row(t, 1, 2, 3, 4)); err != nil || math.Abs(float64(y[0])-11) > 1e-5 {
		t.Errorf("dot %v %v", y, err)
	}
	if tower, err := rating.Tower(1); err != nil || tower.NumParams() != 0 {
		t.Errorf("tower without layers: %v %v", tower, err)
	}
	checkRestore(t, rating, row(t, 1, 2, 3, 4))
}

func TestTwins(t *testing.T) {
	n := mustNew(t, []int{2, 1, 6, 6}, Twins(Conv(3, 3), BatchNorm(), Flatten(), Dense(4)))
	x := random(t, seeded(3), 2, 1, 6, 6)
	checkRestore(t, n, x)
	y, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	tower, err := n.Tower(0)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 2 {
		one, _ := x.Row(i)
		if got, err := tower.Predict(one); err != nil || !near(got, y[4*i:4*i+4], 1e-5) {
			t.Errorf("thing %d: %v, want %v, %v", i, got, y[4*i:4*i+4], err)
		}
	}
	// BatchNorm sees twice as many samples as the batch has.
	set, err := data.Regression(random(t, seeded(3), 16, 2, 1, 6, 6), random(t, seeded(4), 16, 8))
	if err != nil {
		t.Fatal(err)
	}
	var first []float32
	for _, shards := range []int{1, 4} {
		n := mustNew(t, []int{2, 1, 6, 6}, Twins(Conv(3, 3), BatchNorm(), Flatten(), Dense(4)))
		if _, err := Fit(context.Background(), n, set, nil, FitConfig{Epochs: 5, Shards: shards, Optimizer: SGD(), LearningRate: 0.05, Rand: seeded(1)}); err != nil {
			t.Fatal(err)
		}
		y, _ := n.Predict(x)
		if y = slices.Clone(y); first == nil {
			first = y
		} else if !near(y, first, 1e-5) {
			t.Errorf("%d shards: %v, want %v", shards, y, first)
		}
	}
}

func TestSimilarityErrors(t *testing.T) {
	for name, layers := range map[string][]Layer{
		"lengths":    {Towers(Input{Shape: []int{1}}, Input{Shape: []int{3}})},
		"no towers":  {Towers()},
		"wrong size": {Towers(Input{Shape: []int{1}}, Input{Shape: []int{1}})},
		"flat twins": {Twins(Dense(2))},
		"dot":        {Dot()},
		"empty":      {Recompute()},
	} {
		if _, err := New(Config{Input: []int{4}, Layers: layers}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	plain, twins := mustNew(t, []int{4}, Dense(2)), mustNew(t, []int{2, 4}, Twins(Dense(2)))
	towers := mustNew(t, []int{2}, Towers(Input{Shape: []int{1}}, Input{Shape: []int{1}}))
	for name, f := range map[string]func() (*Network, error){
		"plain": func() (*Network, error) { return plain.Tower(0) },
		"twins": func() (*Network, error) { return twins.Tower(1) },
		"tower": func() (*Network, error) { return towers.Tower(-1) },
		"custom": func() (*Network, error) {
			return mustNew(t, []int{2, 4}, Twins(struct{ Layer }{Dense(3)})).Tower(0)
		},
		"lora": func() (*Network, error) {
			n := mustNew(t, []int{2, 4}, Twins(Dense(3)))
			if err := n.AddLoRA(1, seeded(1)); err != nil {
				t.Fatal(err)
			}
			return n.Tower(0)
		},
	} {
		if _, err := f(); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestRecomputeLayer(t *testing.T) {
	set := xor(t)
	var want []float32
	for _, recompute := range []bool{false, true} {
		block := []Layer{Dense(8), Tanh(), LayerNorm()}
		if recompute {
			block = []Layer{Recompute(block...)}
		}
		n := mustNew(t, []int{2}, append(block, Dense(2))...)
		if _, err := Fit(context.Background(), n, set, nil, FitConfig{Epochs: 20, Rand: seeded(1)}); err != nil {
			t.Fatal(err)
		}
		y, err := n.Predict(row(t, 0, 1))
		if err != nil {
			t.Fatal(err)
		}
		if recompute {
			checkRestore(t, n, row(t, 0, 1))
			if !slices.Equal(y, want) {
				t.Errorf("%v, without recomputing %v", y, want)
			}
		}
		want = slices.Clone(y)
	}
}

func TestNewOptimizers(t *testing.T) {
	for name, cfg := range map[string]FitConfig{
		"lion": {Optimizer: Lion(0.9, 0.99), LearningRate: 0.005},
		"lamb": {Optimizer: LAMB(), LearningRate: 0.02},
		"muon": {Optimizer: Muon(), LearningRate: 0.01},
	} {
		n := xorNet(t)
		cfg.Epochs, cfg.Rand = 400, seeded(2)
		if _, err := Fit(context.Background(), n, xor(t), nil, cfg); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if e, err := Evaluate(context.Background(), n, xor(t)); err != nil || e.Accuracy != 1 || e.Loss > 0.1 {
			t.Errorf("%s: %+v %v", name, e, err)
		}
		if _, ok := cfg.Optimizer.(StatefulOptimizer); !ok {
			t.Errorf("%s cannot be saved in a checkpoint", name)
		}
	}
	w := []float32{1, 1, 1}
	Lion(0.9, 0.99).Step(0, w, []float32{5, 0, -1}, 0.1)
	if !near(w, []float32{0.9, 1, 1.1}, 1e-6) {
		t.Errorf("lion %v", w)
	}
}

func TestTrainer(t *testing.T) {
	set := xor(t)
	b, err := set.Batch([]int{0, 1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	n := xorNet(t)
	tr, err := NewTrainer(n, FitConfig{LearningRate: 0.02, Average: 0.9, KeepZeros: true, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	loss := func(tape *grad.Tape) *grad.Var {
		return tape.CrossEntropy(tr.Forward(tape, tape.Const(b.X)), b.Classes)
	}
	var s StepStats
	for range 400 {
		if s, err = tr.Step(loss); err != nil {
			t.Fatal(err)
		}
	}
	if s.Loss > 0.05 || s.Step != 399 || s.LearningRate != 0.02 || s.GradNorm == 0 {
		t.Errorf("%+v", s)
	}
	before := slices.Clone(n.Params()[0].Value.Data())
	tr.SwapAverage()
	if slices.Equal(before, n.Params()[0].Value.Data()) {
		t.Error("the average is the same as the weights")
	}
	tr.SwapAverage()
	if err := tr.SetLearningRate(0); err != nil {
		t.Error(err)
	}
	if _, err := tr.Step(loss); err != nil || !slices.Equal(before, n.Params()[0].Value.Data()) {
		t.Error("a learning rate of zero must not change anything", err)
	}
	if err := tr.SetLearningRate(math.NaN()); err == nil {
		t.Error("NaN must be an error")
	}
	if s, err := tr.Step(func(tape *grad.Tape) *grad.Var { return tape.Scale(loss(tape), math.Inf(1)) }); err != nil || !s.Skipped {
		t.Errorf("an infinite loss must be skipped: %+v %v", s, err)
	}
	if _, err := tr.Step(nil); err == nil {
		t.Error("nil loss")
	}
	if _, err := tr.Step(func(tape *grad.Tape) *grad.Var { return tape.Const(b.X) }); err == nil || !strings.Contains(err.Error(), "single value") {
		t.Error("a loss of many values", err)
	}
	if _, err := NewTrainer(nil, FitConfig{}); err == nil {
		t.Error("nil network")
	}
	if _, err := NewTrainer(n, FitConfig{LearningRate: -1}); err == nil {
		t.Error("negative rate")
	}
}
