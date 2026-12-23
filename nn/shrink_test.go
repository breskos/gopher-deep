package nn

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/tensor"
)

func zeros(n *Network) (zeros, all int) {
	for _, p := range n.Params() {
		if p.Value.Dims() > 1 {
			for _, w := range p.Value.Data() {
				all++
				if w == 0 {
					zeros++
				}
			}
		}
	}
	return zeros, all
}

func TestPruneAndKeepZeros(t *testing.T) {
	set, err := synth.SpiralSet(200, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	n := mustNew(t, []int{2}, Dense(64), ReLU(), Dense(64), ReLU(), Dense(3))
	cfg := FitConfig{Epochs: 60, LearningRate: 0.01, Rand: seeded(1)}
	if _, err := Fit(context.Background(), n, set, nil, cfg); err != nil {
		t.Fatal(err)
	}
	before, err := Evaluate(context.Background(), n, set)
	if err != nil {
		t.Fatal(err)
	}
	got, err := n.Prune(0.7)
	if err != nil {
		t.Fatal(err)
	}
	z, all := zeros(n)
	if z != got || math.Abs(float64(z)/float64(all)-0.7) > 0.01 {
		t.Errorf("%d zeros, %d reported, of %d", z, got, all)
	}
	for _, average := range []float64{0, 0.9} {
		cfg.Epochs, cfg.KeepZeros, cfg.WeightDecay, cfg.Average = 20, true, 1e-4, average
		if _, err := Fit(context.Background(), n, set, nil, cfg); err != nil {
			t.Fatal(err)
		}
		if after, _ := zeros(n); after < z {
			t.Errorf("only %d of %d zeros are left", after, z)
		}
	}
	after, err := Evaluate(context.Background(), n, set)
	if err != nil || after.Accuracy < before.Accuracy-0.03 {
		t.Errorf("accuracy %v before and %v after: %v", before.Accuracy, after.Accuracy, err)
	}
	cfg.KeepZeros = false
	if _, err := Fit(context.Background(), n, set, nil, cfg); err != nil {
		t.Fatal(err)
	}
	if after, _ := zeros(n); after > z/2 {
		t.Errorf("%d zeros without KeepZeros", after)
	}

	for _, bad := range []float64{-0.1, 1, math.NaN()} {
		if _, err := n.Prune(bad); err == nil {
			t.Errorf("no error for %v", bad)
		}
	}
	if z, err := n.Prune(0); err != nil || z != 0 {
		t.Errorf("nothing to prune: %d %v", z, err)
	}
	if err := n.Freeze(); err != nil {
		t.Fatal(err)
	}
	if _, err := n.Prune(0.5); err == nil {
		t.Error("no error for a frozen network")
	}
	if err := n.AddLoRA(1, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := n.Prune(0.5); !errors.Is(err, ErrLoRA) {
		t.Errorf("LoRA: %v", err)
	}
}

// A student that sees only the teacher learns its function, without classes.
func TestDistill(t *testing.T) {
	rng := seeded(3)
	teacher := mustNew(t, []int{4}, Dense(8), Tanh(), Dense(3))
	for _, p := range teacher.Params() { // clearer opinions
		for i := range p.Value.Data() {
			p.Value.Data()[i] *= 2
		}
	}
	x := random(t, rng, 500, 4)
	set, err := data.Regression(x, x)
	if err != nil {
		t.Fatal(err)
	}
	student := mustNew(t, []int{4}, Dense(12), Tanh(), Dense(3))
	if _, err := Fit(context.Background(), student, set, nil, FitConfig{Epochs: 60, LearningRate: 0.01, Loss: Distill(teacher, 2, 1), Rand: rng}); err != nil {
		t.Fatal(err)
	}
	test, same := random(t, rng, 300, 4), 0
	a, err := teacher.PredictBatch(test)
	if err != nil {
		t.Fatal(err)
	}
	b, err := student.PredictBatch(test)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 300 {
		if ArgMax(a.Data()[3*i:3*i+3]) == ArgMax(b.Data()[3*i:3*i+3]) {
			same++
		}
	}
	if same < 280 {
		t.Errorf("the student agrees in %d of 300 cases", same)
	}

	// Without the teacher, it is the cross-entropy.
	tape := grad.NewTape()
	out := tape.Const(b)
	classes := make([]int, 300)
	loss := Distill(teacher, 2, 0)(tape, out, data.Batch{X: test, Classes: classes})
	if want := tape.CrossEntropy(out, classes); tape.Err() != nil || math.Abs(loss.Item()-want.Item()) > 1e-5 {
		t.Errorf("loss %v, want %v: %v", loss.Item(), want.Item(), tape.Err())
	}
	wrong, _ := tensor.New(300, 2)
	for name, f := range map[string]func(t *grad.Tape) *grad.Var{
		"no teacher":  func(t *grad.Tape) *grad.Var { return Distill(nil, 2, 1)(t, t.Const(b), data.Batch{X: test}) },
		"temperature": func(t *grad.Tape) *grad.Var { return Distill(teacher, 0, 1)(t, t.Const(b), data.Batch{X: test}) },
		"share":       func(t *grad.Tape) *grad.Var { return Distill(teacher, 1, 2)(t, t.Const(b), data.Batch{X: test}) },
		"input":       func(t *grad.Tape) *grad.Var { return Distill(teacher, 1, 1)(t, t.Const(b), data.Batch{X: wrong}) },
		"outputs":     func(t *grad.Tape) *grad.Var { return Distill(teacher, 1, 1)(t, t.Const(wrong), data.Batch{X: test}) },
	} {
		tape := grad.NewTape()
		if f(tape); tape.Err() == nil {
			t.Errorf("%s: no error", name)
		}
	}
}
