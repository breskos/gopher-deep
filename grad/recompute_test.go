package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestRecompute(t *testing.T) {
	x, _ := tensor.New(12, 3)
	for i := range x.Data() {
		x.Data()[i] = float32(i*i%7) - 3
	}
	run := func(again bool, parts int) []float32 {
		n := newSplitNet(t, 0)
		block := n.forward
		if again {
			block = func(t *Tape, x *Var) *Var {
				return t.Recompute(x, func(t *Tape, x *Var) *Var { return t.Recompute(x, n.forward) }) // also nested
			}
		}
		tape := NewTape(Training(rand.New(rand.NewPCG(1, 1))), Workers(3))
		in := tape.Const(x)
		tape.Track(in)
		y := tape.Split(parts, in, block)
		if err := tape.Backward(tape.Mean(tape.Mul(y, y))); err != nil {
			t.Fatal(err)
		}
		all := append(slices.Clone(y.Data()), in.Grad()...)
		for _, p := range n.values() {
			if p.Buffer {
				all = append(all, p.Value.Data()...)
			} else {
				all = append(all, p.Grad.Data()...)
			}
		}
		return all
	}
	for _, parts := range []int{1, 4} {
		if want, got := run(false, parts), run(true, parts); !slices.Equal(got, want) {
			t.Errorf("%d parts: %v, want %v", parts, got, want)
		}
	}
}

// Dropout must leave out the same values both times.
func TestRecomputeDropout(t *testing.T) {
	w := NewParam("w", mustTensor(t, 1, 1000))
	for i := range w.Value.Data() {
		w.Value.Data()[i] = 1
	}
	tape := NewTape(Training(rand.New(rand.NewPCG(1, 1))))
	x, _ := tensor.New(1, 1000)
	y := tape.Recompute(tape.Const(x), func(t *Tape, x *Var) *Var {
		return t.Dropout(t.Add(x, t.Param(w)), 0.5)
	})
	if err := tape.Backward(tape.Sum(y)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Data(), w.Grad.Data()) {
		t.Error("other values were left out for the gradients")
	}
}

func TestRecomputeErrors(t *testing.T) {
	x := mustTensor(t, 2, 3)
	own := errors.New("own")
	tape := NewTape()
	if tape.Recompute(tape.Const(x), func(t *Tape, _ *Var) *Var { return t.Fail(own) }); !errors.Is(tape.Err(), own) {
		t.Error(tape.Err())
	}
	if tape.Recompute(nil, nil); !errors.Is(tape.Err(), own) {
		t.Error(tape.Err())
	}
	tape.Reset()
	if tape.Recompute(tape.Const(x), func(*Tape, *Var) *Var { return nil }); !errors.Is(tape.Err(), ErrVar) {
		t.Error(tape.Err())
	}
	tape.Reset()
	calls := 0
	y := tape.Recompute(tape.Const(x), func(t *Tape, x *Var) *Var {
		if calls++; calls == 2 {
			return t.Sum(x)
		}
		return x
	})
	if err := tape.Backward(tape.Sum(y)); !errors.Is(err, ErrValue) {
		t.Errorf("a function that changes: %v", err)
	}
	free := NewTape(NoGrad())
	if y := free.Recompute(free.Const(x), func(_ *Tape, x *Var) *Var { return x }); y.Dim(1) != 3 {
		t.Error("prediction")
	}
}

func mustTensor(t *testing.T, shape ...int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(shape...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func TestQuantiles(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	want := param(t, rng, 5)
	checkOp(t, "Quantiles", func(tp *Tape, v []*Var) *Var { return tp.Quantiles(v[0], tp.Const(want.Value), 0.1, 0.5, 0.9) }, param(t, rng, 5, 3))
	checkOp(t, "AddScalar", func(tp *Tape, v []*Var) *Var { return tp.AddScalar(v[0], 3) }, param(t, rng, 5, 3))

	// Constants that minimize the loss are the quantiles of the targets.
	x, y := NewParam("x", mustTensor(t, 1, 2)), mustTensor(t, 1)
	for range 40000 {
		y.Data()[0] = float32(rng.NormFloat64())
		x.ZeroGrad()
		tape := NewTape()
		if err := tape.Backward(tape.Quantiles(tape.Param(x), tape.Const(y), 0.1, 0.9)); err != nil {
			t.Fatal(err)
		}
		for i, g := range x.Grad.Data() {
			x.Value.Data()[i] -= 0.01 * g
		}
	}
	if v := x.Value.Data(); math.Abs(float64(v[0])+1.28) > 0.15 || math.Abs(float64(v[1])-1.28) > 0.15 {
		t.Errorf("quantiles %v, want ±1.28", v)
	}
	for _, levels := range [][]float64{nil, {0}, {1}, {0.5}} {
		tape := NewTape()
		if tape.Quantiles(tape.Param(x), tape.Const(y), levels...); tape.Err() == nil {
			t.Errorf("levels %v must be an error", levels)
		}
		if tape.Quantiles(nil, nil); tape.Err() == nil {
			t.Error("a failed tape stays failed")
		}
		if tape.AddScalar(nil, 1); tape.Err() == nil {
			t.Error("a failed tape stays failed")
		}
	}
	free := NewTape(NoGrad())
	free.AddScalar(free.Quantiles(free.Param(x), free.Const(y), 0.1, 0.9), 1)
	if free.Err() != nil {
		t.Error(free.Err())
	}
}
