package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestModulate(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 1))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	checkOp(t, "Modulate images", func(tp *Tape, v []*Var) *Var { return tp.Modulate(v[0], v[1], v[2]) }, p(2, 3, 2, 2), p(2, 3), p(2, 3))
	checkOp(t, "Modulate steps", func(tp *Tape, v []*Var) *Var { return tp.Modulate(v[0], v[1], v[2]) }, p(2, 4, 3), p(2, 3), p(2, 3))
	checkOp(t, "Modulate rows", func(tp *Tape, v []*Var) *Var { return tp.Modulate(v[0], v[1], v[2]) }, p(2, 3), p(2, 3), p(2, 3))
	// Constants need no gradients.
	for _, shape := range [][]int{{2, 3, 2, 2}, {2, 4, 3}} {
		x, _ := tensor.New(shape...)
		row, _ := tensor.New(2, 3)
		for _, tracked := range []int{0, 1, 2} {
			tape := NewTape()
			in := []*Var{tape.Const(x), tape.Const(row), tape.Const(row)}
			tape.Track(in[tracked])
			if err := tape.Backward(tape.Mean(tape.Modulate(in[0], in[1], in[2]))); err != nil {
				t.Error(err)
			}
		}
		tape := NewTape(NoGrad())
		if tape.Modulate(tape.Const(x), tape.Const(row), tape.Const(row)); tape.Err() != nil {
			t.Error(tape.Err())
		}
		if tape.Modulate(tape.Const(x), tape.Const(row), tape.Const(x)); !errors.Is(tape.Err(), ErrShape) {
			t.Errorf("got %v", tape.Err())
		}
		if tape.Modulate(tape.Const(x), tape.Const(row), tape.Const(row)) == nil {
			t.Error("a failed tape returns nil")
		}
	}
}

func TestNoise(t *testing.T) {
	tape := NewTape(Training(rand.New(rand.NewPCG(1, 1))))
	var sum, squares float64
	for _, v := range tape.Noise(100, 100).Data() {
		sum, squares = sum+float64(v), squares+float64(v)*float64(v)
	}
	if math.Abs(sum/1e4) > 0.04 || math.Abs(squares/1e4-1) > 0.05 {
		t.Errorf("mean %v, variance %v", sum/1e4, squares/1e4)
	}
	if tape.Noise(0); !errors.Is(tape.Err(), ErrShape) {
		t.Errorf("got %v", tape.Err())
	}
	if tape.Noise(3); tape.Err() == nil {
		t.Error("the error is gone")
	}
	if y := NewTape().Noise(2); !slices.Equal(y.Data(), []float32{0, 0}) {
		t.Errorf("noise %v without training", y.Data())
	}
}

// The condition reaches the inner tapes of Split and Recompute, and its gradient
// comes back.
func TestCondition(t *testing.T) {
	x, _ := tensor.New(12, 3)
	on, _ := tensor.New(12, 3)
	for i := range x.Data() {
		x.Data()[i], on.Data()[i] = float32(i%7)-3, float32(i%5)-2
	}
	run := func(parts int, again bool) []float32 {
		block := func(t *Tape, x *Var) *Var {
			return t.Modulate(x, t.Condition(), t.Scale(t.Condition(), 2))
		}
		inner := block
		if again {
			inner = func(t *Tape, x *Var) *Var { return t.Recompute(x, block) }
		}
		tape := NewTape(Workers(3))
		in, cond := tape.Const(x), tape.Const(on)
		tape.Track(in)
		tape.Track(cond)
		tape.SetCondition(cond)
		y := tape.Split(parts, in, inner)
		if err := tape.Backward(tape.Mean(tape.Mul(y, y))); err != nil {
			t.Fatal(err)
		}
		all := slices.Concat(y.Data(), in.Grad(), cond.Grad())
		if tape.Reset(); tape.Condition() != nil {
			t.Error("Reset keeps the condition")
		}
		return all
	}
	want := run(1, false)
	if !slices.ContainsFunc(want[72:], func(v float32) bool { return v != 0 }) {
		t.Error("the condition has no gradient")
	}
	for _, parts := range []int{1, 3} {
		for _, again := range []bool{false, true} {
			if got := run(parts, again); !slices.Equal(got, want) {
				t.Errorf("%d parts, again %v: another result", parts, again)
			}
		}
	}
}
