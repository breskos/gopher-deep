package grad

import (
	"errors"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestVolumes(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 2))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	one, half := [2]int{1, 1}, [2]int{2, 2}
	checkOp(t, "Conv3D", func(tp *Tape, v []*Var) *Var { return tp.Conv3D(v[0], v[1], v[2], one, one) }, p(2, 2, 4, 3, 4), p(3, 2, 3, 3, 3), p(3))
	checkOp(t, "Conv3D, many", func(tp *Tape, v []*Var) *Var { return tp.Conv3D(v[0], v[1], nil, half, [2]int{0, 1}) }, p(9, 1, 3, 3, 3), p(2, 1, 1, 3, 3))
	checkOp(t, "ConvTranspose3D", func(tp *Tape, v []*Var) *Var { return tp.ConvTranspose3D(v[0], v[1], v[2], half, [2]int{0, 0}) }, p(2, 2, 2, 2, 2), p(2, 3, 2, 2, 2), p(3))
	checkOp(t, "ConvTranspose3D without bias", func(tp *Tape, v []*Var) *Var {
		return tp.ConvTranspose3D(v[0], v[1], nil, [2]int{1, 2}, [2]int{0, 1})
	}, p(1, 2, 2, 2, 2), p(2, 2, 1, 4, 4))
	checkOp(t, "AvgPool3D", func(tp *Tape, v []*Var) *Var { return tp.AvgPool3D(v[0], 3, 2, 1) }, p(2, 2, 4, 5, 4))
	checkOp(t, "Upsample3D", func(tp *Tape, v []*Var) *Var { return tp.Upsample3D(v[0], 2) }, p(2, 2, 2, 1, 3))
	checkOp(t, "Modulate volumes", func(tp *Tape, v []*Var) *Var { return tp.Modulate(v[0], v[1], v[2]) }, p(2, 3, 2, 2, 1), p(2, 3), p(2, 3))

	// The largest value of every window, and its gradient at the right place.
	x, _ := tensor.New(1, 1, 4, 4, 4)
	for i := range x.Data() {
		x.Data()[i] = float32(i * 37 % 64)
	}
	tape := NewTape()
	in := tape.Const(x)
	tape.Track(in)
	y := tape.MaxPool3D(in, 2, 2, 0)
	if err := tape.Backward(tape.Mean(y)); err != nil {
		t.Fatal(err)
	}
	for o, got := range y.Data() {
		var want float32
		at := 0
		for k := range 8 {
			i := (2*(o/4)+k/4)*16 + (2*(o/2%2)+k/2%2)*4 + 2*(o%2) + k%2
			if v := x.Data()[i]; v >= want {
				want, at = v, i
			}
		}
		if got != want || in.Grad()[at] != 0.125 {
			t.Errorf("window %d: got %v with gradient %v, want %v", o, got, in.Grad()[at], want)
		}
	}
	plain := NewTape(NoGrad())
	if z := plain.MaxPool3D(plain.Const(x), 2, 2, 0); !slices.Equal(z.Data(), y.Data()) {
		t.Error("another result without gradients")
	}
}

// The result does not depend on the number of goroutines.
func TestVolumeWorkers(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	x, w, b := param(t, rng, 3, 2, 5, 6, 6), param(t, rng, 4, 2, 3, 3, 3), param(t, rng, 4)
	run := func(workers int) []float32 {
		for _, p := range []*Param{x, w, b} {
			p.ZeroGrad()
		}
		tape := NewTape(Workers(workers))
		one := [2]int{1, 1}
		y := tape.Conv3D(tape.Param(x), tape.Param(w), tape.Param(b), one, one)
		if err := tape.Backward(tape.Mean(tape.Mul(y, y))); err != nil {
			t.Fatal(err)
		}
		return slices.Concat(y.Data(), x.Grad.Data(), w.Grad.Data(), b.Grad.Data())
	}
	want := run(1)
	for _, workers := range []int{2, 7} {
		if !slices.Equal(run(workers), want) {
			t.Errorf("another result with %d workers", workers)
		}
	}
}

func TestVolumeErrors(t *testing.T) {
	x, _ := tensor.New(1, 2, 3, 3, 3)
	w, _ := tensor.New(2, 2, 3, 3, 3)
	flat, _ := tensor.New(2, 2)
	one, none := [2]int{1, 1}, [2]int{}
	for name, op := range map[string]func(tp *Tape) *Var{
		"stride":     func(tp *Tape) *Var { return tp.Conv3D(tp.Const(x), tp.Const(w), nil, none, none) },
		"shape":      func(tp *Tape) *Var { return tp.Conv3D(tp.Const(flat), tp.Const(w), nil, one, none) },
		"bias":       func(tp *Tape) *Var { return tp.Conv3D(tp.Const(x), tp.Const(w), tp.Const(flat), one, none) },
		"transposed": func(tp *Tape) *Var { return tp.ConvTranspose3D(tp.Const(x), tp.Const(w), nil, one, [2]int{3, 3}) },
		"max pool":   func(tp *Tape) *Var { return tp.MaxPool3D(tp.Const(flat), 2, 2, 0) },
		"avg pool": func(tp *Tape) *Var {
			return tp.AvgPool3D(tp.Reshape(tp.Const(x), 1, 1, 6, 9), 7, 1, 0)
		},
		"few layers": func(tp *Tape) *Var { return tp.AvgPool3D(tp.Reshape(tp.Const(x), 1, 2, 3, 9), 3, 1, 0) },
		"upsample":   func(tp *Tape) *Var { return tp.Upsample3D(tp.Const(x), 0) },
	} {
		tape := NewTape()
		op(tape)
		if !errors.Is(tape.Err(), ErrShape) && !errors.Is(tape.Err(), ErrValue) {
			t.Errorf("%s: got %v", name, tape.Err())
		}
		if op(tape) == nil {
			t.Errorf("%s: a failed tape returns nil", name)
		}
	}
}
