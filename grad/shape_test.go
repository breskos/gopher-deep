package grad

import (
	"errors"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestShapeOperations(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 1))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	type vars = []*Var
	checkOp(t, "Concat", func(tp *Tape, v vars) *Var { return tp.Concat(1, v[0], v[1], v[0]) }, p(2, 3, 2), p(2, 1, 2))
	checkOp(t, "Concat, last", func(tp *Tape, v vars) *Var { return tp.Concat(-1, v...) }, p(2, 3), p(2, 1))
	checkOp(t, "Slice", func(tp *Tape, v vars) *Var { return tp.Slice(v[0], 1, 1, 3) }, p(2, 4, 3))
	checkOp(t, "Transpose", func(tp *Tape, v vars) *Var { return tp.Transpose(v[0], -1, 0) }, p(2, 3, 4))
	checkOp(t, "Transpose, inner", func(tp *Tape, v vars) *Var { return tp.Transpose(v[0], 1, 2) }, p(2, 3, 4, 2))
	checkOp(t, "MaxLast", func(tp *Tape, v vars) *Var { return tp.MaxLast(v[0], 2) }, p(3, 2, 4))
	checkOp(t, "Abs", func(tp *Tape, v vars) *Var { return tp.Abs(v[0]) }, p(6))
	checkOp(t, "Erf", func(tp *Tape, v vars) *Var { return tp.Erf(v[0]) }, p(6))
	checkOp(t, "SiLU", func(tp *Tape, v vars) *Var { return tp.SiLU(v[0]) }, p(6))
	checkOp(t, "LeakyReLU", func(tp *Tape, v vars) *Var { return tp.LeakyReLU(v[0], 0.1) }, p(6))
	checkOp(t, "Softplus", func(tp *Tape, v vars) *Var { return tp.Softplus(v[0]) }, p(6))
	checkOp(t, "Mish", func(tp *Tape, v vars) *Var { return tp.Mish(v[0]) }, p(6))
	checkOp(t, "HardSwish", func(tp *Tape, v vars) *Var { return tp.HardSwish(tp.Scale(v[0], 3)) }, p(9))
	checkOp(t, "PReLU, channels", func(tp *Tape, v vars) *Var { return tp.PReLU(v[0], v[1], 1) }, p(2, 3, 2, 2), p(3))
	checkOp(t, "PReLU, values", func(tp *Tape, v vars) *Var { return tp.PReLU(tp.AddScalar(v[0], 0.05), v[1], -1) }, p(4, 3), p(3))
	checkOp(t, "PReLU, one", func(tp *Tape, v vars) *Var { return tp.PReLU(v[0], v[1], 0) }, p(4, 3), p(1))
	checkOp(t, "TopK", func(tp *Tape, v vars) *Var { y, _ := tp.TopK(v[0], 2); return y }, p(3, 5))
	checkOp(t, "Pow", func(tp *Tape, v vars) *Var { return tp.Pow(v[0], 3) }, p(6))
	checkOp(t, "Pow 0", func(tp *Tape, v vars) *Var { return tp.Pow(v[0], 0) }, p(6))
	checkOp(t, "Clamp", func(tp *Tape, v vars) *Var { return tp.Clamp(v[0], -0.5, 0.5) }, p(6))
	want := p(3, 4)
	for i, v := range want.Value.Data() {
		want.Value.Data()[i] = v * v
	}
	checkOp(t, "SoftCrossEntropy", func(tp *Tape, v vars) *Var { return tp.SoftCrossEntropy(v[0], tp.Const(want.Value)) }, p(3, 4))
	checkOp(t, "BinaryCrossEntropy", func(tp *Tape, v vars) *Var { return tp.BinaryCrossEntropy(v[0], tp.Const(want.Value)) }, p(3, 4))
	checkOp(t, "Huber", func(tp *Tape, v vars) *Var { return tp.Huber(v[0], tp.Const(want.Value), 0.8) }, p(3, 4))

	x := tensorOf(2, 3)
	copy(x.Data(), []float32{1, 2, 3, 4, 5, 6})
	tp := NewTape(NoGrad())
	if y := tp.Transpose(tp.Const(x), 0, 1); !slices.Equal(y.Data(), []float32{1, 4, 2, 5, 3, 6}) || !slices.Equal(y.Shape(), []int{3, 2}) {
		t.Errorf("Transpose: %v %v", y.Shape(), y.Data())
	}
	if y := tp.Concat(0, tp.Const(x), tp.Slice(tp.Const(x), 0, 1, 2)); !slices.Equal(y.Data(), []float32{1, 2, 3, 4, 5, 6, 4, 5, 6}) {
		t.Errorf("Concat: %v", y.Data())
	}
}

func TestShapeErrors(t *testing.T) {
	a, b := tensorOf(2, 3), tensorOf(3, 2)
	for name, f := range map[string]func(tp *Tape) *Var{
		"Concat shapes":    func(tp *Tape) *Var { return tp.Concat(0, tp.Const(a), tp.Const(b)) },
		"Concat nothing":   func(tp *Tape) *Var { return tp.Concat(0) },
		"Concat dimension": func(tp *Tape) *Var { return tp.Concat(2, tp.Const(a)) },
		"Slice range":      func(tp *Tape) *Var { return tp.Slice(tp.Const(a), 0, 1, 3) },
		"Slice dimension":  func(tp *Tape) *Var { return tp.Slice(tp.Const(a), -3, 0, 1) },
		"Transpose":        func(tp *Tape) *Var { return tp.Transpose(tp.Const(a), 0, 2) },
		"PReLU slopes":     func(tp *Tape) *Var { return tp.PReLU(tp.Const(a), tp.Const(a), 1) },
		"PReLU dimension":  func(tp *Tape) *Var { return tp.PReLU(tp.Const(a), tp.Const(a), 5) },
		"PReLU nil":        func(tp *Tape) *Var { return tp.PReLU(tp.Const(a), nil, 0) },
		"TopK":             func(tp *Tape) *Var { y, _ := tp.TopK(tp.Const(a), 99); return y },
		"TopK nil":         func(tp *Tape) *Var { y, _ := tp.TopK(nil, 1); return y },
		"MaxLast":          func(tp *Tape) *Var { return tp.MaxLast(tp.Const(a), 2) },
		"Clamp":            func(tp *Tape) *Var { return tp.Clamp(tp.Const(a), 1, 0) },
		"Huber delta":      func(tp *Tape) *Var { return tp.Huber(tp.Const(a), tp.Const(a), 0) },
		"targets":          func(tp *Tape) *Var { return tp.BinaryCrossEntropy(tp.Const(a), tp.Const(b)) },
		"failed tape":      func(tp *Tape) *Var { return tp.Pow(tp.LeakyReLU(nil, 1), 2) },
	} {
		tp := NewTape()
		if f(tp); tp.Err() == nil || !errors.Is(tp.Err(), ErrShape) && !errors.Is(tp.Err(), ErrValue) && !errors.Is(tp.Err(), ErrVar) {
			t.Errorf("%s: %v", name, tp.Err())
		}
	}
}
