package grad

import (
	"errors"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestArrange(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 1))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	type vars = []*Var
	checkOp(t, "Expand", func(tp *Tape, v vars) *Var { return tp.Expand(v[0], 2, 3, 4) }, p(3, 1))
	checkOp(t, "Expand, middle", func(tp *Tape, v vars) *Var { return tp.Expand(v[0], 2, 3, 2) }, p(2, 1, 2))
	checkOp(t, "Expand, same", func(tp *Tape, v vars) *Var { return tp.Expand(v[0], 2, 3) }, p(2, 3))
	checkOp(t, "Permute", func(tp *Tape, v vars) *Var { return tp.Permute(v[0], 2, 0, 3, 1) }, p(2, 3, 4, 2))
	checkOp(t, "Permute, last stays", func(tp *Tape, v vars) *Var { return tp.Permute(v[0], 1, 0, 2) }, p(2, 3, 4))
	checkOp(t, "Select", func(tp *Tape, v vars) *Var { return tp.Select(v[0], -2, 2, 0, 2) }, p(2, 3, 2))

	x := tensorOf(2, 3)
	copy(x.Data(), []float32{1, 2, 3, 4, 5, 6})
	tp := NewTape(NoGrad())
	v := tp.Const(x)
	for name, c := range map[string]struct {
		got  *Var
		want []float32
	}{
		"Permute": {tp.Permute(v, 1, 0), []float32{1, 4, 2, 5, 3, 6}},
		"Expand":  {tp.Expand(tp.Slice(v, 1, 0, 1), 2, 2, 2), []float32{1, 1, 4, 4, 1, 1, 4, 4}},
		"Select":  {tp.Select(v, 1, 2, 2, 0), []float32{3, 3, 1, 6, 6, 4}},
		"scalar":  {tp.Expand(tp.Sum(v), 3), []float32{21, 21, 21}},
	} {
		if !slices.Equal(c.got.Data(), c.want) {
			t.Errorf("%s: %v, want %v", name, c.got.Data(), c.want)
		}
	}
	for name, f := range map[string]func(tp *Tape) *Var{
		"Expand smaller":   func(tp *Tape) *Var { return tp.Expand(tp.Const(x), 3) },
		"Expand 3 to 4":    func(tp *Tape) *Var { return tp.Expand(tp.Const(x), 2, 4) },
		"Permute twice":    func(tp *Tape) *Var { return tp.Permute(tp.Const(x), 1, 1) },
		"Permute too few":  func(tp *Tape) *Var { return tp.Permute(tp.Const(x), 0) },
		"Select nothing":   func(tp *Tape) *Var { return tp.Select(tp.Const(x), 0) },
		"Select outside":   func(tp *Tape) *Var { return tp.Select(tp.Const(x), 0, 2) },
		"Select dimension": func(tp *Tape) *Var { return tp.Select(tp.Const(x), 2, 0) },
	} {
		tp := NewTape()
		f(tp)
		if err := tp.Err(); !errors.Is(err, ErrShape) && !errors.Is(err, ErrValue) {
			t.Errorf("%s: %v", name, err)
		}
		// Everything after an error does nothing.
		if y := tp.Select(tp.Permute(tp.Expand(tp.Const(x), 2, 3), 1, 0), 0, 0); y.Data() != nil {
			t.Errorf("%s: a failed tape computes", name)
		}
	}
}
