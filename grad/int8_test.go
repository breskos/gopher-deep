package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestInt8(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	dense, bias, filters := param(t, rng, 20, 16), param(t, rng, 20), param(t, rng, 20, 4, 3, 3)
	d, err := NewInt8Weights(dense)
	if err != nil {
		t.Fatal(err)
	}
	f, err := NewInt8Weights(filters)
	if err != nil {
		t.Fatal(err)
	}
	near := func(a, b *Var) {
		t.Helper()
		for i, v := range a.Data() {
			if math.Abs(float64(v-b.Data()[i])) > 0.4 {
				t.Fatalf("value %d: %v and %v", i, v, b.Data()[i])
			}
		}
	}
	rows, images := param(t, rng, 2, 3, 16).Value, param(t, rng, 3, 4, 7, 7).Value
	for _, workers := range []int{1, 4} {
		tape := NewTape(NoGrad(), Workers(workers))
		x, y, b := tape.Const(rows), tape.Const(images), tape.Param(bias)
		near(tape.LinearInt8(x, d, b), tape.Linear(x, tape.Param(dense), b))
		near(tape.LinearInt8(x, d, nil), tape.Linear(x, tape.Param(dense), nil))
		near(tape.Conv2DInt8(y, f, b, 2, 1), tape.Conv2D(y, tape.Param(filters), b, 2, 1))
		if tape.Err() != nil {
			t.Fatal(tape.Err())
		}
	}
	if NewTape(NoGrad()).Records() || !NewTape().Records() {
		t.Error("Records")
	}
	for name, op := range map[string]func(t *Tape) *Var{
		"no weights": func(t *Tape) *Var { return t.LinearInt8(t.Const(rows), nil, nil) },
		"kind":       func(t *Tape) *Var { return t.LinearInt8(t.Const(rows), f, nil) },
		"bias":       func(t *Tape) *Var { return t.LinearInt8(t.Const(rows), d, t.Const(rows)) },
		"input":      func(t *Tape) *Var { return t.LinearInt8(t.Const(images), d, nil) },
		"gradient":   func(t *Tape) *Var { x := t.Const(rows); t.Track(x); return t.LinearInt8(x, d, nil) },
		"stride":     func(t *Tape) *Var { return t.Conv2DInt8(t.Const(images), f, nil, 0, 1) },
		"image":      func(t *Tape) *Var { return t.Conv2DInt8(t.Const(rows), f, nil, 1, 1) },
		"filters":    func(t *Tape) *Var { return t.Conv2DInt8(t.Const(images), d, nil, 1, 1) },
		"failed":     func(t *Tape) *Var { t.Fail(errors.New("before")); return t.Conv2DInt8(nil, f, nil, 1, 1) },
	} {
		tape := NewTape()
		if op(tape) == nil || tape.Err() == nil {
			t.Errorf("%s: no error", name)
		}
	}
	broken := param(t, rng, 2, 2)
	broken.Value.Data()[0] = float32(math.NaN())
	volume, _ := tensor.New(2, 2, 2)
	for _, p := range []*Param{nil, broken, NewParam("", volume)} {
		if _, err := NewInt8Weights(p); err == nil {
			t.Error("impossible weights are accepted")
		}
	}
}
