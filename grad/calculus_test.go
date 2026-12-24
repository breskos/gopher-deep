package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

// numeric returns the Jacobian of f by central differences, in float64 steps of the input.
func numeric(t *testing.T, f func(tp *Tape, x *Var) *Var, x *tensor.Tensor) [][]float64 {
	t.Helper()
	value := func() []float32 {
		tp := NewTape(NoGrad())
		return append([]float32(nil), f(tp, tp.Const(x)).Data()...)
	}
	m := len(value())
	j := make([][]float64, m)
	for i := range j {
		j[i] = make([]float64, x.Len())
	}
	const step = 1e-2
	for k, v := range x.Data() {
		x.Data()[k] = v + step
		up := value()
		x.Data()[k] = v - step
		down := value()
		x.Data()[k] = v
		for i := range m {
			j[i][k] = float64(up[i]-down[i]) / (2 * step)
		}
	}
	return j
}

func near(t *testing.T, name string, got *tensor.Tensor, want [][]float64, tol float64) {
	t.Helper()
	n := got.Shape()[1]
	for i, row := range want {
		for k, w := range row {
			if g := float64(got.Data()[i*n+k]); math.Abs(g-w) > tol*max(1, math.Abs(w)) {
				t.Fatalf("%s [%d, %d]: %v, want %v", name, i, k, g, w)
			}
		}
	}
}

func TestJacobian(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 5))
	x := param(t, rng, 3).Value
	w := param(t, rng, 4, 3).Value
	// Fewer results than inputs: row by row.
	few := func(tp *Tape, x *Var) *Var {
		return tp.Concat(0, tp.Reshape(tp.Sum(tp.Mul(x, x)), 1), tp.Slice(tp.Tanh(x), 0, 0, 1))
	}
	// More results than inputs: column by column.
	many := func(tp *Tape, x *Var) *Var { return tp.Sigmoid(tp.Linear(x, tp.Const(w), nil)) }
	for name, f := range map[string]func(tp *Tape, x *Var) *Var{"rows": few, "columns": many} {
		j, err := Jacobian(f, x)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		near(t, name, j, numeric(t, f, x), 2e-3)
	}
	// A result that does not depend on x.
	j, err := Jacobian(func(tp *Tape, _ *Var) *Var { return tp.Const(w) }, x)
	if err != nil || j.Shape()[0] != 12 || j.Shape()[1] != 3 || j.Data()[0] != 0 {
		t.Errorf("constant: %v %v", j, err)
	}
}

func TestHessian(t *testing.T) {
	x, _ := tensor.FromSlice([]float32{0.5, -1, 2}, 3)
	// x0³ + x0·x1 + x2²: [[6x0, 1, 0], [1, 0, 0], [0, 0, 2]]
	f := func(tp *Tape, x *Var) *Var {
		a, b, c := tp.Slice(x, 0, 0, 1), tp.Slice(x, 0, 1, 2), tp.Slice(x, 0, 2, 3)
		return tp.Sum(tp.Add(tp.Add(tp.Mul(tp.Mul(a, a), a), tp.Mul(a, b)), tp.Mul(c, c)))
	}
	h, err := Hessian(f, x)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "Hessian", h, [][]float64{{3, 1, 0}, {1, 0, 0}, {0, 0, 2}}, 1e-6)
}

func TestAlong(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	x, w, dx := param(t, rng, 2, 3), param(t, rng, 5, 3), param(t, rng, 2, 3)
	f := func(tp *Tape, x *Var) *Var { return tp.Tanh(tp.Linear(x, tp.Const(w.Value), nil)) }
	tp := NewTape()
	xv := tp.Param(x)
	got := tp.Along(f(tp, xv), xv, tp.Const(dx.Value))
	if tp.Err() != nil {
		t.Fatal(tp.Err())
	}
	j := numeric(t, f, x.Value)
	for i, row := range j {
		var want float64
		for k, v := range row {
			want += v * float64(dx.Value.Data()[k])
		}
		if math.Abs(float64(got.Data()[i])-want) > 2e-3*max(1, math.Abs(want)) {
			t.Fatalf("value %d: %v, want %v", i, got.Data()[i], want)
		}
	}
	// The result can be part of a loss.
	if err := tp.Backward(tp.Sum(got)); err != nil || x.Grad == nil {
		t.Errorf("Backward of Along: %v", err)
	}
	bad := NewTape()
	xb := bad.Param(x)
	bad.Along(bad.Tanh(xb), xb, bad.Const(w.Value))
	if !errors.Is(bad.Err(), ErrShape) {
		t.Errorf("Along with dx of another shape: %v", bad.Err())
	}
	bad = NewTape()
	bad.Along(nil, nil, nil)
	if !errors.Is(bad.Err(), ErrVar) {
		t.Errorf("Along with nil: %v", bad.Err())
	}
}

func TestCalculusErrors(t *testing.T) {
	x, _ := tensor.New(3)
	if _, err := Jacobian(nil, x); !errors.Is(err, ErrValue) {
		t.Errorf("nil function: %v", err)
	}
	if _, err := Hessian(func(tp *Tape, x *Var) *Var { return x }, nil); !errors.Is(err, ErrValue) {
		t.Errorf("nil value: %v", err)
	}
	if _, err := Jacobian(func(*Tape, *Var) *Var { return nil }, x); !errors.Is(err, ErrVar) {
		t.Errorf("nil result: %v", err)
	}
	if _, err := Hessian(func(*Tape, *Var) *Var { return nil }, x); !errors.Is(err, ErrVar) {
		t.Errorf("Hessian of nil: %v", err)
	}
	// Softmax is not known to Grad, row by row and column by column.
	soft := func(tp *Tape, x *Var) *Var { return tp.Softmax(x) }
	if _, err := Jacobian(soft, x); !errors.Is(err, ErrValue) {
		t.Errorf("Softmax: %v", err)
	}
	wide := func(tp *Tape, x *Var) *Var { return tp.Softmax(tp.Concat(0, x, x)) }
	if _, err := Jacobian(wide, x); !errors.Is(err, ErrValue) {
		t.Errorf("wide Softmax: %v", err)
	}
	if _, err := Jacobian(func(tp *Tape, x *Var) *Var { return tp.Reshape(x, 5) }, x); !errors.Is(err, ErrShape) {
		t.Errorf("failing f: %v", err)
	}
	tp := NewTape()
	if z := tp.zeros([]int{-1}); z == nil || !errors.Is(tp.Err(), ErrShape) {
		t.Errorf("zeros of a bad shape: %v", tp.Err())
	}
}

func TestPerSample(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 1))
	w, b := param(t, rng, 2, 3), param(t, rng, 2)
	x := param(t, rng, 4, 3).Value
	loss := func(tp *Tape, i int) *Var {
		row, _ := tensor.FromSlice(x.Data()[i*3:(i+1)*3], 1, 3)
		return tp.Sum(tp.Tanh(tp.Linear(tp.Const(row), tp.Param(w), tp.Param(b))))
	}
	// Gradients from before stay.
	w.ZeroGrad()
	tp := NewTape()
	if err := tp.Backward(loss(tp, 0)); err != nil {
		t.Fatal(err)
	}
	before := w.Grad.Clone()
	frozen := NewParam("frozen", tensorOf(2))
	grads, err := PerSample([]*Param{w, b, frozen}, 4, loss)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range w.Grad.Data() {
		if v != before.Data()[i] {
			t.Fatal("PerSample changed the gradients")
		}
	}
	// Every sample alone.
	for i := range 4 {
		w.ZeroGrad()
		tp := NewTape()
		if err := tp.Backward(loss(tp, i)); err != nil {
			t.Fatal(err)
		}
		for k, v := range w.Grad.Data() {
			if grads[i][0].Data()[k] != v {
				t.Fatalf("sample %d, value %d: %v, want %v", i, k, grads[i][0].Data()[k], v)
			}
		}
		if grads[i][2].Len() != 2 || grads[i][2].Data()[0] != 0 {
			t.Errorf("frozen parameter: %v", grads[i][2])
		}
	}
	if _, err := PerSample(nil, -1, loss); !errors.Is(err, ErrValue) {
		t.Errorf("negative samples: %v", err)
	}
	if _, err := PerSample([]*Param{nil}, 1, loss); !errors.Is(err, ErrValue) {
		t.Errorf("nil parameter: %v", err)
	}
	if _, err := PerSample([]*Param{w}, 1, func(*Tape, int) *Var { return nil }); !errors.Is(err, ErrVar) {
		t.Errorf("nil loss: %v", err)
	}
	if _, err := PerSample([]*Param{w}, 1, func(tp *Tape, _ int) *Var { return tp.Param(w) }); !errors.Is(err, ErrShape) {
		t.Errorf("loss with several values: %v", err)
	}
	// A parameter without gradients before has none afterwards either.
	fresh := NewParam("fresh", tensorOf(2))
	if _, err := PerSample([]*Param{fresh}, 1, func(tp *Tape, _ int) *Var { return tp.Sum(tp.Param(fresh)) }); err != nil || fresh.Grad.Data()[0] != 0 {
		t.Errorf("fresh parameter: %v", err)
	}
}
