package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

// checkSecond compares the derivatives of Grad with those of Backward, and the gradients of
// a loss of them, which needs second derivatives, with numerical derivatives.
func checkSecond(t *testing.T, name string, f func(tp *Tape, v []*Var) *Var, params ...*Param) {
	t.Helper()
	rng := rand.New(rand.NewPCG(5, 5))
	tp := NewTape()
	vars := make([]*Var, len(params))
	for i, p := range params {
		p.ZeroGrad()
		vars[i] = tp.Param(p)
	}
	y := f(tp, vars)
	g := tp.Grad(y, vars...)
	if err := tp.Backward(y); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	for k, p := range params {
		got, want := g[k].Data(), p.Grad.Data()
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-4*max(1, math.Abs(float64(want[i]))) {
				t.Fatalf("%s: input %d, value %d: Grad %g, Backward %g", name, k, i, got[i], want[i])
			}
		}
	}
	// A loss of the derivatives.
	weights := make([]*tensor.Tensor, len(params))
	for k, p := range params {
		weights[k] = param(t, rng, p.Value.Shape()...).Value
	}
	loss := func(tp *Tape) *Var {
		vars := make([]*Var, len(params))
		for i, p := range params {
			vars[i] = tp.Param(p)
		}
		g := tp.Grad(f(tp, vars), vars...)
		var sum *Var
		for k := range g {
			s := tp.Sum(tp.Mul(g[k], tp.Const(weights[k])))
			if sum == nil {
				sum = s
			} else {
				sum = tp.Add(sum, s)
			}
		}
		return sum
	}
	for _, p := range params {
		p.ZeroGrad()
	}
	tp = NewTape()
	if err := tp.Backward(loss(tp)); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	const step = 1e-2
	for k, p := range params {
		x, g := p.Value.Data(), slices.Clone(p.Grad.Data())
		for i, v := range x {
			x[i] = v + step
			up := loss(NewTape()).Item()
			x[i] = v - step
			down := loss(NewTape()).Item()
			x[i] = v
			num := (up - down) / (2 * step)
			if err := math.Abs(num-float64(g[i])) / max(1, math.Abs(num)); !(err < 1e-2) {
				t.Errorf("%s: input %d, value %d: second derivative %g, numerically %g", name, k, i, g[i], num)
				return
			}
		}
	}
}

func TestGradSecond(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	square := func(tp *Tape, x *Var) *Var { return tp.Sum(tp.Mul(x, x)) }
	cases := []struct {
		name   string
		f      func(tp *Tape, v []*Var) *Var
		params []*Param
	}{
		{"Add", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Add(tp.Mul(v[0], v[0]), v[1])) }, []*Param{p(2, 3), p(3)}},
		{"Add, one value", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Add(tp.Tanh(v[0]), v[1])) }, []*Param{p(2, 3), p(1)}},
		{"Sub", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Sub(tp.Mul(v[0], v[0]), tp.Mul(v[1], v[1]))) }, []*Param{p(2, 3), p(3)}},
		{"Mul", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.Mul(tp.Mul(v[0], v[0]), v[1])) }, []*Param{p(2, 3), p(2, 3)}},
		{"Mul, broadcast", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Mul(v[0], tp.Tanh(v[1]))) }, []*Param{p(2, 3), p(3)}},
		{"Div", func(tp *Tape, v []*Var) *Var {
			return tp.Sum(tp.Div(tp.Mul(v[0], v[0]), tp.AddScalar(tp.Mul(v[1], v[1]), 1)))
		}, []*Param{p(2, 3), p(3)}},
		{"Scale", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Scale(tp.Tanh(v[0]), 3)) }, []*Param{p(4)}},
		{"MatMul", func(tp *Tape, v []*Var) *Var { return square(tp, tp.MatMul(v[0], v[1])) }, []*Param{p(2, 3, 4), p(4, 2)}},
		{"MatMul, pairs", func(tp *Tape, v []*Var) *Var { return square(tp, tp.MatMul(v[0], v[1])) }, []*Param{p(2, 3, 4), p(2, 4, 2)}},
		{"Linear", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Tanh(tp.Linear(v[0], v[1], v[2]))) }, []*Param{p(3, 4), p(2, 4), p(2)}},
		{"Linear without bias", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Linear(v[0], v[1], nil)) }, []*Param{p(4), p(2, 4)}},
		{"ReLU", func(tp *Tape, v []*Var) *Var { return square(tp, tp.ReLU(tp.Mul(v[0], v[1]))) }, []*Param{p(6), p(6)}},
		{"Sigmoid", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.Sigmoid(v[0])) }, []*Param{p(6)}},
		{"Tanh", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.Tanh(v[0])) }, []*Param{p(6)}},
		{"Exp", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.Exp(tp.Scale(v[0], 0.5))) }, []*Param{p(6)}},
		{"Log", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.Log(tp.AddScalar(tp.Mul(v[0], v[0]), 1))) }, []*Param{p(6)}},
		{"Sqrt", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.Sqrt(tp.AddScalar(tp.Mul(v[0], v[0]), 1))) }, []*Param{p(6)}},
		{"Abs", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Abs(tp.Mul(v[0], v[1]))) }, []*Param{p(6), p(6)}},
		{"SiLU", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.SiLU(v[0])) }, []*Param{p(6)}},
		{"Softplus", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.Softplus(v[0])) }, []*Param{p(6)}},
		{"Pow", func(tp *Tape, v []*Var) *Var { return tp.Sum(tp.Pow(v[0], 3)) }, []*Param{p(6)}},
		{"Pow 0", func(tp *Tape, v []*Var) *Var { return tp.Add(tp.Sum(tp.Pow(v[0], 0)), tp.Sum(tp.Mul(v[0], v[0]))) }, []*Param{p(3)}},
		{"LeakyReLU", func(tp *Tape, v []*Var) *Var { return square(tp, tp.LeakyReLU(tp.Mul(v[0], v[1]), 0.1)) }, []*Param{p(6), p(6)}},
		{"Clamp", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Clamp(tp.Mul(v[0], v[1]), -0.5, 0.5)) }, []*Param{p(6), p(6)}},
		{"Reshape", func(tp *Tape, v []*Var) *Var { return square(tp, tp.MatMul(tp.Reshape(v[0], 2, 3), v[1])) }, []*Param{p(6), p(3, 2)}},
		{"Mean", func(tp *Tape, v []*Var) *Var { return tp.Mean(tp.Mul(tp.Tanh(v[0]), v[0])) }, []*Param{p(6)}},
		{"Concat", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Tanh(tp.Concat(1, v[0], v[1]))) }, []*Param{p(2, 3), p(2, 2)}},
		{"Slice", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Tanh(tp.Slice(v[0], -1, 1, 3))) }, []*Param{p(2, 4)}},
		{"Slice at the start", func(tp *Tape, v []*Var) *Var { return square(tp, tp.Tanh(tp.Slice(v[0], 1, 0, 4))) }, []*Param{p(2, 4)}},
		{"Transpose", func(tp *Tape, v []*Var) *Var { return square(tp, tp.MatMul(tp.Transpose(v[0], 0, 1), v[1])) }, []*Param{p(3, 2), p(3, 2)}},
		{"MSE", func(tp *Tape, v []*Var) *Var { return tp.MSE(tp.Tanh(v[0]), v[1]) }, []*Param{p(2, 3), p(2, 3)}},
	}
	for _, c := range cases {
		checkSecond(t, c.name, c.f, c.params...)
	}
}

// A network with tanh, derived twice by its input, as networks for equations of physics need.
func TestGradCurvature(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	w1, b1, w2 := param(t, rng, 8, 1), param(t, rng, 8), param(t, rng, 1, 8)
	x, _ := tensor.FromSlice([]float32{-0.5, 0.1, 0.7}, 3, 1)
	u := func(tp *Tape, x *Var) *Var {
		return tp.Linear(tp.Tanh(tp.Linear(x, tp.Param(w1), tp.Param(b1))), tp.Param(w2), nil)
	}
	tp := NewTape()
	xv := tp.Const(x)
	tp.Track(xv)
	y := u(tp, xv)
	dx := tp.Grad(tp.Sum(y), xv)[0]
	dxx := tp.Grad(tp.Sum(dx), xv)[0]
	if err := tp.Err(); err != nil {
		t.Fatal(err)
	}
	value := func(v float32) float64 {
		x, _ := tensor.FromSlice([]float32{v}, 1, 1)
		tp := NewTape(NoGrad())
		return u(tp, tp.Const(x)).Item()
	}
	const h = 1e-2
	for i, v := range x.Data() {
		d1 := (value(v+h) - value(v-h)) / (2 * h)
		d2 := (value(v+h) - 2*value(v) + value(v-h)) / (h * h)
		if math.Abs(float64(dx.Data()[i])-d1) > 1e-3 || math.Abs(float64(dxx.Data()[i])-d2) > 2e-2 {
			t.Errorf("x %v: u' %v and u'' %v, numerically %v and %v", v, dx.Data()[i], dxx.Data()[i], d1, d2)
		}
	}
	// The third derivative of tanh.
	tp = NewTape()
	z := tp.Const(x)
	tp.Track(z)
	g1 := tp.Grad(tp.Sum(tp.Tanh(z)), z)[0]
	g2 := tp.Grad(tp.Sum(g1), z)[0]
	g3 := tp.Grad(tp.Sum(g2), z)[0]
	for i, v := range x.Data() {
		th := math.Tanh(float64(v))
		if want := -2 + 8*th*th - 6*th*th*th*th; math.Abs(float64(g3.Data()[i])-want) > 1e-4 {
			t.Errorf("tanh''' at %v: %v, want %v", v, g3.Data()[i], want)
		}
	}
	// Grad changes no gradient of Backward, and an x that y does not depend on has zeros.
	w1.ZeroGrad()
	tp = NewTape()
	free := tp.Param(b1)
	g := tp.Grad(tp.Sum(tp.Tanh(tp.Param(w1))), free)
	if err := tp.Err(); err != nil || slices.ContainsFunc(g[0].Data(), func(v float32) bool { return v != 0 }) || slices.ContainsFunc(w1.Grad.Data(), func(v float32) bool { return v != 0 }) {
		t.Errorf("unrelated: %v %v %v", err, g[0].Data(), w1.Grad.Data())
	}
}

func TestGradErrors(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	p := param(t, rng, 2, 3)
	for _, c := range []struct {
		name string
		f    func(tp *Tape) []*Var
		want error
	}{
		{"no recording", func(tp *Tape) []*Var { return nil }, ErrNoGrad},
		{"not a single value", func(tp *Tape) []*Var { x := tp.Param(p); return tp.Grad(x, x) }, ErrShape},
		{"constant", func(tp *Tape) []*Var { x := tp.Param(p); return tp.Grad(tp.Sum(x), tp.Const(p.Value)) }, ErrValue},
		{"unknown operation", func(tp *Tape) []*Var { x := tp.Param(p); return tp.Grad(tp.Sum(tp.Softmax(x)), x) }, ErrValue},
		{"unknown function", func(tp *Tape) []*Var { x := tp.Param(p); return tp.Grad(tp.Sum(tp.Mish(x)), x) }, ErrValue},
		{"failed tape", func(tp *Tape) []*Var { x := tp.Param(p); tp.Reshape(x, 7); return tp.Grad(tp.Sum(x), x) }, ErrShape},
	} {
		var tp *Tape
		if c.want == ErrNoGrad {
			tp = NewTape(NoGrad())
			x := tp.Param(p)
			tp.Grad(tp.Sum(x), x)
		} else {
			tp = NewTape()
			g := c.f(tp)
			if len(g) != 1 || g[0].Data() != nil {
				t.Errorf("%s: results %v", c.name, g)
			}
		}
		if err := tp.Err(); !errors.Is(err, c.want) {
			t.Errorf("%s: %v, want %v", c.name, err, c.want)
		}
	}
}
