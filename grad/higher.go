package grad

import "github.com/breskos/gopher-deep/internal/kernels"

// step is an operation as Grad needs it: its inputs and how to derive it with operations on
// the tape. Every recorded operation has one; kind is zero for those Grad cannot derive.
type step struct {
	y       *Var
	op      string
	kind    stepKind
	a, b, c *Var
	more    []*Var
	f       float64
	i, j, k int
	fn      kernels.Func
	factor  float64
}

type stepKind uint8

const (
	unknownStep stepKind = iota
	addStep
	subStep
	mulStep
	divStep
	scaleStep
	shiftStep
	matMulStep
	linearStep
	applyStep
	powStep
	leakyStep
	clampStep
	reshapeStep
	sumStep
	concatStep
	sliceStep
	transposeStep
	mseStep
)

var binarySteps = map[string]stepKind{"Add": addStep, "Sub": subStep, "Mul": mulStep, "Div": divStep}

// derive describes the operation that returned y, for Grad.
func (t *Tape) derive(y *Var, s step) *Var {
	if y.grad == nil || t.err != nil || s.kind == applyStep && !slopes[s.fn] {
		return y
	}
	s.y = y
	if k := len(t.steps) - 1; k >= 0 && t.steps[k].y == y {
		s.op = t.steps[k].op
		t.steps[k] = s
	} else {
		t.steps = append(t.steps, s)
	}
	return y
}

// Grad returns the derivatives of y, a single value, by every x, as values on the tape. They
// can be part of a loss for Backward, and Grad can derive them again: this gives second
// derivatives, such as the curvature of a network along its input. Every x must be a
// parameter or a value given to Track before it was used. To derive every sample of a batch
// by its own input, derive the Sum of the results: the samples do not influence each other.
//
// Grad knows Add, Sub, Mul, Div, Scale, AddScalar, MatMul, Linear, ReLU, LeakyReLU,
// Sigmoid, Tanh, Exp, Log, Sqrt, Abs, SiLU, Softplus, Pow, Clamp, Reshape, Sum, Mean,
// Concat, Slice, Transpose and MSE. Other operations between x and y are an error. It does
// not work on a graphics card, and it changes no gradient of Backward.
func (t *Tape) Grad(y *Var, xs ...*Var) []*Var {
	out := make([]*Var, len(xs))
	failed := func() []*Var {
		for i := range out {
			out[i] = t.failed()
		}
		return out
	}
	if !t.ready("Grad", append([]*Var{y}, xs...)...) {
		return failed()
	}
	switch {
	case t.noGrad:
		t.fail("Grad", ErrNoGrad, "the tape records nothing")
	case t.on != nil:
		t.fail("Grad", ErrValue, "it works on the processor only")
	case len(y.data) != 1:
		t.fail("Grad", ErrShape, "y must be a single value, got %v", y.shape)
	}
	for i, x := range xs {
		if x.grad == nil && t.err == nil {
			t.fail("Grad", ErrValue, "x %d has no gradient: use a parameter, or Track it before it is used", i)
		}
	}
	if t.err != nil {
		return failed()
	}
	g := map[*Var]*Var{}
	if y.grad != nil {
		g[y] = t.filled(y.shape, 1)
	}
	add := func(x, gx *Var) {
		if x == nil || x.grad == nil || gx == nil {
			return
		}
		if old := g[x]; old != nil {
			gx = t.Add(old, gx)
		}
		g[x] = gx
	}
	for i := len(t.steps) - 1; i >= 0; i-- {
		s := t.steps[i] // a copy: the steps grow meanwhile
		gy := g[s.y]
		if gy == nil {
			continue
		}
		if s.kind == unknownStep {
			t.fail("Grad", ErrValue, "%s cannot be derived by Grad", s.op)
			return failed()
		}
		t.back1(s, gy, add)
		if t.err != nil {
			return failed()
		}
	}
	for i, x := range xs {
		if out[i] = g[x]; out[i] == nil {
			out[i] = t.filled(x.shape, 0)
		}
	}
	return out
}

// back1 passes the derivative gy of a step on to its inputs.
func (t *Tape) back1(s step, gy *Var, add func(x, gx *Var)) {
	a, b, y := s.a, s.b, s.y
	needs := func(v *Var) bool { return v != nil && v.grad != nil }
	switch s.kind {
	case addStep, subStep:
		add(a, gy)
		if needs(b) {
			gb := t.sumTo(gy, b)
			if s.kind == subStep {
				gb = t.Scale(gb, -1)
			}
			add(b, gb)
		}
	case mulStep:
		if needs(a) {
			add(a, t.Mul(gy, b))
		}
		if needs(b) {
			add(b, t.sumTo(t.Mul(gy, a), b))
		}
	case divStep:
		if needs(a) {
			add(a, t.Div(gy, b))
		}
		if needs(b) {
			add(b, t.sumTo(t.Scale(t.Div(t.Mul(gy, y), b), -1), b))
		}
	case scaleStep:
		add(a, t.Scale(gy, s.f))
	case shiftStep:
		add(a, gy)
	case matMulStep:
		k, n := a.shape[len(a.shape)-1], b.shape[len(b.shape)-1]
		if needs(a) {
			add(a, t.MatMul(gy, t.Transpose(b, -2, -1)))
		}
		if needs(b) {
			if len(b.shape) == 2 {
				add(b, t.MatMul(t.Transpose(t.Reshape(a, -1, k), 0, 1), t.Reshape(gy, -1, n)))
			} else {
				add(b, t.MatMul(t.Transpose(a, -2, -1), gy))
			}
		}
	case linearStep:
		out, in := b.shape[0], b.shape[1]
		g2 := t.Reshape(gy, -1, out)
		if needs(a) {
			add(a, t.Reshape(t.MatMul(g2, b), a.shape...))
		}
		if needs(b) {
			add(b, t.MatMul(t.Transpose(g2, 0, 1), t.Reshape(a, -1, in)))
		}
		if needs(s.c) {
			add(s.c, t.sumTo(gy, s.c))
		}
	case applyStep:
		add(a, t.Mul(gy, t.slope(s.fn, a, y)))
	case powStep:
		if s.f != 0 {
			add(a, t.Mul(gy, t.Scale(t.Pow(a, s.f-1), s.f)))
		}
	case leakyStep:
		add(a, t.Mul(gy, t.mask(a, func(v float32) float32 {
			if v <= 0 {
				return float32(s.f)
			}
			return 1
		})))
	case clampStep:
		lo, hi := float32(s.f), float32(s.factor)
		add(a, t.Mul(gy, t.mask(a, func(v float32) float32 {
			if v >= lo && v <= hi {
				return 1
			}
			return 0
		})))
	case reshapeStep:
		add(a, t.Reshape(gy, a.shape...))
	case sumStep:
		add(a, t.Mul(t.filled(a.shape, float32(s.f)), gy))
	case concatStep:
		at := 0
		for _, x := range s.more {
			if needs(x) {
				add(x, t.Slice(gy, s.i, at, at+x.shape[s.i]))
			}
			at += x.shape[s.i]
		}
	case sliceStep:
		parts := make([]*Var, 0, 3)
		if s.j > 0 {
			parts = append(parts, t.filled(sized(a.shape, s.i, s.j), 0))
		}
		parts = append(parts, gy)
		if rest := a.shape[s.i] - s.k; rest > 0 {
			parts = append(parts, t.filled(sized(a.shape, s.i, rest), 0))
		}
		add(a, t.Concat(s.i, parts...))
	case transposeStep:
		add(a, t.Transpose(gy, s.i, s.j))
	case mseStep:
		gx := t.Scale(t.Mul(t.Sub(a, b), gy), 2/float64(len(a.data)))
		add(a, gx)
		if needs(b) {
			add(b, t.Scale(gx, -1))
		}
	}
}

// sized returns shape with dimension d of size n.
func sized(shape []int, d, n int) []int {
	r := append([]int(nil), shape...)
	r[d] = n
	return r
}

// slope returns the derivative of an element-wise function at x, where y = f(x).
func (t *Tape) slope(f kernels.Func, x, y *Var) *Var {
	one := func(v *Var) *Var { return t.AddScalar(t.Scale(v, -1), 1) } // 1 - v
	switch f {
	case kernels.ReLU:
		return t.mask(x, func(v float32) float32 {
			if v > 0 {
				return 1
			}
			return 0
		})
	case kernels.Sigmoid:
		return t.Mul(y, one(y))
	case kernels.Tanh:
		return one(t.Mul(y, y))
	case kernels.Exp:
		return y
	case kernels.Log:
		return t.Div(t.filled(x.shape, 1), x)
	case kernels.Sqrt:
		return t.Div(t.filled(x.shape, 0.5), y)
	case kernels.Abs:
		return t.mask(x, func(v float32) float32 {
			switch {
			case v > 0:
				return 1
			case v < 0:
				return -1
			}
			return 0
		})
	case kernels.SiLU:
		s := t.Sigmoid(x)
		return t.Add(s, t.Mul(x, t.Mul(s, one(s))))
	default: // Softplus, see slopes
		return t.Sigmoid(x)
	}
}

// slopes are the functions whose derivative slope knows.
var slopes = map[kernels.Func]bool{kernels.ReLU: true, kernels.Sigmoid: true, kernels.Tanh: true, kernels.Exp: true, kernels.Log: true,
	kernels.Sqrt: true, kernels.Abs: true, kernels.SiLU: true, kernels.Softplus: true}

// filled returns a constant of the shape with every value v.
func (t *Tape) filled(shape []int, v float32) *Var {
	y := t.result(shape)
	for i := range y.data {
		y.data[i] = v
	}
	return y
}

// mask returns a constant with f of every value of x.
func (t *Tape) mask(x *Var, f func(float32) float32) *Var {
	y := t.result(x.shape)
	for i, v := range x.data {
		y.data[i] = f(v)
	}
	return y
}

// sumTo adds up g to the shape of b, which it has been broadcast from.
func (t *Tape) sumTo(g, b *Var) *Var {
	switch {
	case len(g.data) == len(b.data):
		return t.Reshape(g, b.shape...)
	case len(b.data) == 1:
		return t.Reshape(t.Sum(g), b.shape...)
	}
	n := len(b.data)
	return t.Reshape(t.MatMul(t.filled([]int{1, len(g.data) / n}, 1), t.Reshape(g, -1, n)), b.shape...)
}
