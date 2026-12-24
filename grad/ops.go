package grad

import (
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

// broadcasts reports whether b fits a: the same shape, the last dimensions of
// a, or a single value.
func broadcasts(a, b *Var) bool {
	if len(b.data) == 1 {
		return true
	}
	return len(b.shape) <= len(a.shape) && slices.Equal(a.shape[len(a.shape)-len(b.shape):], b.shape)
}

func (t *Tape) binary(op string, a, b *Var, forward func(y, a, b []float32), back func(ga, gb, gy, a, b, y []float32)) *Var {
	if t.on != nil {
		if y := t.on.binary(t, op, a, b); y != nil {
			return y
		}
	}
	if !t.ready(op, a, b) {
		return t.failed()
	}
	if !broadcasts(a, b) {
		return t.fail(op, ErrShape, "%v and %v", a.shape, b.shape)
	}
	y := t.result(a.shape, a, b)
	forward(y.data, a.data, b.data)
	if y.grad == nil {
		return y
	}
	return t.derive(t.record(y, func() { back(a.grad, b.grad, y.grad, a.data, b.data, y.data) }), step{kind: binarySteps[op], a: a, b: b})
}

// Add returns a + b. In this and the other element-wise operations, b has the
// shape of a, the shape of the last dimensions of a (a bias for every sample)
// or a single value.
func (t *Tape) Add(a, b *Var) *Var {
	return t.binary("Add", a, b, kernels.Add[float32], func(ga, gb, gy, _, _, _ []float32) { kernels.AddGrad(ga, gb, gy, 1) })
}

// Sub returns a - b.
func (t *Tape) Sub(a, b *Var) *Var {
	return t.binary("Sub", a, b, kernels.Sub[float32], func(ga, gb, gy, _, _, _ []float32) { kernels.AddGrad(ga, gb, gy, -1) })
}

// Mul returns a · b, element by element.
func (t *Tape) Mul(a, b *Var) *Var {
	return t.binary("Mul", a, b, kernels.Mul[float32], func(ga, gb, gy, a, b, _ []float32) { kernels.MulGrad(ga, gb, gy, a, b) })
}

// Div returns a / b, element by element.
func (t *Tape) Div(a, b *Var) *Var {
	return t.binary("Div", a, b, kernels.Div[float32], func(ga, gb, gy, _, b, y []float32) { kernels.DivGrad(ga, gb, gy, y, b) })
}

// Scale returns x multiplied by a constant.
func (t *Tape) Scale(x *Var, factor float64) *Var {
	if t.on != nil {
		if y := t.on.unary(t, device.Linear, x, factor, 0); y != nil {
			return y
		}
	}
	if !t.ready("Scale", x) {
		return t.failed()
	}
	f := float32(factor)
	y := t.result(x.shape, x)
	kernels.Axpy(f, x.data, y.data)
	if y.grad == nil {
		return y
	}
	return t.derive(t.record(y, func() { kernels.Axpy(f, y.grad, x.grad) }), step{kind: scaleStep, a: x, f: factor})
}

// AddScalar returns x + c.
func (t *Tape) AddScalar(x *Var, c float64) *Var {
	if t.on != nil {
		if y := t.on.unary(t, device.Linear, x, 1, c); y != nil {
			return y
		}
	}
	if !t.ready("AddScalar", x) {
		return t.failed()
	}
	y := t.result(x.shape, x)
	for i, v := range x.data {
		y.data[i] = v + float32(c)
	}
	if y.grad == nil {
		return y
	}
	return t.derive(t.record(y, func() { kernels.Axpy(1, y.grad, x.grad) }), step{kind: shiftStep, a: x})
}

// MatMul returns the matrix product of a [..., m, k] and b. If b is a matrix
// [k, n], it is applied to all matrices of a. Otherwise b must have the same
// leading dimensions as a, and the matrices are multiplied pairwise.
func (t *Tape) MatMul(a, b *Var) *Var {
	if t.on != nil {
		if y := t.on.matMul(t, a, b); y != nil {
			return y
		}
	}
	if !t.ready("MatMul", a, b) {
		return t.failed()
	}
	da, db := len(a.shape), len(b.shape)
	if da < 2 || db < 2 || a.shape[da-1] != b.shape[db-2] || db > 2 && !slices.Equal(a.shape[:da-2], b.shape[:db-2]) {
		return t.fail("MatMul", ErrShape, "%v and %v", a.shape, b.shape)
	}
	m, k, n := a.shape[da-2], a.shape[da-1], b.shape[db-1]
	batch := 1
	if db > 2 {
		batch = len(a.data) / (m * k)
	} else {
		m = len(a.data) / k // one product covers all matrices of a
	}
	y := t.result(append(slices.Clone(a.shape[:da-1]), n), a, b)
	t.work += int64(batch) * int64(m) * int64(k) * int64(n)
	for i := range batch {
		kernels.Product(t.run, part(y.data, i, m*n), part(a.data, i, m*k), part(b.data, i, k*n), m, k, n)
	}
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: matMulStep, a: a, b: b})
	return t.record(y, func() {
		scratch := t.buffer(m * k)
		for i := range batch {
			kernels.ProductGrad(t.run, part(a.grad, i, m*k), part(b.grad, i, k*n), part(y.grad, i, m*n),
				part(a.data, i, m*k), part(b.data, i, k*n), scratch, m, k, n)
		}
		t.release(scratch)
	})
}

// part returns block i of size n, or nil if x is nil.
func part(x []float32, i, n int) []float32 {
	if x == nil {
		return nil
	}
	return x[i*n : (i+1)*n]
}

// Linear returns x·wᵀ + b, the core of a dense layer, for x [..., in], w
// [out, in] and b [out]. b may be nil. It is faster than MatMul and Add.
func (t *Tape) Linear(x, w, b *Var) *Var {
	if t.on != nil {
		if y := t.on.linear(t, x, w, b); y != nil {
			return y
		}
	}
	if !t.ready("Linear", x, w) || b != nil && !t.ready("Linear", b) {
		return t.failed()
	}
	d := len(x.shape)
	if d < 1 || len(w.shape) != 2 || x.shape[d-1] != w.shape[1] {
		return t.fail("Linear", ErrShape, "input %v and weights %v", x.shape, w.shape)
	}
	out, in := w.shape[0], w.shape[1]
	var bias []float32
	if b != nil {
		if len(b.shape) != 1 || b.shape[0] != out {
			return t.fail("Linear", ErrShape, "weights %v and bias %v", w.shape, b.shape)
		}
		bias = b.data
	}
	m := len(x.data) / in
	y := t.newVar(x.shape)
	y.shape[d-1] = out
	y.data, y.owned = t.buffer(m*out), true
	if x.grad != nil || w.grad != nil || b != nil && b.grad != nil {
		y.grad = t.buffer(m * out)
	}
	t.work += int64(m) * int64(in) * int64(out)
	kernels.Linear(t.run, y.data, x.data, w.data, bias, m, in, out)
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: linearStep, a: x, b: w, c: b})
	return t.record(y, func() {
		var gb []float32
		if b != nil {
			gb = b.grad
		}
		scratch := t.buffer(m * out)
		kernels.LinearGrad(t.run, x.grad, w.grad, gb, y.grad, x.data, w.data, scratch, m, in, out)
		t.release(scratch)
	})
}

func (t *Tape) apply(op string, f kernels.Func, x *Var) *Var {
	if t.on != nil {
		if y := t.on.apply(t, f, x); y != nil {
			return y
		}
	}
	if !t.ready(op, x) {
		return t.failed()
	}
	y := t.result(x.shape, x)
	if n := len(x.data); t.run.Serial(n, f.Work()) {
		kernels.Apply(f, y.data, x.data)
	} else {
		t.run.Do(n, f.Work(), func(lo, hi int) { kernels.Apply(f, y.data[lo:hi], x.data[lo:hi]) })
	}
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: applyStep, a: x, fn: f})
	return t.record(y, func() {
		t.run.Do(len(x.data), f.Work(), func(lo, hi int) {
			kernels.ApplyGrad(f, x.grad[lo:hi], y.grad[lo:hi], x.data[lo:hi], y.data[lo:hi])
		})
	})
}

// ReLU returns max(x, 0).
func (t *Tape) ReLU(x *Var) *Var { return t.apply("ReLU", kernels.ReLU, x) }

// Sigmoid returns 1 / (1 + exp(-x)).
func (t *Tape) Sigmoid(x *Var) *Var { return t.apply("Sigmoid", kernels.Sigmoid, x) }

// Tanh returns the hyperbolic tangent of x.
func (t *Tape) Tanh(x *Var) *Var { return t.apply("Tanh", kernels.Tanh, x) }

// Exp returns e to the power of x.
func (t *Tape) Exp(x *Var) *Var { return t.apply("Exp", kernels.Exp, x) }

// Log returns the natural logarithm of x. Use LogSoftmax instead of the
// logarithm of a Softmax.
func (t *Tape) Log(x *Var) *Var { return t.apply("Log", kernels.Log, x) }

// Sqrt returns the square root of x.
func (t *Tape) Sqrt(x *Var) *Var { return t.apply("Sqrt", kernels.Sqrt, x) }

// Abs returns the absolute value of x.
func (t *Tape) Abs(x *Var) *Var { return t.apply("Abs", kernels.Abs, x) }

// SiLU returns x·Sigmoid(x), also known as Swish, a smooth variant of ReLU.
func (t *Tape) SiLU(x *Var) *Var { return t.apply("SiLU", kernels.SiLU, x) }

// Softplus returns log(1 + exp(x)), a smooth variant of ReLU whose results are
// always positive.
func (t *Tape) Softplus(x *Var) *Var { return t.apply("Softplus", kernels.Softplus, x) }

// Mish returns x·Tanh(Softplus(x)), a smooth variant of ReLU similar to SiLU.
func (t *Tape) Mish(x *Var) *Var { return t.apply("Mish", kernels.Mish, x) }

// HardSwish returns x·Clamp(x + 3, 0, 6) / 6, which is close to SiLU but as fast
// as ReLU.
func (t *Tape) HardSwish(x *Var) *Var { return t.apply("HardSwish", kernels.HardSwish, x) }

// PReLU returns x for positive values and slope·x for others, like LeakyReLU, but
// the slope can be learned. slope has one value for all of x, or one for every
// entry of dimension dim, for example of the channels. Negative dimensions count
// from the end.
func (t *Tape) PReLU(x, slope *Var, dim int) *Var {
	if !t.ready("PReLU", x, slope) {
		return t.failed()
	}
	size := len(x.data)
	if len(slope.data) != 1 {
		a, ok := t.axis("PReLU", x, dim)
		if !ok {
			return t.failed()
		}
		if len(slope.data) != x.shape[a] {
			return t.fail("PReLU", ErrShape, "%d slopes for dimension %d of %v", len(slope.data), dim, x.shape)
		}
		size = product(x.shape[a+1:])
	}
	y := t.result(x.shape, x, slope)
	kernels.PReLU(y.data, x.data, slope.data, size)
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { kernels.PReLUGrad(x.grad, slope.grad, y.grad, x.data, slope.data, size) })
}

// LeakyReLU returns x for positive values and slope·x for others, so that
// negative values still pass on a gradient.
func (t *Tape) LeakyReLU(x *Var, slope float64) *Var {
	if t.on != nil {
		if y := t.on.unary(t, device.Leaky, x, slope, 0); y != nil {
			return y
		}
	}
	if !t.ready("LeakyReLU", x) {
		return t.failed()
	}
	y := t.result(x.shape, x)
	kernels.LeakyReLU(y.data, x.data, float32(slope))
	if y.grad == nil {
		return y
	}
	return t.derive(t.record(y, func() { kernels.LeakyReLUGrad(x.grad, y.grad, x.data, float32(slope)) }), step{kind: leakyStep, a: x, f: slope})
}

// Pow returns x to the power of a constant. For exponents that are not whole
// numbers, x must not be negative.
func (t *Tape) Pow(x *Var, exponent float64) *Var {
	if !t.ready("Pow", x) {
		return t.failed()
	}
	y := t.result(x.shape, x)
	for i, v := range x.data {
		y.data[i] = float32(math.Pow(float64(v), exponent))
	}
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: powStep, a: x, f: exponent})
	return t.record(y, func() {
		if exponent == 0 {
			return
		}
		for i, g := range y.grad {
			x.grad[i] += g * float32(exponent*math.Pow(float64(x.data[i]), exponent-1))
		}
	})
}

// Clamp limits every value to the range from low to high. Values outside pass
// on no gradient.
func (t *Tape) Clamp(x *Var, low, high float64) *Var {
	if t.on != nil {
		if y := t.on.clamp(t, x, low, high); y != nil {
			return y
		}
	}
	if !t.ready("Clamp", x) {
		return t.failed()
	}
	lo, hi := float32(low), float32(high)
	if !(lo <= hi) {
		return t.fail("Clamp", ErrValue, "range from %v to %v", low, high)
	}
	y := t.result(x.shape, x)
	out := y.data[:len(x.data)]
	for i, v := range x.data {
		out[i] = min(max(v, lo), hi)
	}
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: clampStep, a: x, f: low, factor: high})
	return t.record(y, func() {
		for i, v := range x.data {
			if v >= lo && v <= hi {
				x.grad[i] += y.grad[i]
			}
		}
	})
}

// Reshape returns x with a new shape and the same number of values. One
// dimension may be -1; it is computed from the others. No data is copied.
func (t *Tape) Reshape(x *Var, shape ...int) *Var {
	if !t.valid("Reshape", x) {
		return t.failed()
	}
	n, open, size := 1, -1, x.size()
	for i, d := range shape {
		switch {
		case d == -1 && open < 0:
			open = i
		case d <= 0 || n > size/d:
			return t.reshapeError(x, shape)
		default:
			n *= d
		}
	}
	if open < 0 && n != size || size%n != 0 {
		return t.reshapeError(x, shape)
	}
	y := t.newVar(shape)
	if open >= 0 {
		y.shape[open] = size / n
	}
	// Sharing the gradient as well makes a backward step unnecessary.
	y.data, y.grad = x.data, x.grad
	if t.on != nil {
		y.place, y.leaf, y.param = t.on.at(x), x.leaf, x.param
	}
	return t.derive(y, step{kind: reshapeStep, a: x})
}

func (t *Tape) reshapeError(x *Var, shape []int) *Var {
	return t.fail("Reshape", ErrShape, "%v to %v", x.shape, slices.Clone(shape))
}

// Sum returns the sum of all values.
func (t *Tape) Sum(x *Var) *Var { return t.reduce("Sum", x, 1) }

// Mean returns the mean of all values.
func (t *Tape) Mean(x *Var) *Var {
	if !t.ready("Mean", x) {
		return t.failed()
	}
	return t.reduce("Mean", x, 1/float64(len(x.data)))
}

func (t *Tape) reduce(op string, x *Var, factor float64) *Var {
	if !t.ready(op, x) {
		return t.failed()
	}
	y := t.result(nil, x)
	y.data[0] = float32(kernels.Sum(x.data) * factor)
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: sumStep, a: x, f: factor})
	return t.record(y, func() {
		g := float32(float64(y.grad[0]) * factor)
		for i := range x.grad {
			x.grad[i] += g
		}
	})
}

// Dropout sets a random share of the values to zero and scales the others by
// 1/(1-rate). It returns x unchanged unless the tape has the Training option.
func (t *Tape) Dropout(x *Var, rate float64) *Var {
	if !t.valid("Dropout", x) {
		return t.failed()
	}
	if !(rate >= 0 && rate < 1) {
		return t.fail("Dropout", ErrValue, "rate must be in [0, 1), got %v", rate)
	}
	if t.drop == nil || rate == 0 {
		return x
	}
	mask := t.result(x.shape)
	keep := float32(1 / (1 - rate))
	for i := range mask.data {
		if t.drop.Float64() >= rate {
			mask.data[i] = keep
		}
	}
	return t.Mul(x, mask)
}

// Noise returns random values with mean 0 and deviation 1 from the source of
// Dropout. Without the Training option, they are all zero.
func (t *Tape) Noise(shape ...int) *Var {
	if t.err != nil {
		return t.failed()
	}
	if _, err := tensor.Size(shape); err != nil {
		return t.fail("Noise", ErrShape, "%v", shape)
	}
	y := t.result(shape)
	if t.drop != nil {
		for i := range y.data {
			y.data[i] = float32(t.drop.NormFloat64())
		}
	}
	return y
}
