package grad

import (
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

func (t *Tape) softmax(op string, x *Var, forward func(y, x []float32, n int), back func(gx, gy, y []float32, n int)) *Var {
	if !t.ready(op, x) {
		return t.failed()
	}
	n := x.Dim(-1)
	if n == 0 {
		return t.fail(op, ErrShape, "a single value has no classes")
	}
	y := t.result(x.shape, x)
	forward(y.data, x.data, n)
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { back(x.grad, y.grad, y.data, n) })
}

// Softmax turns the last dimension into probabilities that add up to 1.
func (t *Tape) Softmax(x *Var) *Var {
	return t.softmax("Softmax", x, kernels.Softmax[float32], kernels.SoftmaxGrad[float32])
}

// LogSoftmax returns the logarithm of Softmax, computed without losing small
// probabilities.
func (t *Tape) LogSoftmax(x *Var) *Var {
	return t.softmax("LogSoftmax", x, kernels.LogSoftmax[float32], kernels.LogSoftmaxGrad[float32])
}

// CrossEntropy returns the mean classification loss of the raw outputs x
// [..., classes]; do not apply Softmax before. classes holds the index of the
// right class for every row. Rows with a negative class are ignored, for
// example padding.
func (t *Tape) CrossEntropy(x *Var, classes []int) *Var {
	if !t.ready("CrossEntropy", x) {
		return t.failed()
	}
	n := x.Dim(-1)
	if n == 0 || len(classes) != len(x.data)/n {
		return t.fail("CrossEntropy", ErrShape, "%v and %d classes", x.shape, len(classes))
	}
	if top := slices.Max(classes); top >= n {
		return t.fail("CrossEntropy", ErrValue, "class %d of %d", top, n)
	}
	y := t.result(nil, x)
	y.data[0] = float32(kernels.CrossEntropy(x.data, classes, n))
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { kernels.CrossEntropyGrad(x.grad, y.grad[0], x.data, classes, n) })
}

// MSE returns the mean squared error between x and want, which must have the
// same shape.
func (t *Tape) MSE(x, want *Var) *Var {
	if !t.ready("MSE", x, want) {
		return t.failed()
	}
	if !slices.Equal(x.shape, want.shape) {
		return t.fail("MSE", ErrShape, "%v and %v", x.shape, want.shape)
	}
	y := t.result(nil, x, want)
	y.data[0] = float32(kernels.MSE(x.data, want.data))
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { kernels.MSEGrad(x.grad, want.grad, y.grad[0], x.data, want.data) })
}
