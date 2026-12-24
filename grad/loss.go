package grad

import (
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

func (t *Tape) softmax(op string, x *Var, forward func(y, x []float32, n int), back func(gx, gy, y []float32, n int)) *Var {
	if t.on != nil {
		if y := t.on.softmax(t, x, op == "LogSoftmax", softmaxMask{}); y != nil {
			return y
		}
	}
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
	if t.on != nil {
		if y := t.on.crossEntropy(t, x, classes); y != nil {
			return y
		}
	}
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
	return t.derive(t.record(y, func() { kernels.MSEGrad(x.grad, want.grad, y.grad[0], x.data, want.data) }), step{kind: mseStep, a: x, b: want})
}

// target returns the loss of x compared with want of the same shape. The
// gradient flows only to x.
func (t *Tape) target(op string, x, want *Var, forward func(x, want []float32) float64, back func(gx []float32, g float32, x, want []float32)) *Var {
	if !t.ready(op, x, want) {
		return t.failed()
	}
	if !slices.Equal(x.shape, want.shape) {
		return t.fail(op, ErrShape, "%v and %v", x.shape, want.shape)
	}
	y := t.result(nil, x)
	y.data[0] = float32(forward(x.data, want.data))
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { back(x.grad, y.grad[0], x.data, want.data) })
}

// SoftCrossEntropy returns the mean classification loss of the raw outputs x
// [..., classes] for targets that are probabilities instead of single classes,
// as in label smoothing or distillation. want has the shape of x. A row can be
// scaled to change its weight; a row of zeros is ignored but counts for the
// mean. No gradient flows to want.
func (t *Tape) SoftCrossEntropy(x, want *Var) *Var {
	n := max(x.Dim(-1), 1)
	return t.target("SoftCrossEntropy", x, want,
		func(x, want []float32) float64 { return kernels.SoftCrossEntropy(x, want, n) },
		func(gx []float32, g float32, x, want []float32) { kernels.SoftCrossEntropyGrad(gx, g, x, want, n) })
}

// BinaryCrossEntropy returns the mean loss of independent yes-or-no answers.
// x holds raw outputs; do not apply Sigmoid before. want has the same shape
// and holds 1 for yes and 0 for no, or a probability. No gradient flows to
// want.
func (t *Tape) BinaryCrossEntropy(x, want *Var) *Var {
	return t.target("BinaryCrossEntropy", x, want, kernels.BinaryCrossEntropy[float32], kernels.BinaryCrossEntropyGrad[float32])
}

// Huber returns the mean of a loss that is half the squared difference for
// differences up to delta and grows only linearly beyond, so single wild
// targets matter less than with MSE. No gradient flows to want.
func (t *Tape) Huber(x, want *Var, delta float64) *Var {
	if t.err == nil && !(delta > 0 && delta <= math.MaxFloat32) {
		return t.fail("Huber", ErrValue, "delta must be positive, got %v", delta)
	}
	return t.target("Huber", x, want,
		func(x, want []float32) float64 { return kernels.Huber(x, want, delta) },
		func(gx []float32, g float32, x, want []float32) { kernels.HuberGrad(gx, g, x, want, delta) })
}

// Quantiles returns the mean loss of predictions for several levels, also called
// pinball loss. Every row of x [..., levels] holds one value per level, and want
// has one target per row. With a level of 0.9, x learns the value that 90 % of
// the targets stay below. No gradient flows to want.
func (t *Tape) Quantiles(x, want *Var, levels ...float64) *Var {
	if !t.ready("Quantiles", x, want) {
		return t.failed()
	}
	for _, q := range levels {
		if !(q > 0 && q < 1) {
			return t.fail("Quantiles", ErrValue, "levels must be between 0 and 1, got %v", q)
		}
	}
	if len(levels) == 0 || x.Dim(-1) != len(levels) || len(want.data)*len(levels) != len(x.data) {
		return t.fail("Quantiles", ErrShape, "%v for %d levels and targets %v", x.shape, len(levels), want.shape)
	}
	levels = slices.Clone(levels)
	y := t.result(nil, x)
	y.data[0] = float32(kernels.Pinball(x.data, want.data, levels))
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { kernels.PinballGrad(x.grad, y.grad[0], x.data, want.data, levels) })
}

// CTC returns the loss for texts whose position is unknown (connectionist
// temporal classification), for example for speech: every row of x
// [samples, steps, classes] says which letter begins, or with class 0 that none
// does. labels holds the same number of classes per sample, filled up with
// negative ones. The loss is the mean over all labels.
//
// A text needs at least as many steps as it has labels, and one more for every
// label that equals the one before it.
func (t *Tape) CTC(x *Var, labels []int) *Var {
	if !t.ready("CTC", x) {
		return t.failed()
	}
	if x.Dims() != 3 || len(x.data) == 0 || len(labels)%x.shape[0] != 0 {
		return t.fail("CTC", ErrShape, "%v and %d labels, need [samples, steps, classes] and the same number per sample", x.shape, len(labels))
	}
	samples, steps, n := x.shape[0], x.shape[1], x.shape[2]
	texts := make([][]int, samples)
	for i := range texts {
		per := len(labels) / samples
		need := 0
		for _, c := range labels[i*per : (i+1)*per] {
			if c < 0 {
				continue
			}
			if c == 0 || c >= n {
				return t.fail("CTC", ErrValue, "sample %d: label %d, need 1 to %d", i, c, n-1)
			}
			if k := len(texts[i]); k > 0 && texts[i][k-1] == c {
				need++
			}
			need++
			texts[i] = append(texts[i], c)
		}
		if need > steps {
			return t.fail("CTC", ErrValue, "sample %d: the text needs %d steps, there are %d", i, need, steps)
		}
	}
	y := t.result(nil, x)
	size := steps * n
	var slope []float32
	if y.grad != nil {
		slope = make([]float32, len(x.data))
	}
	losses := make([]float64, samples)
	t.run.Do(samples, 40*steps*(n+4*len(labels)/samples), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			var g []float32
			if slope != nil {
				g = slope[i*size : (i+1)*size]
			}
			losses[i] = kernels.CTC(g, x.data[i*size:(i+1)*size], texts[i], n)
		}
	})
	var sum float64
	letters := 0
	for i, l := range losses {
		sum += l
		letters += len(texts[i])
	}
	letters = max(letters, 1)
	y.data[0] = float32(sum / float64(letters))
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		kernels.Axpy(y.grad[0]/float32(letters), slope, x.grad)
	})
}
