package grad

import (
	"errors"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Int8Weights are weights that were rounded to whole numbers from -127 to 127, with one
// step size for every output. Predictions with them are faster and nearly as exact.
type Int8Weights struct {
	w     *kernels.Int8
	shape []int
}

// NewInt8Weights rounds the weights [out, in] of a dense layer or the filters
// [filters, channels, size, size] of a convolution.
func NewInt8Weights(p *Param) (*Int8Weights, error) {
	if p == nil || p.Value == nil {
		return nil, errors.New("grad: no weights")
	}
	shape, w := p.Value.Shape(), &Int8Weights{shape: p.Value.Shape()}
	switch {
	case len(shape) == 2:
		w.w = kernels.NewInt8(p.Value.Data(), shape[0], shape[1], func(i int) int { return i })
	case len(shape) == 4 && shape[2] == shape[3]:
		w.w = kernels.NewConvInt8(p.Value.Data(), shape[0], shape[1], shape[2])
	default:
		return nil, errors.New("grad: only dense layers and convolutions of images work with int8")
	}
	if w.w == nil {
		return nil, errors.New("grad: weights that are not finite, or too many inputs for int8")
	}
	return w, nil
}

// errInt8 is reported if a gradient is wanted.
var errInt8 = errors.New("operations with int8 have no gradients")

// small checks the arguments of an operation with rounded weights.
func (t *Tape) small(op string, x *Var, w *Int8Weights, b *Var, dims int) bool {
	if !t.ready(op, x) || b != nil && !t.ready(op, b) {
		return false
	}
	switch {
	case w == nil || len(w.shape) != dims:
		t.fail(op, ErrValue, "no suitable weights")
	case b != nil && !slices.Equal(b.shape, w.shape[:1]):
		t.fail(op, ErrShape, "weights %v and bias %v", w.shape, b.shape)
	case x.grad != nil || b != nil && b.grad != nil:
		t.Fail(errInt8)
	}
	return t.err == nil
}

// LinearInt8 is Linear with rounded weights, for predictions. The values of every row of x
// are rounded to 128 steps between the smallest and the largest one. b may be nil.
func (t *Tape) LinearInt8(x *Var, w *Int8Weights, b *Var) *Var {
	if !t.small("LinearInt8", x, w, b, 2) {
		return t.failed()
	}
	d := len(x.shape)
	if x.shape[d-1] != w.w.In {
		return t.fail("LinearInt8", ErrShape, "input %v and weights %v", x.shape, w.shape)
	}
	m := len(x.data) / w.w.In
	y := t.newVar(x.shape)
	y.shape[d-1] = w.w.Out
	y.data, y.owned = t.buffer(m*w.w.Out), true
	t.work += int64(m) * int64(w.w.In) * int64(w.w.Out) / 4
	kernels.LinearInt8(t.run, y.data, x.data, w.w, b.values(), m)
	return y
}

// Conv2DInt8 is Conv2D with rounded filters, for predictions. The values of every image are
// rounded to 128 steps between the smallest and the largest one. b may be nil.
func (t *Tape) Conv2DInt8(x *Var, w *Int8Weights, b *Var, stride, pad int) *Var {
	if !t.small("Conv2DInt8", x, w, b, 4) {
		return t.failed()
	}
	if stride < 1 || pad < 0 {
		return t.fail("Conv2DInt8", ErrValue, "stride %d, padding %d", stride, pad)
	}
	if len(x.shape) != 4 || x.shape[1] != w.shape[1] || min(x.shape[2], x.shape[3])+2*pad < w.shape[2] {
		return t.fail("Conv2DInt8", ErrShape, "input %v, filters %v and padding %d", x.shape, w.shape, pad)
	}
	c := kernels.Conv{InC: x.shape[1], H: x.shape[2], W: x.shape[3], OutC: w.shape[0], Size: w.shape[2], Stride: stride, Pad: pad}
	n, in, out := x.shape[0], c.InC*c.H*c.W, c.OutC*c.OutH()*c.OutW()
	y := t.newVar(x.shape)
	y.shape[1], y.shape[2], y.shape[3] = c.OutC, c.OutH(), c.OutW()
	y.data, y.owned = t.buffer(n*out), true
	t.work += int64(n) * int64(c.Work()) / 4
	if t.run <= 1 || n == 1 {
		for i := range n {
			kernels.Conv2DInt8(t.run, c, part(y.data, i, out), part(x.data, i, in), w.w, b.values())
		}
		return y
	}
	t.run.Each(n, func(_, i int) {
		kernels.Conv2DInt8(1, c, part(y.data, i, out), part(x.data, i, in), w.w, b.values())
	})
	return y
}
