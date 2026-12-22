package grad

import (
	"github.com/breskos/gopher-deep/internal/kernels"
)

// Conv2D slides filters over images. x is [batch, channels, height, width], w
// [filters, channels, size, size] and b [filters] or nil. The filters move by
// stride; pad adds a border of zeros. The result is
// [batch, filters, (height+2·pad-size)/stride+1, (width+2·pad-size)/stride+1].
func (t *Tape) Conv2D(x, w, b *Var, stride, pad int) *Var {
	if !t.ready("Conv2D", x, w) || b != nil && !t.ready("Conv2D", b) {
		return t.failed()
	}
	if stride < 1 || pad < 0 {
		return t.fail("Conv2D", ErrValue, "stride %d and padding %d", stride, pad)
	}
	if len(x.shape) != 4 || len(w.shape) != 4 || x.shape[1] != w.shape[1] || w.shape[2] != w.shape[3] ||
		min(x.shape[2], x.shape[3])+2*pad < w.shape[2] {
		return t.fail("Conv2D", ErrShape, "input %v, filters %v and padding %d", x.shape, w.shape, pad)
	}
	needsGrad := x.grad != nil || w.grad != nil
	var bias []float32
	if b != nil {
		if len(b.shape) != 1 || b.shape[0] != w.shape[0] {
			return t.fail("Conv2D", ErrShape, "filters %v and bias %v", w.shape, b.shape)
		}
		needsGrad, bias = needsGrad || b.grad != nil, b.data
	}
	c := kernels.Conv{InC: x.shape[1], H: x.shape[2], W: x.shape[3], OutC: w.shape[0], Size: w.shape[2], Stride: stride, Pad: pad}
	n, in, out := x.shape[0], c.InC*c.H*c.W, c.OutC*c.OutH()*c.OutW()
	y := t.newVar(x.shape)
	y.shape[1], y.shape[2], y.shape[3] = c.OutC, c.OutH(), c.OutW()
	y.data, y.owned = t.buffer(n*out), true
	if needsGrad {
		y.grad = t.buffer(n * out)
	}
	forward, back := c.Scratch()
	scratch := t.buffer(forward)
	for i := range n {
		kernels.Conv2D(c, part(y.data, i, out), part(x.data, i, in), w.data, bias, scratch)
	}
	t.release(scratch)
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		var gb []float32
		if b != nil {
			gb = b.grad
		}
		scratch := t.buffer(back)
		for i := range n {
			kernels.Conv2DGrad(c, part(x.grad, i, in), w.grad, gb, part(y.grad, i, out), part(x.data, i, in), w.data, scratch)
		}
		t.release(scratch)
	})
}

// pool checks the arguments of a pooling operation.
func (t *Tape) pool(op string, x *Var, size int) (p kernels.Pool, ok bool) {
	if !t.ready(op, x) {
		return p, false
	}
	if d := len(x.shape); d < 3 || size < 1 || min(x.shape[d-1], x.shape[d-2]) < size {
		t.fail(op, ErrShape, "input %v and window %d", x.shape, size)
		return p, false
	}
	h, w := x.Dim(-2), x.Dim(-1)
	return kernels.Pool{N: len(x.data) / (h * w), H: h, W: w, Size: size}, true
}

// pooled returns the Var for the result of a pooling operation.
func (t *Tape) pooled(x *Var, p kernels.Pool) *Var {
	d, n := len(x.shape), p.N*p.OutH()*p.OutW()
	y := t.newVar(x.shape)
	y.shape[d-2], y.shape[d-1] = p.OutH(), p.OutW()
	y.data, y.owned = t.buffer(n), true
	if x.grad != nil {
		y.grad = t.buffer(n)
	}
	return y
}

// MaxPool2D returns the maximum of every window of size×size values of the
// last two dimensions. The windows do not overlap.
func (t *Tape) MaxPool2D(x *Var, size int) *Var {
	p, ok := t.pool("MaxPool2D", x, size)
	if !ok {
		return t.failed()
	}
	y := t.pooled(x, p)
	if y.grad == nil {
		kernels.MaxPool(p, y.data, x.data, nil)
		return y
	}
	from := make([]int32, len(y.data))
	kernels.MaxPool(p, y.data, x.data, from)
	return t.record(y, func() { kernels.MaxPoolGrad(x.grad, y.grad, from) })
}

// AvgPool2D returns the mean of every window of size×size values of the last
// two dimensions. The windows do not overlap.
func (t *Tape) AvgPool2D(x *Var, size int) *Var {
	p, ok := t.pool("AvgPool2D", x, size)
	if !ok {
		return t.failed()
	}
	y := t.pooled(x, p)
	kernels.AvgPool(p, y.data, x.data)
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { kernels.AvgPoolGrad(p, x.grad, y.grad) })
}

// MeanLast returns the mean over the last n dimensions, for example over the
// height and width of images.
func (t *Tape) MeanLast(x *Var, n int) *Var {
	if !t.ready("MeanLast", x) {
		return t.failed()
	}
	if n < 1 || n >= len(x.shape) {
		return t.fail("MeanLast", ErrShape, "%d dimensions of %v", n, x.shape)
	}
	y := t.result(x.shape[:len(x.shape)-n], x)
	size := len(x.data) / len(y.data)
	for i := range y.data {
		y.data[i] = float32(kernels.Sum(part(x.data, i, size)) / float64(size))
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i, g := range y.grad {
			g /= float32(size)
			for k := i * size; k < (i+1)*size; k++ {
				x.grad[k] += g
			}
		}
	})
}

// BatchNorm normalizes every channel of x [batch, channels, ...] to mean 0 and
// deviation 1, multiplies it by gain and adds shift, both [channels].
//
// During training, mean and variance are computed from the batch, and the
// running averages move towards them by the share momentum (typically 0.1).
// Otherwise the running averages are used.
func (t *Tape) BatchNorm(x, gain, shift *Var, mean, variance *Param, momentum float64) *Var {
	if !t.ready("BatchNorm", x, gain, shift) {
		return t.failed()
	}
	c := x.Dim(1)
	if len(gain.data) != c || len(shift.data) != c || mean.Value.Len() != c || variance.Value.Len() != c || c == 0 {
		return t.fail("BatchNorm", ErrShape, "input %v and %d channels", x.shape, len(gain.data))
	}
	n := x.shape[0]
	size := len(x.data) / (n * c)
	batch := t.Training() && n*size > 1
	mu, va := mean.Value.Data(), variance.Value.Data()
	if batch {
		m, v := t.newVar(mean.Value.Shape()), t.newVar(mean.Value.Shape())
		m.data, v.data, m.owned, v.owned = t.buffer(c), t.buffer(c), true, true
		kernels.Moments(m.data, v.data, x.data, n, c, size)
		// One bad batch must not spoil the averages for good.
		if s := kernels.Sum(m.data) + kernels.Sum(v.data); s-s == 0 {
			for i := range c {
				mu[i] += float32(momentum) * (m.data[i] - mu[i])
				va[i] += float32(momentum) * (v.data[i] - va[i])
			}
		}
		mu, va = m.data, v.data
	}
	y := t.result(x.shape, x, gain, shift)
	kernels.BatchNorm(y.data, x.data, mu, va, gain.data, shift.data, n, c, size)
	if y.grad == nil {
		return y
	}
	m, v := mu, va
	return t.record(y, func() {
		kernels.BatchNormGrad(x.grad, gain.grad, shift.grad, y.grad, x.data, m, v, gain.data, n, c, size, batch)
	})
}
