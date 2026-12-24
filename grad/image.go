package grad

import (
	"github.com/breskos/gopher-deep/internal/kernels"
)

// Conv2D slides filters over images. x is [batch, channels, height, width], w
// [filters, channels, size, size] and b [filters] or nil. The filters move by
// stride; pad adds a border of zeros. The result is
// [batch, filters, (height+2·pad-size)/stride+1, (width+2·pad-size)/stride+1].
func (t *Tape) Conv2D(x, w, b *Var, stride, pad int) *Var {
	if t.on != nil {
		if y := t.on.conv(t, x, w, b, stride, pad, 1); y != nil {
			return y
		}
	}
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
	t.work += int64(len(y.data)) * int64(c.InC*c.Size*c.Size)
	forward, back := c.Scratch()
	if t.run <= 1 || n == 1 { // no goroutines and no allocations
		scratch := t.buffer(forward)
		for i := range n {
			kernels.Conv2D(c, part(y.data, i, out), part(x.data, i, in), w.data, bias, scratch)
		}
		t.release(scratch)
	} else {
		t.eachWithScratch(n, forward, func(i int, scratch []float32) {
			kernels.Conv2D(c, part(y.data, i, out), part(x.data, i, in), w.data, b.values(), scratch)
		})
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		// Every group of images adds up its own gradients of the filters. The
		// groups do not depend on the number of goroutines, so neither does the
		// order of the additions.
		groups := min(n, 8)
		gw, gb := make([][]float32, groups), make([][]float32, groups)
		for g := range groups {
			if w.grad != nil {
				gw[g] = t.buffer(len(w.grad))
			}
			if b != nil && b.grad != nil {
				gb[g] = t.buffer(len(b.grad))
			}
		}
		t.eachWithScratch(groups, back, func(g int, scratch []float32) {
			for i := g * n / groups; i < (g+1)*n/groups; i++ {
				kernels.Conv2DGrad(c, part(x.grad, i, in), gw[g], gb[g], part(y.grad, i, out), part(x.data, i, in), w.data, scratch)
			}
		})
		for g := range groups {
			if gw[g] != nil {
				kernels.Axpy(1, gw[g], w.grad)
			}
			if gb[g] != nil {
				kernels.Axpy(1, gb[g], b.grad)
			}
			t.release(gw[g])
			t.release(gb[g])
		}
	})
}

// values returns the data of v, or nil if v is nil.
func (v *Var) values() []float32 {
	if v == nil {
		return nil
	}
	return v.data
}

// eachWithScratch calls f for 0 to n-1 on several goroutines, each with its own
// scratch memory of the given size.
func (t *Tape) eachWithScratch(n, size int, f func(i int, scratch []float32)) {
	run := kernels.Workers(max(1, min(int(t.run), n)))
	scratch := make([][]float32, run)
	for i := range scratch {
		scratch[i] = t.buffer(size)
	}
	run.Each(n, func(worker, i int) { f(i, scratch[worker]) })
	for _, s := range scratch {
		t.release(s)
	}
}

// pool checks the arguments of a pooling operation.
func (t *Tape) pool(op string, x *Var, size, stride, pad int) (p kernels.Pool, ok bool) {
	if !t.ready(op, x) {
		return p, false
	}
	if d := len(x.shape); d < 3 || size < 1 || min(x.shape[d-1], x.shape[d-2])+2*pad < size {
		t.fail(op, ErrShape, "input %v and window %d", x.shape, size)
		return p, false
	}
	if stride < 1 || pad < 0 || pad > size/2 {
		t.fail(op, ErrValue, "window %d, stride %d, padding %d", size, stride, pad)
		return p, false
	}
	h, w := x.Dim(-2), x.Dim(-1)
	return kernels.Pool{N: len(x.data) / (h * w), H: h, W: w, Size: size, Stride: stride, Pad: pad}, true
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
// last two dimensions. The windows are stride values apart. pad is the width of
// a border around the input that is never chosen, at most half the size.
func (t *Tape) MaxPool2D(x *Var, size, stride, pad int) *Var {
	if t.on != nil {
		if y := t.on.pool(t, x, size, stride, pad, true); y != nil {
			return y
		}
	}
	p, ok := t.pool("MaxPool2D", x, size, stride, pad)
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
// two dimensions. The windows are stride values apart. pad is the width of a
// border of zeros around the input, at most half the size.
func (t *Tape) AvgPool2D(x *Var, size, stride, pad int) *Var {
	if t.on != nil {
		if y := t.on.pool(t, x, size, stride, pad, false); y != nil {
			return y
		}
	}
	p, ok := t.pool("AvgPool2D", x, size, stride, pad)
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
	if t.on != nil {
		if y := t.on.meanLast(t, x, n); y != nil {
			return y
		}
	}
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
// Otherwise, and if mean is frozen, the running averages are used.
func (t *Tape) BatchNorm(x, gain, shift *Var, mean, variance *Param, momentum float64) *Var {
	if t.on != nil {
		if y := t.on.batchNorm(t, x, gain, shift, mean, variance, momentum); y != nil {
			return y
		}
	}
	if !t.ready("BatchNorm", x, gain, shift) {
		return t.failed()
	}
	c := x.Dim(1)
	if len(gain.data) != c || len(shift.data) != c || mean.Value.Len() != c || variance.Value.Len() != c || c == 0 {
		return t.fail("BatchNorm", ErrShape, "input %v and %d channels", x.shape, len(gain.data))
	}
	n := x.shape[0]
	size := len(x.data) / (n * c)
	count := n * size // values per channel, in all parts of a Split
	batch := t.Training() && (count > 1 || t.team != nil) && !mean.Frozen
	mu, va := mean.Value.Data(), variance.Value.Data()
	if batch {
		m, v := t.newVar(mean.Value.Shape()), t.newVar(mean.Value.Shape())
		m.data, v.data, m.owned, v.owned = t.buffer(c), t.buffer(c), true, true
		average := func(count int) {
			if t.again {
				return // the first time has moved them
			}
			// One bad batch must not spoil the averages for good.
			if s := kernels.Sum(m.data) + kernels.Sum(v.data); s-s == 0 {
				// The averages estimate the variance of all data, not only of this
				// batch, like in PyTorch.
				unbiased := float32(count) / float32(count-1)
				for i := range c {
					mu[i] += float32(momentum) * (m.data[i] - mu[i])
					va[i] += float32(momentum) * (unbiased*v.data[i] - va[i])
				}
			}
		}
		if t.team == nil {
			kernels.Moments(m.data, v.data, x.data, n, c, size)
			average(count)
		} else {
			// Every part has its own mean, sum of squared differences and count.
			own := make([]float64, 2*c+1)
			at := 2 * c
			kernels.PartMoments(own, x.data, n, c, size)
			ok := t.team.meet(t.member, own, func(all [][]float64) {
				total := kernels.JoinMoments(m.data, v.data, all)
				average(int(total))
				for _, o := range all {
					o[at] = total
					for i := range c {
						o[i], o[c+i] = float64(m.data[i]), float64(v.data[i])
					}
				}
			})
			if !ok {
				return t.Fail(errAlone)
			}
			count = int(own[at])
			for i := range c {
				m.data[i], v.data[i] = float32(own[i]), float32(own[c+i])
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
		var share func([]float64)
		if t.team != nil && batch {
			share = func(sums []float64) {
				t.team.meet(t.member, sums, addAll)
			}
		}
		kernels.BatchNormGrad(x.grad, gain.grad, shift.grad, y.grad, x.data, m, v, gain.data, n, c, size, count, batch, share)
	})
}

// addAll replaces the values of every part by the sum of all.
func addAll(all [][]float64) {
	for i := range all[0] {
		var s float64
		for _, v := range all {
			s += v[i]
		}
		for _, v := range all {
			v[i] = s
		}
	}
}

// Normalize subtracts mean from every channel of x [batch, channels, ...] and
// divides it by deviation. Both have one fixed value per channel.
func (t *Tape) Normalize(x *Var, mean, deviation []float32) *Var {
	if !t.ready("Normalize", x) {
		return t.failed()
	}
	c := x.Dim(1)
	if c == 0 || len(mean) != c || len(deviation) != c {
		return t.fail("Normalize", ErrShape, "input %v, %d mean values and %d deviations", x.shape, len(mean), len(deviation))
	}
	size := len(x.data) / (x.shape[0] * c)
	y := t.result(x.shape, x)
	for o := 0; o < len(x.data); o += size {
		m, scale := mean[o/size%c], 1/deviation[o/size%c]
		dst := y.data[o : o+size]
		for i, v := range x.data[o : o+size] {
			dst[i] = (v - m) * scale
		}
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for o := 0; o < len(x.data); o += size {
			kernels.Axpy(1/deviation[o/size%c], y.grad[o:o+size], x.grad[o:o+size])
		}
	})
}

// GroupNorm normalizes every sample of x [batch, channels, ...] in groups of
// neighboring channels to mean 0 and deviation 1, multiplies every channel by
// gain and adds shift, both [channels]. Unlike BatchNorm it does not depend on
// the other samples.
func (t *Tape) GroupNorm(x, gain, shift *Var, groups int) *Var {
	if t.on != nil {
		if y := t.on.groupNorm(t, x, gain, shift, groups); y != nil {
			return y
		}
	}
	if !t.ready("GroupNorm", x, gain, shift) {
		return t.failed()
	}
	c := x.Dim(1)
	if c == 0 || len(gain.data) != c || len(shift.data) != c {
		return t.fail("GroupNorm", ErrShape, "input %v, gain %v, shift %v", x.shape, gain.shape, shift.shape)
	}
	if groups < 1 || c%groups != 0 {
		return t.fail("GroupNorm", ErrValue, "%d channels cannot be divided into %d groups", c, groups)
	}
	n := len(x.data) / x.shape[0]
	y := t.result(x.shape, x, gain, shift)
	for i := range x.shape[0] {
		kernels.GroupNorm(part(y.data, i, n), part(x.data, i, n), gain.data, shift.data, groups)
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i := range x.shape[0] {
			kernels.GroupNormGrad(part(x.grad, i, n), gain.grad, shift.grad, part(y.grad, i, n), part(x.data, i, n), gain.data, groups)
		}
	})
}

// GroupedConv2D is Conv2D with the channels and filters divided into groups:
// every filter sees only the channels of its group, so w has the shape
// [filters, channels/groups, size, size]. With as many groups as channels, it is
// called a depthwise convolution and needs very few weights.
func (t *Tape) GroupedConv2D(x, w, b *Var, stride, pad, groups int) *Var {
	if groups == 1 {
		return t.Conv2D(x, w, b, stride, pad)
	}
	if t.on != nil {
		if y := t.on.conv(t, x, w, b, stride, pad, groups); y != nil {
			return y
		}
	}
	if !t.ready("GroupedConv2D", x, w) || b != nil && !t.ready("GroupedConv2D", b) {
		return t.failed()
	}
	if stride < 1 || pad < 0 || groups < 1 {
		return t.fail("GroupedConv2D", ErrValue, "stride %d, padding %d, %d groups", stride, pad, groups)
	}
	if len(x.shape) != 4 || len(w.shape) != 4 || x.shape[1] != w.shape[1]*groups || w.shape[0]%groups != 0 || w.shape[2] != w.shape[3] ||
		min(x.shape[2], x.shape[3])+2*pad < w.shape[2] || b != nil && len(b.data) != w.shape[0] {
		return t.fail("GroupedConv2D", ErrShape, "input %v, filters %v, padding %d, %d groups", x.shape, w.shape, pad, groups)
	}
	c := kernels.Conv{InC: w.shape[1], H: x.shape[2], W: x.shape[3], OutC: w.shape[0] / groups, Size: w.shape[2], Stride: stride, Pad: pad}
	n, in, out := x.shape[0], c.InC*c.H*c.W, c.OutC*c.OutH()*c.OutW()
	inputs := []*Var{x, w}
	var gb []float32
	if b != nil {
		inputs, gb = append(inputs, b), b.grad
	}
	y := t.result([]int{n, w.shape[0], c.OutH(), c.OutW()}, inputs...)
	t.work += int64(len(y.data)) * int64(c.InC*c.Size*c.Size)
	forward, back := c.Scratch()
	size := len(w.data) / groups
	t.eachWithScratch(n*groups, forward, func(i int, scratch []float32) {
		g := i % groups
		kernels.Conv2D(c, part(y.data, i, out), part(x.data, i, in), part(w.data, g, size), part(b.values(), g, c.OutC), scratch)
	})
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		// The groups have separate weights, so no goroutine disturbs another.
		t.eachWithScratch(groups, back, func(g int, scratch []float32) {
			for s := range n {
				i := s*groups + g
				kernels.Conv2DGrad(c, part(x.grad, i, in), part(w.grad, g, size), part(gb, g, c.OutC), part(y.grad, i, out), part(x.data, i, in), part(w.data, g, size), scratch)
			}
		})
	})
}

// ConvTranspose2D is the reverse of Conv2D in terms of shapes and enlarges
// images: every pixel of x [batch, channels, height, width] adds a filter,
// multiplied by its value, to the result. w has the shape
// [channels, filters, size, size] and b [filters] or is nil. The result has the
// size (height-1)·stride + size - 2·pad.
func (t *Tape) ConvTranspose2D(x, w, b *Var, stride, pad int) *Var {
	if t.on != nil {
		if y := t.on.convTranspose(t, x, w, b, stride, pad); y != nil {
			return y
		}
	}
	if !t.ready("ConvTranspose2D", x, w) || b != nil && !t.ready("ConvTranspose2D", b) {
		return t.failed()
	}
	if stride < 1 || pad < 0 {
		return t.fail("ConvTranspose2D", ErrValue, "stride %d and padding %d", stride, pad)
	}
	if len(x.shape) != 4 || len(w.shape) != 4 || x.shape[1] != w.shape[0] || w.shape[2] != w.shape[3] || b != nil && len(b.data) != w.shape[1] {
		return t.fail("ConvTranspose2D", ErrShape, "input %v and filters %v", x.shape, w.shape)
	}
	size := w.shape[2]
	// The convolution that this operation reverses.
	c := kernels.Conv{
		InC: w.shape[1], H: (x.shape[2]-1)*stride + size - 2*pad, W: (x.shape[3]-1)*stride + size - 2*pad,
		OutC: w.shape[0], Size: size, Stride: stride, Pad: pad,
	}
	if c.H < 1 || c.W < 1 {
		return t.fail("ConvTranspose2D", ErrShape, "nothing is left of %v with filters %v and padding %d", x.shape, w.shape, pad)
	}
	n, in, out := x.shape[0], len(x.data)/x.shape[0], c.InC*c.H*c.W
	inputs := []*Var{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	y := t.result([]int{n, c.InC, c.H, c.W}, inputs...)
	t.work += int64(len(x.data)) * int64(c.InC*c.Size*c.Size)
	forward, back := c.Scratch()
	t.eachWithScratch(n, back, func(i int, scratch []float32) {
		dst := part(y.data, i, out)
		kernels.Conv2DGrad(c, dst, nil, nil, part(x.data, i, in), nil, w.data, scratch)
		for ch, v := range b.values() {
			for k := ch * c.H * c.W; k < (ch+1)*c.H*c.W; k++ {
				dst[k] += v
			}
		}
	})
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		if x.grad != nil {
			t.eachWithScratch(n, forward+in, func(i int, scratch []float32) {
				g := scratch[forward:]
				kernels.Conv2D(c, g, part(y.grad, i, out), w.data, nil, scratch[:forward])
				kernels.Axpy(1, g, part(x.grad, i, in))
			})
		}
		for i := range n {
			if w.grad != nil {
				scratch := t.buffer(back)
				kernels.Conv2DGrad(c, nil, w.grad, nil, part(x.data, i, in), part(y.grad, i, out), w.data, scratch)
				t.release(scratch)
			}
			if b != nil && b.grad != nil {
				for ch := range b.grad {
					b.grad[ch] += float32(kernels.Sum(part(part(y.grad, i, out), ch, c.H*c.W)))
				}
			}
		}
	})
}

// Upsample2D repeats every pixel of x [batch, channels, height, width] factor
// times in both directions.
func (t *Tape) Upsample2D(x *Var, factor int) *Var {
	if t.on != nil {
		if y := t.on.upsample(t, x, factor); y != nil {
			return y
		}
	}
	if !t.ready("Upsample2D", x) {
		return t.failed()
	}
	if len(x.shape) != 4 || factor < 1 {
		return t.fail("Upsample2D", ErrShape, "input %v and factor %d", x.shape, factor)
	}
	h, w := x.shape[2], x.shape[3]
	y := t.result([]int{x.shape[0], x.shape[1], h * factor, w * factor}, x)
	row := w * factor
	for i, v := range x.data {
		plane, r, c := i/(h*w), i/w%h, i%w
		o := (plane*h*factor+r*factor)*row + c*factor
		for range factor {
			for k := o; k < o+factor; k++ {
				y.data[k] = v
			}
			o += row
		}
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i := range x.data {
			plane, r, c := i/(h*w), i/w%h, i%w
			o := (plane*h*factor+r*factor)*row + c*factor
			for range factor {
				for _, g := range y.grad[o : o+factor] {
					x.grad[i] += g
				}
				o += row
			}
		}
	})
}
