package grad

import (
	"cmp"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/internal/kernels"
)

// The functions of this file run an operation on the device. They return nil if
// it has to run on the CPU instead, also for wrong arguments, so that all errors
// come from one place.

type memories = []device.Memory

func bit(b bool) int {
	if b {
		return 1
	}
	return 0
}

// linear computes x·wᵀ + b.
func (o *onDevice) linear(t *Tape, x, w, b *Var) *Var {
	if x == nil || w == nil || len(w.shape) != 2 || x.Dim(-1) != w.shape[1] || b != nil && !slices.Equal(b.shape, w.shape[:1]) {
		return nil
	}
	out, in := w.shape[0], w.shape[1]
	m := x.size() / in
	work := int64(m) * int64(in) * int64(out)
	inputs := []*Var{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	if !o.takes(t, work, inputs...) {
		return nil
	}
	t.work += work
	y := o.result(t, append(slices.Clone(x.shape[:len(x.shape)-1]), out), inputs...)
	mx, mw, my := o.value(t, x), o.value(t, w), y.place.value.memory
	o.run(t, device.MatMul, memories{my, mx, mw}, []int{1, m, in, out, 0, 1, 0})
	if b != nil {
		o.run(t, device.Copy, memories{my, o.value(t, b)}, []int{1, 0, 0, m, out, 0, out, 1, 1})
	}
	return o.record(t, y, func(gy device.Memory) {
		if needs(x) {
			gx, add := o.sum(t, x)
			o.run(t, device.MatMul, memories{gx, gy, mw}, []int{1, m, out, in, 0, 0, add})
		}
		if needs(w) {
			gw, add := o.sum(t, w)
			o.run(t, device.MatMul, memories{gw, gy, mx}, []int{1, out, m, in, 1, 0, add})
		}
		if needs(b) {
			gb, add := o.sum(t, b)
			o.run(t, device.SumOuter, memories{gb, gy}, []int{add}, 1)
		}
	})
}

func (o *onDevice) matMul(t *Tape, a, b *Var) *Var {
	if a == nil || b == nil {
		return nil
	}
	da, db := len(a.shape), len(b.shape)
	if da < 2 || db < 2 || a.shape[da-1] != b.shape[db-2] || db > 2 && !slices.Equal(a.shape[:da-2], b.shape[:db-2]) {
		return nil
	}
	return o.product(t, a, b, db == 2, false)
}

// product multiplies pairs of matrices, or all of a with a single b. With turn,
// the matrices of b are stored as [columns, rows].
func (o *onDevice) product(t *Tape, a, b *Var, single, turn bool) *Var {
	if t.err != nil {
		return nil
	}
	da, db := len(a.shape), len(b.shape)
	k, n := b.shape[db-2], b.shape[db-1]
	if turn {
		k, n = n, k
	}
	m, batch := a.size()/k, 1
	if !single {
		m = a.shape[da-2]
		batch = a.size() / (m * k)
	}
	work := int64(batch) * int64(m) * int64(k) * int64(n)
	if !o.takes(t, work, a, b) {
		return nil
	}
	t.work += work
	y := o.result(t, append(slices.Clone(a.shape[:da-1]), n), a, b)
	ma, mb := o.value(t, a), o.value(t, b)
	o.run(t, device.MatMul, memories{y.place.value.memory, ma, mb}, []int{batch, m, k, n, 0, bit(turn), 0})
	return o.record(t, y, func(gy device.Memory) {
		if needs(a) {
			ga, add := o.sum(t, a)
			o.run(t, device.MatMul, memories{ga, gy, mb}, []int{batch, m, n, k, 0, bit(!turn), add})
		}
		if !needs(b) {
			return
		}
		gb, add := o.sum(t, b)
		if turn {
			o.run(t, device.MatMul, memories{gb, gy, ma}, []int{batch, n, m, k, 1, 0, add})
		} else {
			o.run(t, device.MatMul, memories{gb, ma, gy}, []int{batch, k, m, n, 1, 0, add})
		}
	})
}

func (o *onDevice) conv(t *Tape, x, w, b *Var, stride, pad, groups int) *Var {
	if x == nil || w == nil || stride < 1 || pad < 0 || groups < 1 || len(x.shape) != 4 || len(w.shape) != 4 ||
		x.shape[1] != w.shape[1]*groups || w.shape[2] != w.shape[3] || min(x.shape[2], x.shape[3])+2*pad < w.shape[2] ||
		b != nil && !slices.Equal(b.shape, w.shape[:1]) {
		return nil
	}
	if groups > 1 && (w.shape[1] != 1 || w.shape[0] != groups) {
		return nil
	}
	n, in, h, wide, out, size := x.shape[0], x.shape[1], x.shape[2], x.shape[3], w.shape[0], w.shape[2]
	oh, ow := (h+2*pad-size)/stride+1, (wide+2*pad-size)/stride+1
	work := int64(n*out*oh*ow) * int64(w.shape[1]*size*size)
	inputs := []*Var{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	if !o.takes(t, work, inputs...) {
		return nil
	}
	t.work += work
	y := o.result(t, []int{n, out, oh, ow}, inputs...)
	mx, mw := o.value(t, x), o.value(t, w)
	var shift device.Memory
	if b != nil {
		shift = o.value(t, b)
	}
	ints := func(add int) []int { return []int{n, in, h, wide, out, size, stride, pad, groups, add} }
	o.run(t, device.Conv, memories{y.place.value.memory, mx, mw, shift}, ints(0))
	return o.record(t, y, func(gy device.Memory) {
		if needs(x) {
			gx, add := o.sum(t, x)
			o.run(t, device.ConvBack, memories{gx, gy, mw}, ints(add))
		}
		if needs(w) {
			gw, add := o.sum(t, w)
			o.run(t, device.ConvWeights, memories{gw, gy, mx}, ints(add))
		}
		if needs(b) {
			o.channels(t, b, gy, n)
		}
	})
}

// channels adds the sum of every channel of m [n, channels, ...] to the gradient
// of v [channels].
func (o *onDevice) channels(t *Tape, v *Var, m device.Memory, n int) {
	c := v.size()
	sums := o.alloc(t, n*c)
	o.run(t, device.SumInner, memories{sums, m}, []int{0}, 1)
	g, add := o.sum(t, v)
	o.run(t, device.SumOuter, memories{g, sums}, []int{add}, 1)
	o.release(sums)
}

func (o *onDevice) convTranspose(t *Tape, x, w, b *Var, stride, pad int) *Var {
	if x == nil || w == nil || stride < 1 || pad < 0 || len(x.shape) != 4 || len(w.shape) != 4 || x.shape[1] != w.shape[0] ||
		w.shape[2] != w.shape[3] || b != nil && !slices.Equal(b.shape, w.shape[1:2]) {
		return nil
	}
	n, c, size := x.shape[0], w.shape[1], w.shape[2]
	h, wide := (x.shape[2]-1)*stride+size-2*pad, (x.shape[3]-1)*stride+size-2*pad
	work := int64(x.size()) * int64(c*size*size)
	inputs := []*Var{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	if h < 1 || wide < 1 || !o.takes(t, work, inputs...) {
		return nil
	}
	t.work += work
	y := o.result(t, []int{n, c, h, wide}, inputs...)
	mx, mw, my := o.value(t, x), o.value(t, w), y.place.value.memory
	ints := func(add int) []int { return []int{n, c, h, wide, w.shape[0], size, stride, pad, 1, add} }
	o.run(t, device.ConvBack, memories{my, mx, mw}, ints(0))
	if b != nil {
		each := h * wide
		o.run(t, device.Copy, memories{my, o.value(t, b)}, []int{1, 0, 0, n, c * each, 0, c, each, 1, each, 1, 0})
	}
	return o.record(t, y, func(gy device.Memory) {
		if needs(x) {
			gx, add := o.sum(t, x)
			o.run(t, device.Conv, memories{gx, gy, mw, nil}, ints(add))
		}
		if needs(w) {
			gw, add := o.sum(t, w)
			o.run(t, device.ConvWeights, memories{gw, mx, gy}, ints(add))
		}
		if needs(b) {
			o.channels(t, b, gy, n)
		}
	})
}

// apply runs a function that the device knows.
func (o *onDevice) apply(t *Tape, f kernels.Func, x *Var) *Var {
	known := map[kernels.Func]int{
		kernels.ReLU: device.ReLU, kernels.Sigmoid: device.Sigmoid, kernels.Tanh: device.Tanh, kernels.Exp: device.Exp,
		kernels.Log: device.Log, kernels.Sqrt: device.Sqrt, kernels.Abs: device.Abs, kernels.SiLU: device.SiLU, kernels.GELU: device.GELU,
		kernels.Softplus: device.Softplus, kernels.Mish: device.Mish, kernels.HardSwish: device.HardSwish,
	}
	if k, ok := known[f]; ok {
		return o.unary(t, k, x, 0, 0)
	}
	return nil
}

func (o *onDevice) clamp(t *Tape, x *Var, low, high float64) *Var {
	if !(low <= high) {
		return nil
	}
	return o.unary(t, device.Clamp, x, low, high)
}

func (o *onDevice) unary(t *Tape, f int, x *Var, a, b float64) *Var {
	if !o.takes(t, 0, x) {
		return nil
	}
	fa, fb := float32(a), float32(b)
	y := o.result(t, x.shape, x)
	mx, my := o.value(t, x), y.place.value.memory
	o.run(t, device.Unary, memories{my, mx}, []int{f, 0}, fa, fb)
	return o.record(t, y, func(gy device.Memory) {
		gx, add := o.sum(t, x)
		if f == device.Linear {
			o.run(t, device.Unary, memories{gx, gy}, []int{f, add}, fa, 0)
			return
		}
		o.run(t, device.UnaryBack, memories{gx, gy, mx, my}, []int{f, add}, fa, fb)
	})
}

// binary runs Add, Sub, Mul and Div.
func (o *onDevice) binary(t *Tape, op string, a, b *Var) *Var {
	if a == nil || b == nil {
		return nil
	}
	if b.size() != 1 && (len(b.shape) > len(a.shape) || !slices.Equal(a.shape[len(a.shape)-len(b.shape):], b.shape)) {
		return nil
	}
	f := map[string]int{"Add": device.Add, "Sub": device.Sub, "Mul": device.Mul, "Div": device.Div}[op]
	return o.combine(t, f, a, b, 1)
}

// combine computes a and b, where every value of b counts for a number of
// neighbors in a.
func (o *onDevice) combine(t *Tape, f int, a, b *Var, every int) *Var {
	if !o.takes(t, 0, a, b) {
		return nil
	}
	y := o.result(t, a.shape, a, b)
	ma, mb, my := o.value(t, a), o.value(t, b), y.place.value.memory
	o.run(t, device.Binary, memories{my, ma, mb}, []int{f, 0, every}, 1)
	return o.record(t, y, func(gy device.Memory) {
		if needs(a) {
			ga, add := o.sum(t, a)
			if f == device.Mul || f == device.Div {
				o.run(t, device.Binary, memories{ga, gy, mb}, []int{f, add, every}, 1)
			} else {
				o.run(t, device.Unary, memories{ga, gy}, []int{device.Linear, add}, 1, 0)
			}
		}
		if !needs(b) {
			return
		}
		g, factor := gy, float32(1)
		var own device.Memory
		switch f {
		case device.Sub:
			factor = -1
		case device.Mul:
			own = o.alloc(t, a.size())
			o.run(t, device.Binary, memories{own, gy, ma}, []int{device.Mul, 0, 1}, 1)
			g = own
		case device.Div: // -gy·y/b
			first := o.alloc(t, a.size())
			own = o.alloc(t, a.size())
			o.run(t, device.Binary, memories{first, gy, my}, []int{device.Mul, 0, 1}, 1)
			o.run(t, device.Binary, memories{own, first, mb}, []int{device.DivBack, 0, every}, 1)
			o.release(first)
			g = own
		}
		var sums device.Memory
		if every > 1 {
			sums = o.alloc(t, a.size()/every)
			o.run(t, device.SumInner, memories{sums, g}, []int{0}, 1)
			g = sums
		}
		gb, add := o.sum(t, b)
		o.run(t, device.SumOuter, memories{gb, g}, []int{add}, factor)
		o.release(own, sums)
	})
}

// strides returns the distances between neighbors along every dimension.
func strides(shape []int) []int {
	s, size := make([]int, len(shape)), 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = size
		size *= shape[i]
	}
	return s
}

// maxDims is the number of dimensions of the kernel Copy.
const maxDims = 6

// layout returns the arguments of Copy without needless dimensions, or nil if
// there are too many.
func layout(shape, to, from []int) (dims []int) {
	for i, d := range shape {
		if d == 1 {
			continue
		}
		if k := len(dims) - 3; k >= 0 && dims[k+1] == d*to[i] && dims[k+2] == d*from[i] {
			dims[k], dims[k+1], dims[k+2] = dims[k]*d, to[i], from[i]
			continue
		}
		dims = append(dims, d, to[i], from[i])
	}
	if len(dims) == 0 {
		dims = []int{1, 1, 1}
	}
	if len(dims) > 3*maxDims {
		return nil
	}
	return dims
}

// swap exchanges the two sides of a copy.
func swap(dims []int) []int {
	dims = slices.Clone(dims)
	for i := 0; i < len(dims); i += 3 {
		dims[i+1], dims[i+2] = dims[i+2], dims[i+1]
	}
	return dims
}

// copy returns values of x in another order. from[i] is the distance in x
// between two neighbors along dimension i of the result, start the first one.
func (o *onDevice) copy(t *Tape, x *Var, shape, from []int, start int) *Var {
	dims := layout(shape, strides(shape), from)
	if dims == nil || !o.takes(t, 0, x) {
		return nil
	}
	for i := 0; i < len(dims); i += 3 {
		if dims[i+2] == 0 && needs(x) {
			return nil // several values add up
		}
	}
	y := o.result(t, shape, x)
	o.run(t, device.Copy, memories{y.place.value.memory, o.value(t, x)}, append([]int{0, 0, start}, dims...))
	return o.record(t, y, func(gy device.Memory) {
		// Only a part of x may be there, so the rest must be zero.
		gx := o.clean(t, x)
		o.run(t, device.Copy, memories{gx, gy}, append([]int{1, start, 0}, swap(dims)...))
	})
}

// clean returns the gradient of v on the device after setting it to zero if there
// is none yet.
func (o *onDevice) clean(t *Tape, v *Var) device.Memory {
	g, add := o.sum(t, v)
	if add == 0 {
		o.run(t, device.Unary, memories{g, o.value(t, v)}, []int{device.Clamp, 0}, 0, 0)
	}
	return g
}

func (o *onDevice) transpose(t *Tape, x *Var, dim1, dim2 int) *Var {
	if x == nil {
		return nil
	}
	d := len(x.shape)
	if dim1 < 0 {
		dim1 += d
	}
	if dim2 < 0 {
		dim2 += d
	}
	if min(dim1, dim2) < 0 || max(dim1, dim2) >= d {
		return nil
	}
	shape, from := slices.Clone(x.shape), strides(x.shape)
	shape[dim1], shape[dim2] = shape[dim2], shape[dim1]
	from[dim1], from[dim2] = from[dim2], from[dim1]
	return o.copy(t, x, shape, from, 0)
}

func (o *onDevice) slice(t *Tape, x *Var, dim, from, to int) *Var {
	if x == nil {
		return nil
	}
	if dim < 0 {
		dim += len(x.shape)
	}
	if dim < 0 || dim >= len(x.shape) || from < 0 || to > x.shape[dim] || from >= to {
		return nil
	}
	shape, steps := slices.Clone(x.shape), strides(x.shape)
	shape[dim] = to - from
	return o.copy(t, x, shape, steps, from*steps[dim])
}

func (o *onDevice) concat(t *Tape, dim int, xs []*Var) *Var {
	if len(xs) == 0 || !o.takes(t, 0, xs...) {
		return nil
	}
	shape := slices.Clone(xs[0].shape)
	if dim < 0 {
		dim += len(shape)
	}
	if dim < 0 || dim >= len(shape) {
		return nil
	}
	for _, x := range xs[1:] {
		if len(x.shape) != len(shape) || !slices.Equal(x.shape[:dim], shape[:dim]) || !slices.Equal(x.shape[dim+1:], shape[dim+1:]) {
			return nil
		}
		shape[dim] += x.shape[dim]
	}
	steps := strides(shape)
	dims := make([][]int, len(xs))
	for i, x := range xs {
		// The parts differ from the result in one dimension only, so layout
		// needs at most two of its own and never fails.
		dims[i] = layout(x.shape, steps, strides(x.shape))
	}
	xs = slices.Clone(xs)
	y := o.result(t, shape, xs...)
	at := make([]int, len(xs)+1)
	for i, x := range xs {
		at[i+1] = at[i] + x.shape[dim]*steps[dim]
		o.run(t, device.Copy, memories{y.place.value.memory, o.value(t, x)}, append([]int{0, at[i], 0}, dims[i]...))
	}
	return o.record(t, y, func(gy device.Memory) {
		for i, x := range xs {
			if needs(x) {
				gx, add := o.sum(t, x)
				o.run(t, device.Copy, memories{gx, gy}, append([]int{add, 0, at[i]}, swap(dims[i])...))
			}
		}
	})
}

func (o *onDevice) meanLast(t *Tape, x *Var, n int) *Var {
	if x == nil || n < 1 || n >= len(x.shape) || !o.takes(t, 0, x) {
		return nil
	}
	y := o.result(t, x.shape[:len(x.shape)-n], x)
	scale := float32(y.size()) / float32(x.size())
	o.run(t, device.SumInner, memories{y.place.value.memory, o.value(t, x)}, []int{0}, scale)
	return o.record(t, y, func(gy device.Memory) {
		gx, add := o.sum(t, x)
		o.run(t, device.Spread, memories{gx, gy}, []int{add}, scale)
	})
}

// softmaxMask hides values from a softmax, see device.Softmax.
type softmaxMask struct {
	steps, past int
	hide        device.Memory
}

func (o *onDevice) softmax(t *Tape, x *Var, logarithm bool, mask softmaxMask) *Var {
	if x == nil || len(x.shape) == 0 || !o.takes(t, 0, x) {
		return nil
	}
	n := x.Dim(-1)
	y := o.result(t, x.shape, x)
	my := y.place.value.memory
	o.run(t, device.Softmax, memories{my, o.value(t, x), mask.hide}, []int{n, bit(logarithm), mask.steps, mask.past})
	return o.record(t, y, func(gy device.Memory) {
		gx, add := o.sum(t, x)
		o.run(t, device.SoftmaxBack, memories{gx, gy, my}, []int{n, bit(logarithm), add})
	})
}

func (o *onDevice) crossEntropy(t *Tape, x *Var, classes []int) *Var {
	if x == nil || len(x.shape) == 0 || len(classes) != x.size()/x.Dim(-1) || slices.Max(classes) >= x.Dim(-1) || !o.takes(t, 0, x) {
		return nil
	}
	n, rows := x.Dim(-1), len(classes)
	buffer, count := t.buffer(rows), 0
	for i, c := range classes {
		buffer[i] = float32(max(c, -1))
		if c >= 0 {
			count++
		}
	}
	mx, want, losses := o.value(t, x), o.send(t, buffer), o.alloc(t, rows)
	o.run(t, device.CrossEntropy, memories{losses, mx, want}, []int{n})
	o.read(t, buffer, losses)
	o.flush(t)
	o.release(losses)
	if t.err != nil {
		return t.failed()
	}
	// The result is a single value, which stays on the CPU.
	y := t.newVar(nil)
	y.data, y.owned = t.buffer(1), true
	y.data[0] = float32(kernels.Sum(buffer) / float64(max(count, 1)))
	t.release(buffer)
	if t.noGrad || !needs(x) {
		o.release(want)
		return y
	}
	y.grad = t.buffer(1)
	o.touched = append(o.touched[:0], y) // the gradient of x stays on the device
	back := o.host(t, func() {
		gx, add := o.sum(t, x)
		o.run(t, device.CrossEntropyBack, memories{gx, mx, want}, []int{n, add}, y.grad[0]/float32(max(count, 1)))
		o.release(want)
	})
	t.back = append(t.back, back)
	return y
}

// normalized computes z·gain + shift, where z are the values of x with the given
// moments. Each of them holds for per values, each of gain and shift for every
// values. count is the number of values behind each of the moments, or zero if
// they are constant.
func (o *onDevice) normalized(t *Tape, x, gain, shift *Var, moments device.Memory, per, every, count int, e float32) *Var {
	y := o.result(t, x.shape, x, gain, shift)
	mx, mg, size := o.value(t, x), o.value(t, gain), x.size()
	o.run(t, device.Norm, memories{y.place.value.memory, mx, moments, mg, o.value(t, shift)}, []int{per, every}, e)
	return o.record(t, y, func(gy device.Memory) {
		// The sums of the gradient, and of it with the normalized values, for
		// every channel.
		var sums device.Memory
		if every > 1 {
			c := gain.size()
			parts := o.alloc(t, 2*size/every)
			sums = o.alloc(t, 2*c)
			o.run(t, device.NormSums, memories{parts, gy, mx, moments, nil}, []int{every, per, 1}, e)
			o.run(t, device.SumOuter, memories{sums, parts}, []int{0}, 1)
			o.release(parts)
			for i, v := range []*Var{shift, gain} {
				if needs(v) {
					g, add := o.sum(t, v)
					o.run(t, device.Copy, memories{g, sums}, []int{add, 0, i, c, 1, 2})
				}
			}
		} else {
			if needs(shift) {
				g, add := o.sum(t, shift)
				o.run(t, device.SumOuter, memories{g, gy}, []int{add}, 1)
			}
			if needs(gain) {
				z, product := o.alloc(t, size), o.alloc(t, size)
				o.run(t, device.Norm, memories{z, mx, moments, nil, nil}, []int{per, 1}, e)
				o.run(t, device.Binary, memories{product, gy, z}, []int{device.Mul, 0, 1}, 1)
				g, add := o.sum(t, gain)
				o.run(t, device.SumOuter, memories{g, product}, []int{add}, 1)
				o.release(z, product)
			}
		}
		if needs(x) {
			var factor float32
			if count > 0 {
				factor = 1 / float32(count)
			}
			// With one mean per channel, the sums are those from above.
			same := every > 1 && moments.Len() == 2*gain.size() && per == every
			if !same {
				o.release(sums)
				sums = o.alloc(t, moments.Len())
				o.run(t, device.NormSums, memories{sums, gy, mx, moments, mg}, []int{per, per, every}, e)
			}
			gx, add := o.sum(t, x)
			o.run(t, device.NormBack, memories{gx, gy, mx, moments, mg, sums}, []int{per, every, bit(same), add}, e, factor)
		}
		o.release(sums)
	})
}

func (o *onDevice) layerNorm(t *Tape, x, gain, shift *Var, e float64) *Var {
	if x == nil || gain == nil || shift == nil || len(x.shape) == 0 || !(e > 0) {
		return nil
	}
	n := x.Dim(-1)
	if gain.size() != n || shift.size() != n || !o.takes(t, 0, x, gain, shift) {
		return nil
	}
	moments := o.alloc(t, 2*x.size()/n)
	defer o.keep(moments)
	o.run(t, device.Moments, memories{moments, o.value(t, x)}, []int{n})
	return o.normalized(t, x, gain, shift, moments, n, 1, n, float32(e))
}

func (o *onDevice) groupNorm(t *Tape, x, gain, shift *Var, groups int) *Var {
	if x == nil || gain == nil || shift == nil || len(x.shape) < 2 {
		return nil
	}
	n, c := x.shape[0], x.shape[1]
	if gain.size() != c || shift.size() != c || groups < 1 || c%groups != 0 || !o.takes(t, 0, x, gain, shift) {
		return nil
	}
	per := x.size() / (n * groups)
	moments := o.alloc(t, 2*n*groups)
	defer o.keep(moments)
	o.run(t, device.Moments, memories{moments, o.value(t, x)}, []int{per})
	return o.normalized(t, x, gain, shift, moments, per, x.size()/(n*c), per, kernels.NormEps)
}

func (o *onDevice) batchNorm(t *Tape, x, gain, shift *Var, mean, variance *Param, momentum float64) *Var {
	if x == nil || gain == nil || shift == nil || len(x.shape) < 2 {
		return nil
	}
	n, c := x.shape[0], x.shape[1]
	if gain.size() != c || shift.size() != c || mean.Value.Len() != c || variance.Value.Len() != c || !o.takes(t, 0, x, gain, shift) {
		return nil
	}
	size := x.size() / (n * c)
	count := n * size
	mu, va := mean.Value.Data(), variance.Value.Data()
	if !t.Training() || count == 1 || mean.Frozen {
		pairs := t.buffer(2 * c)
		for i := range c {
			pairs[2*i], pairs[2*i+1] = mu[i], va[i]
		}
		moments := o.send(t, pairs)
		t.release(pairs)
		defer o.keep(moments)
		return o.normalized(t, x, gain, shift, moments, size, size, 0, kernels.NormEps)
	}
	moments, parts := o.alloc(t, 2*c), o.alloc(t, 2*n*c)
	defer o.keep(moments)
	o.run(t, device.Moments, memories{parts, o.value(t, x)}, []int{size})
	o.run(t, device.JoinMoments, memories{moments, parts}, nil)
	o.release(parts)
	// The running averages are not needed now, so they can wait for the next time
	// that something is read.
	pairs := t.buffer(2 * c)
	o.read(t, pairs, moments)
	o.later = append(o.later, func() {
		if s := kernels.Sum(pairs); s-s == 0 {
			unbiased := float32(count) / float32(count-1)
			for i := range c {
				mu[i] += float32(momentum) * (pairs[2*i] - mu[i])
				va[i] += float32(momentum) * (unbiased*pairs[2*i+1] - va[i])
			}
		}
		t.release(pairs)
	})
	return o.normalized(t, x, gain, shift, moments, size, size, count, kernels.NormEps)
}

// keep gives memory back at the end of the pass.
func (o *onDevice) keep(m device.Memory) {
	if m != nil {
		o.places = append(o.places, &place{n: m.Len(), value: half{memory: m}})
	}
}

func (o *onDevice) pool(t *Tape, x *Var, size, stride, pad int, largest bool) *Var {
	if x == nil || len(x.shape) < 3 || size < 1 || min(x.Dim(-1), x.Dim(-2))+2*pad < size || stride < 1 || pad < 0 || pad > size/2 || !o.takes(t, 0, x) {
		return nil
	}
	h, w := x.Dim(-2), x.Dim(-1)
	shape, d := slices.Clone(x.shape), len(x.shape)
	shape[d-2], shape[d-1] = (h+2*pad-size)/stride+1, (w+2*pad-size)/stride+1
	ints := []int{x.size() / (h * w), h, w, size, stride, pad}
	y := o.result(t, shape, x)
	mx, my := o.value(t, x), y.place.value.memory
	if !largest {
		o.run(t, device.AvgPool, memories{my, mx}, ints)
		return o.record(t, y, func(gy device.Memory) {
			gx, add := o.sum(t, x)
			o.run(t, device.AvgPoolBack, memories{gx, gy}, append(ints, add))
		})
	}
	var from device.Memory
	if needs(y) {
		from = o.alloc(t, y.size())
		o.keep(from)
	}
	o.run(t, device.MaxPool, memories{my, mx, from}, ints)
	return o.record(t, y, func(gy device.Memory) {
		gx, add := o.sum(t, x)
		o.run(t, device.MaxPoolBack, memories{gx, gy, from}, append(ints, add))
	})
}

func (o *onDevice) upsample(t *Tape, x *Var, factor int) *Var {
	if x == nil || len(x.shape) != 4 || factor < 1 || !o.takes(t, 0, x) {
		return nil
	}
	n, c, h, w := x.shape[0], x.shape[1], x.shape[2], x.shape[3]
	y := o.result(t, []int{n, c, h * factor, w * factor}, x)
	wide := w * factor
	o.run(t, device.Copy, memories{y.place.value.memory, o.value(t, x)}, []int{
		0, 0, 0, n * c * h, factor * wide, w, factor, wide, 0, w, factor, 1, factor, 1, 0,
	})
	return o.record(t, y, func(gy device.Memory) {
		mean := o.alloc(t, x.size())
		o.run(t, device.AvgPool, memories{mean, gy}, []int{n * c, h * factor, wide, factor, factor, 0})
		gx, add := o.sum(t, x)
		o.run(t, device.Unary, memories{gx, mean}, []int{device.Linear, add}, float32(factor*factor), 0)
		o.release(mean)
	})
}

// stay runs all operations on the device until the returned function is called.
func (o *onDevice) stay() func() {
	before := o.all
	o.all = true
	return func() { o.all = before }
}

// attention is made of operations that have gradients themselves.
func (o *onDevice) attention(t *Tape, q, k, v *Var, cfg AttentionConfig) *Var {
	if q == nil || k == nil || v == nil || t.watch != nil || len(q.shape) != 3 || len(k.shape) != 3 || !slices.Equal(k.shape, v.shape) ||
		k.shape[0] != q.shape[0] || cfg.Heads < 1 || q.shape[2]%cfg.Heads != 0 || cfg.Past < 0 {
		return nil
	}
	n, steps, keys, size := q.shape[0], q.shape[1], k.shape[1], q.shape[2]
	if h := cmp.Or(cfg.KeyHeads, cfg.Heads); h < 1 || cfg.Heads%h != 0 || k.shape[2] != size/cfg.Heads*h {
		return nil
	}
	if cfg.Ignore != nil && len(cfg.Ignore) != n*keys || !o.takes(t, 2*int64(n*steps)*int64(keys*size), q, k, v) {
		return nil
	}
	d, keyHeads := size/cfg.Heads, cmp.Or(cfg.KeyHeads, cfg.Heads)
	mask := softmaxMask{}
	if cfg.Causal {
		mask.steps, mask.past = steps, cfg.Past
	}
	if cfg.Ignore != nil {
		hide := t.buffer(n * keys)
		for i, b := range cfg.Ignore {
			hide[i] = float32(bit(b))
		}
		mask.hide = o.send(t, hide)
		o.keep(mask.hide)
		t.release(hide)
	}
	defer o.stay()()
	heads := func(x *Var, h int) *Var {
		s := x.shape[1]
		x = t.Reshape(t.Permute(t.Reshape(x, n, s, h, d), 0, 2, 1, 3), n*h, s, d)
		if h == cfg.Heads || t.err != nil {
			return x
		}
		// Neighboring heads of the queries share one of the keys.
		same := make([]*Var, cfg.Heads/h)
		for i := range same {
			same[i] = t.Reshape(x, n*h, 1, s*d)
		}
		return t.Reshape(t.Concat(1, same...), n*cfg.Heads, s, d)
	}
	hq := t.Scale(heads(q, cfg.Heads), 1/math.Sqrt(float64(d)))
	hk, hv := heads(k, keyHeads), heads(v, keyHeads)
	if t.err != nil {
		return t.failed()
	}
	weights := o.softmax(t, o.product(t, hq, hk, false, true), false, mask)
	if weights == nil {
		return t.failed()
	}
	y := o.product(t, weights, hv, false, false)
	if y == nil {
		return t.failed()
	}
	return t.Reshape(t.Permute(t.Reshape(y, n, cfg.Heads, steps, d), 0, 2, 1, 3), n, steps, size)
}

func (o *onDevice) rotary(t *Tape, x *Var, a *Angles) *Var {
	if x == nil || a == nil || len(x.shape) != 3 || a.Pairs() == 0 || x.shape[2]%(2*a.Pairs()) != 0 || x.shape[1] > a.Steps() || !o.takes(t, 0, x) {
		return nil
	}
	steps, size := x.shape[1], x.shape[2]
	angles := t.buffer(steps * size)
	for s := range steps {
		turns := a.Of(s)
		for h := s * size; h < (s+1)*size; h += len(turns) {
			copy(angles[h:], turns)
		}
	}
	turn := o.send(t, angles)
	o.keep(turn)
	t.release(angles)
	y := o.result(t, x.shape, x)
	o.run(t, device.Rotate, memories{y.place.value.memory, o.value(t, x), turn}, []int{0, 0})
	return o.record(t, y, func(gy device.Memory) {
		gx, add := o.sum(t, x)
		o.run(t, device.Rotate, memories{gx, gy, turn}, []int{1, add})
	})
}

// modulate computes x·(1+scale) + shift for channels.
func (o *onDevice) modulate(t *Tape, x, scale, shift *Var) *Var {
	if x == nil || scale == nil || shift == nil || len(x.shape) < 4 || !slices.Equal(scale.shape, x.shape[:2]) ||
		!slices.Equal(shift.shape, scale.shape) || !o.takes(t, 0, x, scale, shift) {
		return nil
	}
	every := x.size() / scale.size()
	defer o.stay()()
	y := o.combine(t, device.Mul, x, t.AddScalar(scale, 1), every)
	if y == nil {
		return t.failed()
	}
	if y = o.combine(t, device.Add, y, shift, every); y == nil {
		return t.failed()
	}
	return y
}

// rmsNorm computes x / sqrt(mean(x²) + e) · gain.
func (o *onDevice) rmsNorm(t *Tape, x, gain *Var, e float64) *Var {
	if x == nil || gain == nil || len(x.shape) == 0 || !(e > 0) || gain.size() != x.Dim(-1) || !o.takes(t, 0, x, gain) {
		return nil
	}
	if !needs(x) && !needs(gain) {
		// For predictions, in one go.
		y := o.result(t, x.shape, x, gain)
		o.run(t, device.RMSNorm, memories{y.place.value.memory, o.value(t, x), o.value(t, gain)}, []int{x.size() / gain.size(), gain.size()}, float32(e))
		return o.record(t, y, nil)
	}
	defer o.stay()()
	shape := append([]int(nil), x.shape...)
	x = t.Reshape(x, -1, gain.size())
	size := t.Sqrt(t.AddScalar(t.MeanLast(t.Mul(x, x), 1), e))
	if t.err != nil {
		return t.failed()
	}
	y := o.combine(t, device.Div, x, size, gain.size())
	if y == nil {
		return t.failed()
	}
	if y = o.combine(t, device.Mul, y, gain, 1); y == nil {
		return t.failed()
	}
	return t.Reshape(y, shape...)
}
