package grad

import "github.com/breskos/gopher-deep/internal/kernels"

// volume checks the arguments of a convolution of volumes and describes it.
func (t *Tape) volume(op string, x, w, b *Var, stride, pad [2]int, transposed bool) (v kernels.Volume, ok bool) {
	if !t.ready(op, x, w) || b != nil && !t.ready(op, b) {
		return v, false
	}
	if min(stride[0], stride[1]) < 1 || min(pad[0], pad[1]) < 0 {
		t.fail(op, ErrValue, "stride %v and padding %v", stride, pad)
		return v, false
	}
	in, out := 1, 0 // dimensions of w with the channels of x and of the result
	if transposed {
		in, out = 0, 1
	}
	if len(x.shape) != 5 || len(w.shape) != 5 || x.shape[1] != w.shape[in] || w.shape[3] != w.shape[4] || b != nil && len(b.data) != w.shape[out] {
		t.fail(op, ErrShape, "input %v and filters %v", x.shape, w.shape)
		return v, false
	}
	v.Conv = kernels.Conv{InC: w.shape[1], H: x.shape[3], W: x.shape[4], OutC: w.shape[0], Size: w.shape[3], Stride: stride[1], Pad: pad[1]}
	v.D, v.Depth, v.StrideD, v.PadD = x.shape[2], w.shape[2], stride[0], pad[0]
	if transposed { // the convolution that this operation reverses
		grow := func(n, size, k int) int { return (n-1)*stride[k] + size - 2*pad[k] }
		v.D, v.H, v.W = grow(v.D, v.Depth, 0), grow(v.H, v.Size, 1), grow(v.W, v.Size, 1)
	}
	if min(v.D, v.H, v.W) < 1 || v.D+2*v.PadD < v.Depth || min(v.H, v.W)+2*v.Pad < v.Size {
		t.fail(op, ErrShape, "input %v, filters %v and padding %v", x.shape, w.shape, pad)
		return v, false
	}
	return v, true
}

// Conv3D slides filters over volumes. x is [batch, channels, depth, height, width],
// w [filters, channels, deep, size, size] and b [filters] or nil. stride and pad
// have one value for the depth and one for height and width.
func (t *Tape) Conv3D(x, w, b *Var, stride, pad [2]int) *Var {
	v, ok := t.volume("Conv3D", x, w, b, stride, pad, false)
	if !ok {
		return t.failed()
	}
	n := x.shape[0]
	inputs := []*Var{x, w}
	var gb []float32
	if b != nil {
		inputs, gb = append(inputs, b), b.grad
	}
	y := t.result([]int{n, v.OutC, v.OutD(), v.OutH(), v.OutW()}, inputs...)
	t.work += int64(n) * int64(v.Work())
	t.slide(v, n, y.data, x.data, w.data, b.values())
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { t.slideBack(v, n, x.grad, w.grad, gb, y.grad, x.data, w.data) })
}

// slide computes n convolutions of volumes.
func (t *Tape) slide(v kernels.Volume, n int, y, x, w, b []float32) {
	forward, _ := v.Scratch()
	depth, in, out := v.OutD(), len(x)/n, len(y)/n
	t.eachWithScratch(n*depth, forward, func(i int, scratch []float32) {
		k, oz := i/depth, i%depth
		kernels.Conv3D(v, part(y, k, out), part(x, k, in), w, b, scratch, oz, oz+1)
	})
}

// slideBack adds the gradients of slide. Few volumes are divided into pieces, each
// with gradients of its own. The pieces do not depend on the number of goroutines,
// so neither does the order of the additions.
func (t *Tape) slideBack(v kernels.Volume, n int, gx, gw, gb, gy, x, w []float32) {
	_, back := v.Scratch()
	depth, plane := v.OutD(), v.H*v.W
	in, out := v.InC*v.D*plane, len(gy)/n
	pieces := max(1, min(depth, 8/n))
	groups := min(n*pieces, 8)
	gws, gbs, gxs := make([][]float32, groups), make([][]float32, groups), make([][]float32, groups)
	ends := func(p int) (lo, hi, from, to int) {
		lo, hi = p*depth/pieces, (p+1)*depth/pieces
		from, to = v.Reach(lo, hi)
		return lo, hi, from, max(from, to)
	}
	for g := range groups {
		if gw != nil {
			gws[g] = t.buffer(len(gw))
		}
		if gb != nil {
			gbs[g] = t.buffer(len(gb))
		}
		if gx != nil && pieces > 1 { // then every group is one piece
			_, _, from, to := ends(g % pieces)
			gxs[g] = t.buffer(v.InC * (to - from) * plane)
		}
	}
	t.eachWithScratch(groups, back, func(g int, scratch []float32) {
		for i := g * n * pieces / groups; i < (g+1)*n*pieces/groups; i++ {
			k := i / pieces
			lo, hi, from, to := ends(i % pieces)
			into := gxs[g]
			if pieces == 1 {
				into, from, to = part(gx, k, in), 0, v.D
			}
			kernels.Conv3DGrad(v, into, gws[g], gbs[g], part(gy, k, out), part(x, k, in), w, scratch, lo, hi, from, to-from)
		}
	})
	for g := range groups {
		if gw != nil {
			kernels.Axpy(1, gws[g], gw)
		}
		if gb != nil {
			kernels.Axpy(1, gbs[g], gb)
		}
		if gxs[g] != nil {
			_, _, from, to := ends(g % pieces)
			size := (to - from) * plane
			for c := range v.InC {
				kernels.Axpy(1, part(gxs[g], c, size), part(gx, g/pieces, in)[(c*v.D+from)*plane:][:size])
			}
		}
		t.release(gws[g])
		t.release(gbs[g])
		t.release(gxs[g])
	}
}

// ConvTranspose3D is the reverse of Conv3D in terms of shapes and enlarges volumes.
// w has the shape [channels, filters, deep, size, size] and b [filters] or is nil.
func (t *Tape) ConvTranspose3D(x, w, b *Var, stride, pad [2]int) *Var {
	v, ok := t.volume("ConvTranspose3D", x, w, b, stride, pad, true)
	if !ok {
		return t.failed()
	}
	n := x.shape[0]
	inputs := []*Var{x, w}
	if b != nil {
		inputs = append(inputs, b)
	}
	y := t.result([]int{n, v.InC, v.D, v.H, v.W}, inputs...)
	t.work += int64(n) * int64(v.Work())
	size := v.D * v.H * v.W
	t.slideBack(v, n, y.data, nil, nil, x.data, nil, w.data)
	for i, bias := range b.values() {
		for k := range n {
			for j, out := 0, part(y.data, k*v.InC+i, size); j < size; j++ {
				out[j] += bias
			}
		}
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		if x.grad != nil {
			gx := t.buffer(len(x.data))
			t.slide(v, n, gx, y.grad, w.data, nil)
			kernels.Axpy(1, gx, x.grad)
			t.release(gx)
		}
		if w.grad != nil {
			t.slideBack(v, n, nil, w.grad, nil, x.data, y.grad, w.data)
		}
		if b != nil && b.grad != nil {
			for i := range n * v.InC {
				b.grad[i%v.InC] += float32(kernels.Sum(part(y.grad, i, size)))
			}
		}
	})
}

// depths returns how many volumes x holds, their depth and the size of a layer.
func depths(x *Var) (n, depth, plane int) {
	d := len(x.shape)
	plane = x.shape[d-1] * x.shape[d-2]
	depth = x.shape[d-3]
	return len(x.data) / (depth * plane), depth, plane
}

// MaxPool3D returns the maximum of every window of size³ values of the last three
// dimensions. See MaxPool2D.
func (t *Tape) MaxPool3D(x *Var, size, stride, pad int) *Var {
	return t.deepPool("MaxPool3D", t.MaxPool2D(x, size, stride, pad), size, stride, pad, true)
}

// AvgPool3D returns the mean of every window of size³ values of the last three
// dimensions. See AvgPool2D.
func (t *Tape) AvgPool3D(x *Var, size, stride, pad int) *Var {
	return t.deepPool("AvgPool3D", t.AvgPool2D(x, size, stride, pad), size, stride, pad, false)
}

// deepPool joins layers of volumes after height and width have been pooled.
func (t *Tape) deepPool(op string, x *Var, size, stride, pad int, largest bool) *Var {
	if !t.ready(op, x) {
		return t.failed()
	}
	if len(x.shape) < 4 || x.shape[len(x.shape)-3]+2*pad < size {
		return t.fail(op, ErrShape, "input %v and window %d", x.shape, size)
	}
	n, depth, plane := depths(x)
	shape := append([]int(nil), x.shape...)
	outD := (depth+2*pad-size)/stride + 1
	shape[len(shape)-3] = outD
	y := t.result(shape, x)
	var from []int32
	if largest && y.grad != nil {
		from = make([]int32, len(y.data))
	}
	// each calls f with the layers of the result and of the input.
	each := func(f func(o, i int, first bool)) {
		for k := range n {
			for oz := range outD {
				first := true
				for z := max(oz*stride-pad, 0); z < min(oz*stride-pad+size, depth); z++ {
					f((k*outD+oz)*plane, (k*depth+z)*plane, first)
					first = false
				}
			}
		}
	}
	scale := 1 / float32(size)
	each(func(o, i int, first bool) {
		if !largest {
			kernels.Axpy(scale, x.data[i:i+plane], y.data[o:o+plane])
			return
		}
		for p := range plane {
			if v := x.data[i+p]; first || v > y.data[o+p] {
				y.data[o+p] = v
				if from != nil {
					from[o+p] = int32(i + p)
				}
			}
		}
	})
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		if largest {
			kernels.MaxPoolGrad(x.grad, y.grad, from)
			return
		}
		each(func(o, i int, _ bool) { kernels.Axpy(scale, y.grad[o:o+plane], x.grad[i:i+plane]) })
	})
}

// Upsample3D repeats every value of x [batch, channels, depth, height, width] factor
// times in all three directions.
func (t *Tape) Upsample3D(x *Var, factor int) *Var {
	if !t.valid("Upsample3D", x) {
		return t.failed()
	}
	if len(x.shape) != 5 || factor < 1 {
		return t.fail("Upsample3D", ErrShape, "input %v and factor %d", x.shape, factor)
	}
	s := append([]int(nil), x.shape...)
	wide := t.Upsample2D(t.Reshape(x, s[0], s[1]*s[2], s[3], s[4]), factor)
	if !t.ready("Upsample3D", wide) {
		return t.failed()
	}
	y := t.result([]int{s[0], s[1], s[2] * factor, s[3] * factor, s[4] * factor}, wide)
	size := s[3] * factor * s[4] * factor
	for i := range len(y.data) / size {
		copy(part(y.data, i, size), part(wide.data, i/factor, size))
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i := range len(y.data) / size {
			kernels.Axpy(1, part(y.grad, i, size), part(wide.grad, i/factor, size))
		}
	})
}
