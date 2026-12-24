package grad

import (
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Embedding looks up rows of a table [entries, size]. x holds row numbers of
// any shape; the result has one more dimension of the given size.
func (t *Tape) Embedding(table, x *Var) *Var {
	if !t.ready("Embedding", table, x) {
		return t.failed()
	}
	if len(table.shape) != 2 {
		return t.fail("Embedding", ErrShape, "table %v", table.shape)
	}
	entries, size := table.shape[0], table.shape[1]
	if !t.rows("Embedding", x, entries) {
		return t.failed()
	}
	y := t.newVar(x.shape)
	y.shape = append(y.shape, size)
	y.data, y.owned = t.buffer(len(x.data)*size), true
	for i, v := range x.data {
		copy(part(y.data, i, size), part(table.data, int(v), size))
	}
	if table.grad == nil {
		return y
	}
	y.grad = t.buffer(len(y.data))
	return t.record(y, func() {
		for i, v := range x.data {
			kernels.Axpy(1, part(y.grad, i, size), part(table.grad, int(v), size))
		}
	})
}

// rows checks that x holds only numbers of rows.
func (t *Tape) rows(op string, x *Var, entries int) bool {
	for _, v := range x.data {
		if !(v >= 0 && v < float32(entries)) || float64(v) != math.Trunc(float64(v)) {
			t.fail(op, ErrValue, "%v is not a row number below %d", v, entries)
			return false
		}
	}
	return true
}

// recurrentGroup is the number of sequences that are computed together. It is
// fixed, so results do not depend on the number of goroutines.
const recurrentGroup = 8

// GRU runs a gated recurrent unit over sequences x [batch, steps, in] and
// returns its state after every step, [batch, steps, hidden]. The weights are
// wx [3·hidden, in] for the input and wh [3·hidden, hidden] for the state, the
// biases bx and bh [3·hidden]. Formulas and order are those of PyTorch.
func (t *Tape) GRU(x, wx, wh, bx, bh *Var) *Var {
	return t.recurrent("GRU", false, x, wx, wh, bx, bh)
}

// LSTM runs a long short-term memory over sequences x [batch, steps, in] and
// returns its state after every step, [batch, steps, hidden]. The weights are
// wx [4·hidden, in] for the input and wh [4·hidden, hidden] for the state, the
// biases bx and bh [4·hidden]. Formulas and order are those of PyTorch.
func (t *Tape) LSTM(x, wx, wh, bx, bh *Var) *Var {
	return t.recurrent("LSTM", true, x, wx, wh, bx, bh)
}

func (t *Tape) recurrent(op string, lstm bool, x, wx, wh, bx, bh *Var) *Var {
	if !t.ready(op, x, wx, wh, bx, bh) {
		return t.failed()
	}
	r := kernels.Recurrent{LSTM: lstm, Steps: x.Dim(1), In: x.Dim(2), Hidden: wh.Dim(1)}
	g := r.Gates() * r.Hidden
	if len(x.shape) != 3 || !slices.Equal(wx.shape, []int{g, r.In}) || !slices.Equal(wh.shape, []int{g, r.Hidden}) ||
		!slices.Equal(bx.shape, []int{g}) || !slices.Equal(bh.shape, []int{g}) {
		return t.fail(op, ErrShape, "input %v, weights %v and %v, biases %v and %v", x.shape, wx.shape, wh.shape, bx.shape, bh.shape)
	}
	n, in, out := x.shape[0], r.Steps*r.In, r.Steps*r.Hidden
	y := t.newVar(x.shape)
	y.shape[2] = r.Hidden
	y.data, y.owned = t.buffer(n*out), true
	t.work += int64(n*r.Steps) * int64(g*(r.In+r.Hidden))
	w := kernels.Weights[float32]{WX: wx.data, WH: wh.data, BX: bx.data, BH: bh.data}
	if x.grad == nil && wx.grad == nil && wh.grad == nil && bx.grad == nil && bh.grad == nil {
		if t.run > 1 && n > recurrentGroup {
			t.recurrentParallel(r, y, x, w)
		} else { // no goroutines and no allocations
			cache := t.buffer(r.Cache(min(n, recurrentGroup)))
			for o := 0; o < n; o += recurrentGroup {
				m := min(recurrentGroup, n-o)
				kernels.RecurrentForward(r, y.data[o*out:(o+m)*out], x.data[o*in:(o+m)*in], w, m, cache)
			}
			t.release(cache)
		}
		return y
	}
	y.grad = t.buffer(n * out)
	return t.recurrentTraining(r, y, x, w, [4]*Var{wx, wh, bx, bh})
}

// recurrentParallel computes groups of sequences on several goroutines.
func (t *Tape) recurrentParallel(r kernels.Recurrent, y, x *Var, w kernels.Weights[float32]) {
	n, in, out := x.shape[0], r.Steps*r.In, r.Steps*r.Hidden
	t.eachWithScratch((n+recurrentGroup-1)/recurrentGroup, r.Cache(recurrentGroup), func(i int, cache []float32) {
		o := i * recurrentGroup
		m := min(recurrentGroup, n-o)
		kernels.RecurrentForward(r, y.data[o*out:(o+m)*out], x.data[o*in:(o+m)*in], w, m, cache)
	})
}

// recurrentTraining computes y, keeps the values that the gradients need and
// records the backward pass.
func (t *Tape) recurrentTraining(r kernels.Recurrent, y, x *Var, w kernels.Weights[float32], params [4]*Var) *Var {
	n, in, out := x.shape[0], r.Steps*r.In, r.Steps*r.Hidden
	groups := (n + recurrentGroup - 1) / recurrentGroup
	size := func(i int) int { return min(recurrentGroup, n-i*recurrentGroup) }
	caches := make([][]float32, groups)
	for i := range caches {
		caches[i] = t.buffer(r.Cache(size(i)))
	}
	t.eachWithScratch(groups, 0, func(i int, _ []float32) {
		o, m := i*recurrentGroup, size(i)
		kernels.RecurrentForward(r, y.data[o*out:(o+m)*out], x.data[o*in:(o+m)*in], w, m, caches[i])
	})
	return t.record(y, func() {
		grads := make([][4][]float32, groups)
		for i := range grads {
			for k, p := range params {
				if p.grad != nil {
					grads[i][k] = t.buffer(len(p.grad))
				}
			}
		}
		t.eachWithScratch(groups, r.Scratch(recurrentGroup), func(i int, scratch []float32) {
			o, m := i*recurrentGroup, size(i)
			var gx []float32
			if x.grad != nil {
				gx = x.grad[o*in : (o+m)*in]
			}
			g := kernels.Weights[float32]{WX: grads[i][0], WH: grads[i][1], BX: grads[i][2], BH: grads[i][3]}
			kernels.RecurrentBackward(r, gx, g, y.grad[o*out:(o+m)*out], w, m, caches[i], scratch)
		})
		for i := range grads {
			for k, p := range params {
				if p.grad != nil {
					kernels.Axpy(1, grads[i][k], p.grad)
					t.release(grads[i][k])
				}
			}
			t.release(caches[i])
		}
	})
}

// Windows returns every run of size neighboring steps of the sequences x
// [batch, steps, values] as one row: [batch, windows, size·values]. The
// sequences are extended by before and after steps of zeros. Followed by
// Linear, this is a one-dimensional convolution.
func (t *Tape) Windows(x *Var, size, stride, before, after int) *Var {
	return t.SpacedWindows(x, size, 1, stride, before, after)
}

// SpacedWindows is Windows with steps that are not neighbors but spacing steps
// apart, so that few steps cover a long time. With Linear, it is a dilated
// convolution.
func (t *Tape) SpacedWindows(x *Var, size, spacing, stride, before, after int) *Var {
	if !t.ready("Windows", x) {
		return t.failed()
	}
	const largest = 1 << 30
	if size < 1 || spacing < 1 || stride < 1 || before < 0 || after < 0 || max(size, spacing, before, after) > largest {
		return t.fail("Windows", ErrValue, "size %d, spacing %d, stride %d, padding %d and %d", size, spacing, stride, before, after)
	}
	reach := (size-1)*spacing + 1 // steps from the first to the last one
	if len(x.shape) != 3 || x.shape[1]+before+after < reach {
		return t.fail("Windows", ErrShape, "input %v and size %d", x.shape, reach)
	}
	n, steps, values := x.shape[0], x.shape[1], x.shape[2]
	count := (steps+before+after-reach)/stride + 1
	y := t.newVar(x.shape)
	y.shape[1], y.shape[2] = count, size*values
	y.data, y.owned = t.buffer(n*count*size*values), true
	for i := range n {
		for w := range count {
			row, first := part(y.data, i*count+w, size*values), w*stride-before
			if spacing == 1 {
				if from, to := max(0, -first), min(size, steps-first); from < to {
					copy(row[from*values:to*values], x.data[(i*steps+first+from)*values:])
				}
				continue
			}
			for k := range size {
				if at := first + k*spacing; at >= 0 && at < steps {
					copy(row[k*values:(k+1)*values], x.data[(i*steps+at)*values:])
				}
			}
		}
	}
	if x.grad == nil {
		return y
	}
	y.grad = t.buffer(len(y.data))
	return t.record(y, func() {
		for i := range n {
			for w := range count {
				row, first := part(y.grad, i*count+w, size*values), w*stride-before
				if spacing == 1 {
					if from, to := max(0, -first), min(size, steps-first); from < to {
						kernels.Axpy(1, row[from*values:to*values], x.grad[(i*steps+first+from)*values:])
					}
					continue
				}
				for k := range size {
					if at := first + k*spacing; at >= 0 && at < steps {
						kernels.Axpy(1, row[k*values:(k+1)*values], x.grad[(i*steps+at)*values:])
					}
				}
			}
		}
	})
}

// Step returns one step of the sequences x [batch, steps, values] as
// [batch, values]. Negative steps count from the end.
func (t *Tape) Step(x *Var, step int) *Var {
	if t.on != nil && x != nil && len(x.shape) == 3 && step < x.shape[1] && step >= -x.shape[1] && t.on.takes(t, 0, x) {
		if step < 0 {
			step += x.shape[1]
		}
		return t.Reshape(t.Slice(x, 1, step, step+1), x.shape[0], x.shape[2])
	}
	if !t.ready("Step", x) {
		return t.failed()
	}
	if len(x.shape) != 3 || step >= x.shape[1] || step < -x.shape[1] {
		return t.fail("Step", ErrShape, "step %d of %v", step, x.shape)
	}
	n, steps, size := x.shape[0], x.shape[1], x.shape[2]
	if step < 0 {
		step += steps
	}
	y := t.reduced(x)
	for i := range n {
		copy(part(y.data, i, size), part(x.data, i*steps+step, size))
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i := range n {
			kernels.Axpy(1, part(y.grad, i, size), part(x.grad, i*steps+step, size))
		}
	})
}

// reduced returns a Var for a result without the second dimension of x.
func (t *Tape) reduced(x *Var) *Var {
	n := x.shape[0] * x.shape[2]
	y := t.newVar(x.shape)
	y.shape[1] = x.shape[2]
	y.shape = y.shape[:2]
	y.data, y.owned = t.buffer(n), true
	if x.grad != nil {
		y.grad = t.buffer(n)
	}
	return y
}

// MeanSteps returns the mean over all steps of the sequences x
// [batch, steps, values].
func (t *Tape) MeanSteps(x *Var) *Var {
	if t.on != nil && x != nil && len(x.shape) == 3 && t.on.takes(t, 0, x) {
		return t.MeanLast(t.Transpose(x, 1, 2), 1)
	}
	if !t.ready("MeanSteps", x) {
		return t.failed()
	}
	if len(x.shape) != 3 {
		return t.fail("MeanSteps", ErrShape, "%v", x.shape)
	}
	steps, size := x.shape[1], x.shape[2]
	scale := 1 / float32(steps)
	y := t.reduced(x)
	for i := range len(x.data) / size {
		kernels.Axpy(scale, part(x.data, i, size), part(y.data, i/steps, size))
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i := range len(x.data) / size {
			kernels.Axpy(scale, part(y.grad, i/steps, size), part(x.grad, i, size))
		}
	})
}

// MaxSteps returns the maximum over all steps of the sequences x
// [batch, steps, values], for every value on its own.
func (t *Tape) MaxSteps(x *Var) *Var {
	if !t.ready("MaxSteps", x) {
		return t.failed()
	}
	if len(x.shape) != 3 {
		return t.fail("MaxSteps", ErrShape, "%v", x.shape)
	}
	n, steps, size := x.shape[0], x.shape[1], x.shape[2]
	y := t.reduced(x)
	best := func(i, k int) int { // index of the first maximum
		o := i*steps*size + k
		top := o
		for s := 1; s < steps; s++ {
			if o += size; x.data[o] > x.data[top] {
				top = o
			}
		}
		return top
	}
	for i := range n {
		for k := range size {
			y.data[i*size+k] = x.data[best(i, k)]
		}
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i := range n {
			for k := range size {
				x.grad[best(i, k)] += y.grad[i*size+k]
			}
		}
	})
}

// ReverseSteps returns the steps of the sequences x [batch, steps, values] in
// reverse order.
func (t *Tape) ReverseSteps(x *Var) *Var {
	if !t.ready("ReverseSteps", x) {
		return t.failed()
	}
	if len(x.shape) != 3 {
		return t.fail("ReverseSteps", ErrShape, "%v", x.shape)
	}
	steps, size := x.shape[1], x.shape[2]
	y := t.result(x.shape, x)
	other := func(i int) int { return i - i%steps + steps - 1 - i%steps }
	for i := range len(x.data) / size {
		copy(part(y.data, other(i), size), part(x.data, i, size))
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i := range len(x.data) / size {
			kernels.Axpy(1, part(y.grad, other(i), size), part(x.grad, i, size))
		}
	})
}
