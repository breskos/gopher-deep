package grad

import (
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Expand repeats x until it has the given shape, like broadcasting in NumPy: the
// dimensions are compared from the last one on, and those of size 1 or that are
// missing in x are repeated. [3 1] becomes [2 3 4] by repeating every value four
// times and all of them twice.
func (t *Tape) Expand(x *Var, shape ...int) *Var {
	if !t.valid("Expand", x) {
		return t.failed()
	}
	missing := len(shape) - len(x.shape)
	fits := missing >= 0
	for i := 0; fits && i < len(shape); i++ {
		d := 1
		if i >= missing {
			d = x.shape[i-missing]
		}
		fits = shape[i] > 0 && (d == 1 || d == shape[i])
	}
	if !fits {
		return t.fail("Expand", ErrShape, "%v to %v", x.shape, slices.Clone(shape))
	}
	// from[i] is the distance in x between two steps along dimension i.
	from, size := make([]int, len(shape)), 1
	for i := len(shape) - 1; i >= missing; i-- {
		if d := x.shape[i-missing]; d > 1 {
			from[i] = size
			size *= d
		}
	}
	return t.arrange(x, shape, from)
}

// Permute reorders the dimensions: dimension i of the result is dimension
// order[i] of x. Permute(x, 0, 2, 1) turns [2 3 5] into [2 5 3].
func (t *Tape) Permute(x *Var, order ...int) *Var {
	if !t.valid("Permute", x) {
		return t.failed()
	}
	sorted := slices.Clone(order)
	slices.Sort(sorted)
	valid := len(order) == len(x.shape)
	for i, d := range sorted {
		valid = valid && i == d
	}
	if !valid {
		return t.fail("Permute", ErrValue, "order %v of the dimensions of %v", slices.Clone(order), x.shape)
	}
	strides, size := make([]int, len(order)), 1
	for i := len(order) - 1; i >= 0; i-- {
		strides[i] = size
		size *= x.shape[i]
	}
	shape, from := make([]int, len(order)), make([]int, len(order))
	for i, d := range order {
		shape[i], from[i] = x.shape[d], strides[d]
	}
	return t.arrange(x, shape, from)
}

// arrange returns values of x in another order. from[i] is the distance in x
// between two neighbors along dimension i of the result.
func (t *Tape) arrange(x *Var, shape, from []int) *Var {
	if t.on != nil {
		if y := t.on.copy(t, x, shape, from, 0); y != nil {
			return y
		}
	}
	if !t.ready("arrange", x) {
		return t.failed()
	}
	y := t.result(shape, x)
	if len(shape) == 0 {
		shape, from = []int{1}, []int{0}
	}
	last := len(shape) - 1
	n, step := shape[last], from[last]
	at := make([]int, last)
	each := func(f func(to, from int)) { // for every row of the last dimension
		clear(at)
		pos := 0
		for to := 0; to < len(y.data); to += n {
			f(to, pos)
			for i := last - 1; i >= 0; i-- {
				at[i]++
				pos += from[i]
				if at[i] < shape[i] {
					break
				}
				pos -= shape[i] * from[i]
				at[i] = 0
			}
		}
	}
	each(func(to, from int) {
		row := y.data[to : to+n]
		if step == 1 {
			copy(row, x.data[from:from+n])
			return
		}
		for i := range row {
			row[i] = x.data[from+i*step]
		}
	})
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		each(func(to, from int) {
			for i, g := range y.grad[to : to+n] {
				x.grad[from+i*step] += g
			}
		})
	})
}

// Select returns the entries of one dimension with the given indices, in their
// order; an index may occur several times. Negative dimensions count from the
// end.
func (t *Tape) Select(x *Var, dim int, indices ...int) *Var {
	if !t.ready("Select", x) {
		return t.failed()
	}
	a, ok := t.axis("Select", x, dim)
	if !ok {
		return t.failed()
	}
	if len(indices) == 0 || slices.Min(indices) < 0 || slices.Max(indices) >= x.shape[a] {
		return t.fail("Select", ErrValue, "entries %v of %v, dimension %d", slices.Clone(indices), x.shape, dim)
	}
	indices = slices.Clone(indices)
	shape := slices.Clone(x.shape)
	shape[a] = len(indices)
	y := t.result(shape, x)
	rows, inner := product(shape[:a]), product(shape[a+1:])
	each := func(f func(to, from int)) {
		for r := range rows {
			for i, k := range indices {
				f((r*len(indices)+i)*inner, (r*x.shape[a]+k)*inner)
			}
		}
	}
	each(func(to, from int) { copy(y.data[to:to+inner], x.data[from:from+inner]) })
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		each(func(to, from int) { kernels.Axpy(1, y.grad[to:to+inner], x.grad[from:from+inner]) })
	})
}
