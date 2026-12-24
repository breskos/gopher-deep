package grad

import (
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// axis returns dimension i of x, counted from the end if it is negative.
func (t *Tape) axis(op string, x *Var, i int) (int, bool) {
	a := i
	if a < 0 {
		a += len(x.shape)
	}
	if a < 0 || a >= len(x.shape) {
		t.fail(op, ErrShape, "%v has no dimension %d", x.shape, i)
		return 0, false
	}
	return a, true
}

func product(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// Concat joins values along one dimension, for example [8 3] and [8 5] along
// dimension 1 to [8 8]. All other dimensions must be equal. Negative
// dimensions count from the end.
func (t *Tape) Concat(dim int, xs ...*Var) *Var {
	if t.on != nil {
		if y := t.on.concat(t, dim, xs); y != nil {
			return y
		}
	}
	if !t.ready("Concat", xs...) {
		return t.failed()
	}
	if len(xs) == 0 {
		return t.fail("Concat", ErrValue, "nothing to join")
	}
	a, ok := t.axis("Concat", xs[0], dim)
	if !ok {
		return t.failed()
	}
	shape := slices.Clone(xs[0].shape)
	for _, x := range xs[1:] {
		if len(x.shape) != len(shape) || !slices.Equal(x.shape[:a], shape[:a]) || !slices.Equal(x.shape[a+1:], shape[a+1:]) {
			return t.fail("Concat", ErrShape, "%v and %v along dimension %d", xs[0].shape, x.shape, dim)
		}
		shape[a] += x.shape[a]
	}
	y := t.result(shape, xs...)
	rows := product(shape[:a])
	width := len(y.data) / rows
	each := func(f func(x *Var, from, to, size int)) {
		at := 0
		for _, x := range xs {
			size := len(x.data) / rows
			for r := range rows {
				f(x, r*size, r*width+at, size)
			}
			at += size
		}
	}
	each(func(x *Var, from, to, size int) { copy(y.data[to:to+size], x.data[from:from+size]) })
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: concatStep, more: slices.Clone(xs), i: a})
	return t.record(y, func() {
		each(func(x *Var, from, to, size int) {
			if x.grad != nil {
				kernels.Axpy(1, y.grad[to:to+size], x.grad[from:from+size])
			}
		})
	})
}

// Slice returns the entries from (included) to to (excluded) of one dimension.
// Negative dimensions count from the end.
func (t *Tape) Slice(x *Var, dim, from, to int) *Var {
	if t.on != nil {
		if y := t.on.slice(t, x, dim, from, to); y != nil {
			return y
		}
	}
	if !t.ready("Slice", x) {
		return t.failed()
	}
	a, ok := t.axis("Slice", x, dim)
	if !ok {
		return t.failed()
	}
	if from < 0 || to > x.shape[a] || from >= to {
		return t.fail("Slice", ErrValue, "entries %d to %d of %v, dimension %d", from, to, x.shape, dim)
	}
	shape := slices.Clone(x.shape)
	shape[a] = to - from
	y := t.result(shape, x)
	rows, inner := product(shape[:a]), product(shape[a+1:])
	size, width := (to-from)*inner, x.shape[a]*inner
	for r := range rows {
		copy(part(y.data, r, size), x.data[r*width+from*inner:])
	}
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: sliceStep, a: x, i: a, j: from, k: to})
	return t.record(y, func() {
		for r := range rows {
			kernels.Axpy(1, part(y.grad, r, size), x.grad[r*width+from*inner:][:size])
		}
	})
}

// Transpose exchanges two dimensions, for example [2 3 5] to [2 5 3] with 1
// and 2. Negative dimensions count from the end.
func (t *Tape) Transpose(x *Var, dim1, dim2 int) *Var {
	if t.on != nil {
		if y := t.on.transpose(t, x, dim1, dim2); y != nil {
			return y
		}
	}
	if !t.ready("Transpose", x) {
		return t.failed()
	}
	a, ok1 := t.axis("Transpose", x, dim1)
	b, ok2 := t.axis("Transpose", x, dim2)
	if !ok1 || !ok2 {
		return t.failed()
	}
	a, b = min(a, b), max(a, b)
	shape := slices.Clone(x.shape)
	shape[a], shape[b] = shape[b], shape[a]
	y := t.result(shape, x)
	outer, inner := product(shape[:a]), product(shape[b+1:])
	na, middle, nb := x.shape[a], product(shape[a+1:b]), x.shape[b]
	block := na * middle * nb * inner
	each := func(f func(from, to int)) {
		for o := range outer {
			for i := range na {
				for m := range middle {
					for j := range nb {
						f(o*block+((i*middle+m)*nb+j)*inner, o*block+((j*middle+m)*na+i)*inner)
					}
				}
			}
		}
	}
	each(func(from, to int) { copy(y.data[to:to+inner], x.data[from:from+inner]) })
	if y.grad == nil {
		return y
	}
	defer t.derive(y, step{kind: transposeStep, a: x, i: a, j: b})
	return t.record(y, func() {
		each(func(from, to int) { kernels.Axpy(1, y.grad[to:to+inner], x.grad[from:from+inner]) })
	})
}

// MaxLast returns the maximum over the last n dimensions. Only the first of
// the largest values receives a gradient.
func (t *Tape) MaxLast(x *Var, n int) *Var {
	if !t.ready("MaxLast", x) {
		return t.failed()
	}
	if n < 1 || n >= len(x.shape) {
		return t.fail("MaxLast", ErrShape, "%d dimensions of %v", n, x.shape)
	}
	y := t.result(x.shape[:len(x.shape)-n], x)
	size := len(x.data) / len(y.data)
	best := func(i int) int {
		top := i * size
		for k := top + 1; k < (i+1)*size; k++ {
			if x.data[k] > x.data[top] {
				top = k
			}
		}
		return top
	}
	for i := range y.data {
		y.data[i] = x.data[best(i)]
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i, g := range y.grad {
			x.grad[best(i)] += g
		}
	})
}
