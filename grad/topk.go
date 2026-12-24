package grad

import "slices"

// TopK returns the k largest values along the last dimension, the largest first,
// and their positions there, in the same order as the values. Of equal values,
// the earlier one comes first. Only the chosen values receive a gradient.
//
// The positions choose what belongs to the values, for example with Select, or
// tell which parts of a network a sample needs.
func (t *Tape) TopK(x *Var, k int) (values *Var, positions []int) {
	if !t.ready("TopK", x) {
		return t.failed(), nil
	}
	d := len(x.shape)
	if d == 0 || k < 1 || k > x.shape[d-1] {
		return t.fail("TopK", ErrValue, "%d values of %v", k, x.shape), nil
	}
	n := x.shape[d-1]
	shape := slices.Clone(x.shape)
	shape[d-1] = k
	y := t.result(shape, x)
	positions = make([]int, len(y.data))
	t.run.Do(len(x.data)/n, 2*n, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			largest(x.data[r*n:(r+1)*n], y.data[r*k:(r+1)*k], positions[r*k:(r+1)*k])
		}
	})
	if y.grad == nil {
		return y, positions
	}
	return t.record(y, func() {
		for i, g := range y.grad {
			x.grad[i/k*n+positions[i]] += g
		}
	}), positions
}

// largest finds the len(top) largest values of x. While it looks, the smallest
// one found so far is at the root of a heap, so most values take one comparison.
func largest(x, top []float32, at []int) {
	k := len(top)
	// worse reports whether entry i belongs behind entry j.
	worse := func(i, j int) bool { return top[i] < top[j] || top[i] == top[j] && at[i] > at[j] }
	down := func(i, n int) {
		for {
			c := 2*i + 1
			if c >= n {
				return
			}
			if c+1 < n && worse(c+1, c) {
				c++
			}
			if !worse(c, i) {
				return
			}
			top[i], top[c], at[i], at[c] = top[c], top[i], at[c], at[i]
			i = c
		}
	}
	for i := range k {
		top[i], at[i] = x[i], i
	}
	for i := k/2 - 1; i >= 0; i-- {
		down(i, k)
	}
	for i, v := range x[k:] {
		if v > top[0] {
			top[0], at[0] = v, k+i
			down(0, k)
		}
	}
	for n := k - 1; n > 0; n-- { // the worst goes to the end
		top[0], top[n], at[0], at[n] = top[n], top[0], at[n], at[0]
		down(0, n)
	}
}
