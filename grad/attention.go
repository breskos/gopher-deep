package grad

import (
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Attention computes softmax(q·kᵀ / sqrt(d))·v, the core of transformers, for
// queries q [batch, steps, size] and keys k and values v [batch, keys, size].
// The size is divided among the heads, which work independently with d =
// size/heads values each. If causal is true, a step sees only keys up to its
// own position.
func (t *Tape) Attention(q, k, v *Var, heads int, causal bool) *Var {
	if !t.ready("Attention", q, k, v) {
		return t.failed()
	}
	a := kernels.Attention{Steps: q.Dim(1), Keys: k.Dim(1), Size: q.Dim(2), Heads: heads, Causal: causal}
	if len(q.shape) != 3 || len(k.shape) != 3 || !slices.Equal(k.shape, v.shape) || k.shape[0] != q.shape[0] || k.shape[2] != a.Size {
		return t.fail("Attention", ErrShape, "queries %v, keys %v, values %v", q.shape, k.shape, v.shape)
	}
	if heads < 1 || a.Size%heads != 0 {
		return t.fail("Attention", ErrValue, "%d values cannot be divided among %d heads", a.Size, heads)
	}
	n, size := q.shape[0], a.Weights()
	in, out := a.Keys*a.Size, a.Steps*a.Size
	y := t.result(q.shape, q, k, v)
	forward, back := a.Scratch()
	if y.grad == nil && (t.run <= 1 || n == 1) { // no goroutines and no allocations
		weights, scratch := t.buffer(size), t.buffer(forward)
		for i := range n {
			kernels.AttentionForward(a, part(y.data, i, out), part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), weights, scratch)
		}
		t.release(weights)
		t.release(scratch)
		return y
	}
	weights := t.buffer(n * size)
	t.eachWithScratch(n, forward, func(i int, scratch []float32) {
		kernels.AttentionForward(a, part(y.data, i, out), part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), part(weights, i, size), scratch)
	})
	if y.grad == nil {
		t.release(weights)
		return y
	}
	return t.record(y, func() {
		t.eachWithScratch(n, back, func(i int, scratch []float32) {
			kernels.AttentionBackward(a, part(q.grad, i, out), part(k.grad, i, in), part(v.grad, i, in), part(y.grad, i, out),
				part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), part(weights, i, size), scratch)
		})
		t.release(weights)
	})
}

// LayerNorm normalizes the last dimension of x to mean 0 and deviation 1, then
// multiplies by gain and adds shift. Both have one value per element of the
// last dimension.
func (t *Tape) LayerNorm(x, gain, shift *Var) *Var {
	if !t.ready("LayerNorm", x, gain, shift) {
		return t.failed()
	}
	n := x.Dim(-1)
	if len(gain.data) != n || len(shift.data) != n {
		return t.fail("LayerNorm", ErrShape, "input %v, gain %v, shift %v", x.shape, gain.shape, shift.shape)
	}
	rows := len(x.data) / n
	y := t.result(x.shape, x, gain, shift)
	if t.run.Serial(rows, 5*n) {
		kernels.LayerNorm(y.data, x.data, gain.data, shift.data, n)
	} else {
		t.run.Do(rows, 5*n, func(lo, hi int) {
			kernels.LayerNorm(y.data[lo*n:hi*n], x.data[lo*n:hi*n], gain.data, shift.data, n)
		})
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		kernels.LayerNormGrad(x.grad, gain.grad, shift.grad, y.grad, x.data, gain.data, n)
	})
}

// GELU returns x·P(X <= x) for a normal distribution, a smooth variant of ReLU
// that transformers use.
func (t *Tape) GELU(x *Var) *Var { return t.apply("GELU", kernels.GELU, x) }
