package nn

import (
	"math"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
)

// muon keeps the state of Adam for the parameters that are no matrices.
type muon struct {
	adam
	shapes  map[int][2]int // rows and columns of the matrices
	scratch [5][]float32
}

const (
	muonMomentum = 0.95
	muonRounds   = 5
)

// Muon returns an optimizer that treats the weights of a layer as a matrix
// instead of single numbers. It evens out every step, so that a few strong
// directions do not decide everything, and often needs fewer epochs than Adam,
// above all for transformers. A step takes longer, which matters for small
// batches.
//
// Adam takes care of everything that is not such a matrix: biases, norms, and the
// tables of Embedding and Positions. Both use the same learning rate, and the
// values that suit DefaultAdam are a good start.
//
// Fit and Trainer tell Muon the shapes of the weights. If you call Step yourself,
// it does not know them and is the same as DefaultAdam.
func Muon() Optimizer {
	return &muon{adam: adam{slots: newSlots("mean", "square", "steps", "velocity"), beta1: 0.9, beta2: 0.999, eps: 1e-8}}
}

// learn finds the matrices among the parameters. Filters are matrices with one
// row per filter.
func (m *muon) learn(params []*grad.Param, tables map[*grad.Param]bool) {
	if m.shapes == nil {
		m.shapes = map[int][2]int{}
	}
	clear(m.shapes)
	for i, p := range params {
		if p.Buffer || tables[p] || p.Value.Dims() < 2 {
			continue
		}
		rows := p.Value.Dim(0)
		if columns := p.Value.Len() / rows; rows > 1 && columns > 1 {
			m.shapes[i] = [2]int{rows, columns}
		}
	}
}

func (m *muon) Step(key int, params, grads []float32, lr float64) {
	shape, ok := m.shapes[key]
	if !ok || shape[0]*shape[1] != len(params) {
		m.adam.Step(key, params, grads, lr)
		return
	}
	n := len(params)
	v, x := m.get("velocity", key, n), m.memory(0, n)
	m.run.Do(n, 4, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v[i] += (1 - muonMomentum) * (grads[i] - v[i])
			x[i] = grads[i] + muonMomentum*(v[i]-grads[i]) // one step ahead
		}
	})
	rows, columns := shape[0], shape[1]
	x = m.even(x, rows, columns)
	// The mean size of the changes becomes that of Adam.
	rate := float32(lr * 0.2 * math.Sqrt(float64(max(rows, columns))))
	m.run.Do(n, 1, func(lo, hi int) { kernels.Axpy(-rate, x[lo:hi], params[lo:hi]) })
}

func (m *muon) memory(i, n int) []float32 {
	if cap(m.scratch[i]) < n {
		m.scratch[i] = make([]float32, n)
	}
	return m.scratch[i][:n]
}

// even brings all singular values of x close to one, so that every direction
// changes equally. Every round applies the polynomial a·s + b·s³ + c·s⁵ to them,
// known as Newton-Schulz iteration.
//
// The rounds need only the product of x with itself on its short side, which is
// much smaller than x for most layers: x·xᵀ and x change by the same factor, so
// the factors are collected and applied to x once, at the end.
func (m *muon) even(x []float32, rows, columns int) []float32 {
	turned := m.memory(1, len(x))
	k, n := rows, columns
	if rows > columns { // the short side first
		kernels.Transpose(turned, x, rows, columns)
		x, turned, k, n = turned, x, columns, rows
	} else {
		kernels.Transpose(turned, x, rows, columns)
	}
	// Now x is k×n and turned is n×k.
	square := m.memory(2, 4*k*k)
	g, factor, step, other := square[:k*k], square[k*k:2*k*k], square[2*k*k:3*k*k], square[3*k*k:]
	kernels.Product(m.run, g, x, turned, k, n, k)
	var sum float64 // of the squares of x
	for i := range k {
		sum += float64(g[i*k+i])
	}
	size := math.Sqrt(sum) + 1e-7
	scale := float32(1 / (size * size))
	for i := range g {
		g[i] *= scale
	}
	clear(factor)
	for i := range k {
		factor[i*k+i] = float32(1 / size)
	}
	const a, b, c = 3.4445, -4.7750, 2.0315
	for round := range muonRounds {
		kernels.Product(m.run, step, g, g, k, k, k)
		for i, v := range step {
			step[i] = b*g[i] + c*v
		}
		for i := range k {
			step[i*k+i] += a
		}
		kernels.Product(m.run, other, step, factor, k, k, k)
		factor, other = other, factor
		if round < muonRounds-1 {
			kernels.Product(m.run, other, step, g, k, k, k)
			kernels.Product(m.run, g, other, step, k, k, k)
		}
	}
	if rows > columns { // factor is symmetric, so it can stand on the other side
		y := m.memory(3, len(x))
		kernels.Product(m.run, y, turned, factor, n, k, k)
		return y
	}
	y := m.memory(3, len(x))
	kernels.Product(m.run, y, factor, x, k, k, n)
	return y
}
