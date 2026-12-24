package grad

import (
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// PackedWeights are weights [out, in] with 4 or 8 bits each, for networks that would be too
// large with float32. Every 32 neighboring weights of an output have a scale and a smallest
// value of their own, so the errors are small. They cannot be trained, but gradients pass
// through them to what comes before.
type PackedWeights = kernels.Blocks

// PackSize is the number of weights with a common scale.
const PackSize = 32

// NewPackedWeights returns weights that are all zero, to be filled with SetRow or Set. bits
// is 4 or 8. top is the largest absolute value among them.
func NewPackedWeights(out, in, bits int, top float32) (*PackedWeights, error) {
	if out < 1 || in < 1 || in > 1<<24 || bits != 4 && bits != 8 || !(top >= 0) || math.IsInf(float64(top), 0) {
		return nil, ErrValue
	}
	return kernels.NewBlocks(out, in, bits, top), nil
}

// LinearPacked is Linear with packed weights: x·wᵀ + b. b may be nil. The gradient reaches x
// and b, but not the weights.
func (t *Tape) LinearPacked(x *Var, w *PackedWeights, b *Var) *Var {
	if t.on != nil && t.valid("LinearPacked", x) {
		if y := t.on.linearPacked(t, x, w, b); y != nil {
			return y
		}
	}
	if !t.ready("LinearPacked", x) || b != nil && !t.ready("LinearPacked", b) {
		return t.failed()
	}
	d := len(x.shape)
	if w == nil || x.Dim(-1) != w.In || b != nil && !slices.Equal(b.shape, []int{w.Out}) {
		return t.fail("LinearPacked", ErrShape, "input %v does not fit the weights or the bias", x.shape)
	}
	m := len(x.data) / w.In
	y := t.newVar(x.shape)
	y.shape[d-1] = w.Out
	y.data, y.owned = t.buffer(m*w.Out), true
	t.work += int64(m) * int64(w.In) * int64(w.Out) / 4
	kernels.LinearBlocks(t.run, y.data, x.data, w, b.values(), m)
	if x.grad == nil && (b == nil || b.grad == nil) {
		return y
	}
	y.grad = t.buffer(len(y.data))
	return t.record(y, func() {
		if x.grad != nil {
			kernels.LinearBlocksGrad(t.run, x.grad, y.grad, w, m)
		}
		if b != nil && b.grad != nil {
			for r := range m {
				kernels.Axpy(1, part(y.grad, r, w.Out), b.grad)
			}
		}
	})
}

// EmbeddingPacked is Embedding with a packed table: it returns the row of w for every
// number in x.
func (t *Tape) EmbeddingPacked(w *PackedWeights, x *Var) *Var {
	if !t.ready("EmbeddingPacked", x) {
		return t.failed()
	}
	if w == nil {
		return t.fail("EmbeddingPacked", ErrValue, "no table")
	}
	if !t.rows("EmbeddingPacked", x, w.Out) {
		return t.failed()
	}
	y := t.newVar(x.shape)
	y.shape = append(y.shape, w.In)
	y.data, y.owned = t.buffer(len(x.data)*w.In), true
	for i, v := range x.data {
		w.Row(part(y.data, i, w.In), int(v))
	}
	return y
}
