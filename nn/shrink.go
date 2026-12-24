package nn

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// Prune sets the smallest weights of the network to zero, for example 0.5 for
// half of them, and returns the number of zeros. Biases, normalizations
// and frozen parameters are not changed. Train a little afterwards with
// FitConfig.KeepZeros, so that the other weights make up for the loss.
//
// The network does not get faster, because it still computes with the zeros, but
// a compressed file gets smaller. For a faster network, train a smaller one with
// Distill.
func (n *Network) Prune(share float64) (int, error) {
	if !(share >= 0 && share < 1) {
		return 0, fmt.Errorf("nn: the share of zeros must be in [0, 1), got %v", share)
	}
	if n.adapted() {
		return 0, ErrLoRA
	}
	var sizes []float32
	var params []*grad.Param
	for _, p := range n.params {
		if p.Buffer || p.Frozen || p.Value.Dims() < 2 {
			continue
		}
		params = append(params, p)
		// The scale of the layers differs, so compare with their mean square.
		scale := rms(p.Value.Data())
		for _, w := range p.Value.Data() {
			sizes = append(sizes, relative(w, scale))
		}
	}
	if len(sizes) == 0 {
		return 0, errors.New("nn: the network has no weights to prune")
	}
	k := int(share * float64(len(sizes)))
	if k == 0 {
		return 0, nil
	}
	slices.Sort(sizes)
	limit := sizes[k-1]
	zeros := 0
	for _, p := range params {
		w := p.Value.Data()
		scale := rms(w)
		for i, v := range w {
			if relative(v, scale) <= limit {
				w[i] = 0
				zeros++
			}
		}
	}
	return zeros, nil
}

func rms(w []float32) float64 {
	var sum float64
	for _, v := range w {
		sum += float64(v) * float64(v)
	}
	return max(math.Sqrt(sum/float64(len(w))), 1e-30)
}

func relative(w float32, scale float64) float32 { return float32(math.Abs(float64(w)) / scale) }

// Distill returns a loss that trains a small network to imitate a large one. The
// probabilities of the teacher say more than the right class alone, for example
// that a sample is a cat but looks a little like a dog. This can make the small
// network better than training on the classes only, but not always; compare both.
//
// temperature makes the probabilities softer, usually 2 to 5. share is the
// weight of the teacher, usually 0.5 to 0.9; the rest goes to the classes of the
// data, which are not needed with a share of 1. Both networks need the same
// input and outputs. FitConfig.CacheFrozen is not possible.
func Distill(teacher *Network, temperature, share float64) Loss {
	tapes := sync.Pool{New: func() any { return grad.NewTape(grad.NoGrad(), grad.Workers(runtime.GOMAXPROCS(0))) }}
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		if t.Err() != nil {
			return out
		}
		if teacher == nil || !(temperature > 0) || !finite(temperature) || !(share >= 0 && share <= 1) {
			return t.Fail(fmt.Errorf("nn: Distill needs a teacher, a positive temperature and a share in [0, 1], got %v and %v", temperature, share))
		}
		if err := teacher.checkBatch(b.X); err != nil {
			return t.Fail(fmt.Errorf("nn: Distill: %w", err))
		}
		tape := tapes.Get().(*grad.Tape)
		defer tapes.Put(tape)
		tape.Reset()
		want := tape.Softmax(tape.Scale(teacher.forward(tape, tape.Const(b.X), teacher.parts(b.X.Dim(0), false)), 1/temperature))
		if err := tape.Err(); err != nil {
			return t.Fail(err)
		}
		if !slices.Equal(want.Shape(), out.Shape()) {
			return t.Fail(fmt.Errorf("nn: Distill: the teacher returns %v, the network %v", want.Shape(), out.Shape()))
		}
		target, err := tensor.FromSlice(slices.Clone(want.Data()), want.Shape()...)
		if err != nil {
			return t.Fail(err)
		}
		// The square keeps the gradients as large as those of the classes.
		loss := t.Scale(t.SoftCrossEntropy(t.Scale(out, 1/temperature), t.Const(target)), share*temperature*temperature)
		if share < 1 {
			loss = t.Add(loss, t.Scale(t.CrossEntropy(out, b.Classes), 1-share))
		}
		return loss
	}
}
