package nn

import (
	"errors"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// Loss compares the outputs of a network with the targets of a batch and
// returns a single value on the tape.
type Loss func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var

// CrossEntropy is the loss for classification. It needs Batch.Classes.
func CrossEntropy(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	return t.CrossEntropy(out, b.Classes)
}

// MeanSquaredError is the loss for regression. It needs Batch.Y with as many
// values as the network returns.
func MeanSquaredError(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	return t.MSE(out, targets(t, out, b))
}

// MeanAbsoluteError is a loss for regression that forgives wild targets more
// easily than MeanSquaredError and aims at the median.
func MeanAbsoluteError(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	return t.Mean(t.Abs(t.Sub(out, targets(t, out, b))))
}

// Huber returns a loss for regression that acts like MeanSquaredError for
// differences up to delta and like MeanAbsoluteError beyond. With targets of
// deviation 1, a delta of 1 is a good start.
func Huber(delta float64) Loss {
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		return t.Huber(out, targets(t, out, b), delta)
	}
}

// BinaryCrossEntropy is the loss for samples that can have several labels at
// once, or none. The network needs one output per label, and Batch.Y holds 1
// for every label that applies and 0 for the others.
func BinaryCrossEntropy(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	return t.BinaryCrossEntropy(out, targets(t, out, b))
}

// targets returns Batch.Y in the shape of the outputs.
func targets(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	if b.Y == nil {
		return t.Fail(errors.New("nn: this loss needs targets in Batch.Y"))
	}
	return t.Reshape(t.Const(b.Y), out.Shape()...)
}

// CrossEntropyConfig changes the usual loss for classification.
type CrossEntropyConfig struct {
	// Weights makes some classes more important, one value per class. Rare
	// classes need larger weights, see data.ClassWeights. Nil treats all the
	// same.
	Weights []float64
	// Smoothing spreads this share of every target evenly over all classes,
	// typically 0.1. The network becomes less sure of itself and often a little
	// better on new data.
	Smoothing float64
}

// CrossEntropyWith returns CrossEntropy with class weights and label
// smoothing. If a batch has no Classes, Batch.Y must hold a probability for
// every class, as data.MixUp produces.
func CrossEntropyWith(cfg CrossEntropyConfig) Loss {
	weights := slices.Clone(cfg.Weights)
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		if t.Err() != nil {
			return out
		}
		n := max(out.Dim(-1), 1)
		if weights != nil && len(weights) != n {
			return t.Fail(fmt.Errorf("nn: %d class weights for %d outputs", len(weights), n))
		}
		if !(cfg.Smoothing >= 0 && cfg.Smoothing < 1) {
			return t.Fail(fmt.Errorf("nn: smoothing must be in [0, 1), got %v", cfg.Smoothing))
		}
		want, err := tensor.New(out.Shape()...)
		if err != nil {
			return t.Fail(fmt.Errorf("nn: %w", err))
		}
		w := want.Data()
		switch {
		case b.Classes != nil:
			if len(b.Classes)*n != len(w) {
				return t.Fail(fmt.Errorf("nn: %d classes for outputs %v", len(b.Classes), out.Shape()))
			}
			for r, c := range b.Classes {
				if c >= n {
					return t.Fail(fmt.Errorf("nn: class %d of %d", c, n))
				}
				if c >= 0 {
					w[r*n+c] = 1
				}
			}
		case b.Y != nil && b.Y.Len() == len(w):
			copy(w, b.Y.Data())
		default:
			return t.Fail(fmt.Errorf("nn: the targets do not fit the outputs %v", out.Shape()))
		}
		weigh(w, n, weights, cfg.Smoothing)
		return t.SoftCrossEntropy(out, t.Const(want))
	}
}

// weigh applies smoothing and class weights to rows of probabilities and
// scales them so that the loss is the weighted mean over all rows with a
// target.
func weigh(w []float32, n int, weights []float64, smoothing float64) {
	var total float64
	for o := 0; o < len(w); o += n {
		row := w[o : o+n]
		factor, sum := 0.0, 0.0
		for i, v := range row {
			sum += float64(v)
			if weights == nil {
				factor += float64(v)
			} else {
				factor += float64(v) * weights[i]
			}
		}
		if sum == 0 {
			continue
		}
		for i, v := range row {
			row[i] = float32(factor * (float64(v)*(1-smoothing) + sum*smoothing/float64(n)))
		}
		total += factor
	}
	if total <= 0 {
		return
	}
	scale := float32(float64(len(w)/n) / total)
	for i := range w {
		w[i] *= scale
	}
}

// defaultLoss chooses the loss from the targets of the batch.
func defaultLoss(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	if b.Classes != nil {
		return CrossEntropy(t, out, b)
	}
	return MeanSquaredError(t, out, b)
}
