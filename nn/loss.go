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

// CTC is the loss for texts whose position is unknown: the network hears a
// sentence or sees a line of writing, and only the whole text is known, not when
// each letter comes. For every step, the network returns one score per token;
// token 0 means that nothing new begins. Batch.Classes holds the tokens of the
// text, see data.WithTokens. models.Transcribe reads the text.
func CTC(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var { return t.CTC(out, b.Classes) }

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

// Head is one of several tasks of a network, see Heads.
type Head struct {
	// Outputs is the number of outputs that belong to this task.
	Outputs int
	// Classes tells that the outputs are class scores. The task has one target
	// then, the index of the class; a negative one is ignored. Otherwise it has as
	// many target values as outputs.
	Classes bool
	// Weight scales the loss of the task. Default 1.
	Weight float64
}

// Heads returns a loss for networks that solve several tasks at once, for
// example the kind of a defect and its size. The network returns one row with
// the outputs of all tasks, and Batch.Y holds their targets, both in the order of
// the heads. Tasks with values use the mean squared error.
//
// The tasks share the layers in front, which often helps all of them. Give a
// task a smaller Weight if its loss is much larger than that of the others.
func Heads(heads ...Head) Loss {
	heads = slices.Clone(heads)
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		if t.Err() != nil {
			return out
		}
		outputs, values := 0, 0
		for _, h := range heads {
			if h.Outputs < 1 || !(h.Weight >= 0) {
				return t.Fail(fmt.Errorf("nn: a head needs outputs and no negative weight, got %+v", h))
			}
			outputs += h.Outputs
			if h.Classes {
				values++
			} else {
				values += h.Outputs
			}
		}
		n := out.Dim(0)
		if len(heads) == 0 || out.Dims() != 2 || out.Dim(1) != outputs || b.Y == nil || b.Y.Len() != n*values {
			return t.Fail(fmt.Errorf("nn: the heads need rows of %d outputs and %d targets, got outputs %v and targets %v", outputs, values, out.Shape(), b.Y))
		}
		var total *grad.Var
		from, column := 0, 0
		for _, h := range heads {
			part := t.Slice(out, 1, from, from+h.Outputs)
			from += h.Outputs
			var loss *grad.Var
			if h.Classes {
				classes := make([]int, n)
				for i := range classes {
					classes[i] = int(b.Y.Data()[i*values+column])
				}
				column++
				loss = t.CrossEntropy(part, classes)
			} else {
				want, err := tensor.New(n, h.Outputs)
				if err != nil {
					return t.Fail(err)
				}
				for i := range n {
					copy(want.Data()[i*h.Outputs:(i+1)*h.Outputs], b.Y.Data()[i*values+column:])
				}
				column += h.Outputs
				loss = t.MSE(part, t.Const(want))
			}
			if h.Weight != 0 && h.Weight != 1 {
				loss = t.Scale(loss, h.Weight)
			}
			if total == nil {
				total = loss
			} else {
				total = t.Add(total, loss)
			}
		}
		return total
	}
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
