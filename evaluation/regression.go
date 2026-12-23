package evaluation

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Regression holds the predictions for data with values as targets. Create it
// with Regress or NewRegression.
type Regression struct {
	// Predicted and Actual hold one row per sample and one column per output.
	Predicted, Actual *tensor.Tensor
}

// Regress runs a network on a data set with values as targets.
func Regress(ctx context.Context, n *nn.Network, set data.Dataset) (*Regression, error) {
	out, want, err := nn.Outputs(ctx, n, set)
	if err != nil {
		return nil, err
	}
	return NewRegression(out, want.Y)
}

// NewRegression compares predicted with actual values. The first dimension of
// both are the samples.
func NewRegression(predicted, actual *tensor.Tensor) (*Regression, error) {
	p, a, err := rows(predicted, actual)
	return &Regression{Predicted: p, Actual: a}, err
}

// rows brings outputs and targets into the shape [samples, values].
func rows(out, want *tensor.Tensor) (o, w *tensor.Tensor, err error) {
	if out == nil || want == nil || out.Dims() == 0 || want.Dims() == 0 || out.Dim(0) != want.Dim(0) || out.Len() != want.Len() {
		return nil, nil, fmt.Errorf("%w: outputs %v and targets %v", ErrTargets, out, want)
	}
	n := out.Dim(0)
	if o, err = out.Reshape(n, out.Len()/n); err != nil {
		return nil, nil, err
	}
	w, err = want.Reshape(n, out.Len()/n)
	return o, w, err
}

func (e *Regression) mean(f func(d float64) float64) float64 {
	sum := 0.0
	for i, p := range e.Predicted.Data() {
		sum += f(float64(p) - float64(e.Actual.Data()[i]))
	}
	return sum / float64(e.Predicted.Len())
}

// MAE returns the mean absolute error, in the unit of the targets.
func (e *Regression) MAE() float64 { return e.mean(math.Abs) }

// RMSE returns the root of the mean squared error, in the unit of the targets.
// Large errors count more than in MAE.
func (e *Regression) RMSE() float64 {
	return math.Sqrt(e.mean(func(d float64) float64 { return d * d }))
}

// Bias returns the mean error. It is positive if the predictions are too high
// on average.
func (e *Regression) Bias() float64 { return e.mean(func(d float64) float64 { return d }) }

// R2 returns the share of the variance of the targets that the network
// explains, as the mean over all outputs: 1 is perfect, 0 is as good as always
// predicting the mean, and negative values are worse. It is NaN if the targets
// do not vary.
func (e *Regression) R2() float64 {
	cols := e.Actual.Dim(1)
	total, defined := 0.0, 0
	for c := range cols {
		var sum, rest, spread float64
		for i := c; i < e.Actual.Len(); i += cols {
			sum += float64(e.Actual.Data()[i])
		}
		mean := sum / float64(e.Actual.Dim(0))
		for i := c; i < e.Actual.Len(); i += cols {
			a := float64(e.Actual.Data()[i])
			d := a - float64(e.Predicted.Data()[i])
			rest, spread = rest+d*d, spread+(a-mean)*(a-mean)
		}
		if spread > 0 {
			total, defined = total+1-rest/spread, defined+1
		}
	}
	if defined == 0 {
		return math.NaN()
	}
	return total / float64(defined)
}

// ValueError is a wrong prediction of a regression.
type ValueError struct {
	// Sample is the number of the sample in the data set, Output the number of
	// the value.
	Sample, Output    int
	Actual, Predicted float64
}

// Worst returns the n values with the largest errors, the worst first.
func (e *Regression) Worst(n int) []ValueError {
	cols := e.Actual.Dim(1)
	all := make([]ValueError, e.Actual.Len())
	for i := range all {
		all[i] = ValueError{i / cols, i % cols, float64(e.Actual.Data()[i]), float64(e.Predicted.Data()[i])}
	}
	slices.SortStableFunc(all, func(a, b ValueError) int {
		x, y := math.Abs(a.Actual-a.Predicted), math.Abs(b.Actual-b.Predicted)
		if x > y {
			return -1
		}
		if x < y {
			return 1
		}
		return 0
	})
	return all[:max(min(n, len(all)), 0)]
}
