package evaluation

import (
	"fmt"
	"io"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

// Intervals tells whether predicted ranges are honest. Create it with
// NewIntervals.
type Intervals struct {
	// Levels are those of nn.Quantiles.
	Levels []float64
	// Predicted has one row per target and one column per level.
	Predicted *tensor.Tensor
	// Actual holds the targets.
	Actual []float32
}

// NewIntervals compares the outputs of a network that was trained with
// nn.Quantiles with the targets. levels must be the same as in training, in
// ascending order.
func NewIntervals(out, want *tensor.Tensor, levels ...float64) (*Intervals, error) {
	if out == nil || want == nil || len(levels) == 0 || out.Len() != want.Len()*len(levels) {
		return nil, fmt.Errorf("%w: outputs %v, targets %v and %d levels", ErrTargets, out, want, len(levels))
	}
	if !slices.IsSorted(levels) || !(levels[0] > 0) || !(levels[len(levels)-1] < 1) {
		return nil, fmt.Errorf("%w: levels must be ascending and between 0 and 1, got %v", ErrTargets, levels)
	}
	p, err := out.Reshape(want.Len(), len(levels))
	if err != nil {
		return nil, err
	}
	p = p.Clone()
	for o := 0; o < p.Len(); o += len(levels) {
		slices.Sort(p.Data()[o : o+len(levels)]) // neighboring levels can cross
	}
	return &Intervals{Levels: slices.Clone(levels), Predicted: p, Actual: slices.Clone(want.Data())}, nil
}

func (e *Intervals) share(f func(row []float32, actual float32) bool) float64 {
	n, k := 0, len(e.Levels)
	for i, a := range e.Actual {
		if f(e.Predicted.Data()[i*k:(i+1)*k], a) {
			n++
		}
	}
	return float64(n) / float64(len(e.Actual))
}

// Below returns the share of targets that are not above the predictions of the
// level with the given number. It should be close to the level itself.
func (e *Intervals) Below(level int) float64 {
	if level < 0 || level >= len(e.Levels) {
		return math.NaN()
	}
	return e.share(func(row []float32, a float32) bool { return a <= row[level] })
}

// Coverage returns the share of targets between the predictions of the lowest
// and the highest level. Expected returns what it should be.
func (e *Intervals) Coverage() float64 {
	return e.share(func(row []float32, a float32) bool { return a >= row[0] && a <= row[len(row)-1] })
}

// Expected returns the share that the lowest and highest level promise.
func (e *Intervals) Expected() float64 { return e.Levels[len(e.Levels)-1] - e.Levels[0] }

// Width returns the mean distance between the lowest and the highest level.
// Among networks with an honest coverage, the one with the smallest width is the
// best.
func (e *Intervals) Width() float64 {
	var s float64
	k := len(e.Levels)
	for o := 0; o < e.Predicted.Len(); o += k {
		s += float64(e.Predicted.Data()[o+k-1]) - float64(e.Predicted.Data()[o])
	}
	return s / float64(len(e.Actual))
}

// Loss returns the loss of nn.Quantiles.
func (e *Intervals) Loss() float64 { return kernels.Pinball(e.Predicted.Data(), e.Actual, e.Levels) }

// WriteSummary writes a table with the promised and the real share per level.
func (e *Intervals) WriteSummary(w io.Writer) error {
	if _, err := fmt.Fprintf(w, "level  targets below\n"); err != nil {
		return err
	}
	for i, q := range e.Levels {
		if _, err := fmt.Fprintf(w, "%5.2f  %13.3f\n", q, e.Below(i)); err != nil {
			return err
		}
	}
	_, err := fmt.Fprintf(w, "inside: %.3f, expected %.3f, mean width %.4g\n", e.Coverage(), e.Expected(), e.Width())
	return err
}

// Margin returns a distance from the predictions within which the given share of
// new targets will lie, for example 0.9, whatever the errors look like. It turns
// any network for values into one with ranges: prediction ± Margin. The samples
// must be new to the network and similar to those to come. It returns +Inf if
// there are too few samples for the share, for example less than nine for 0.9.
func (e *Regression) Margin(share float64) float64 {
	errs := make([]float64, e.Actual.Len())
	for i, a := range e.Actual.Data() {
		errs[i] = math.Abs(float64(a) - float64(e.Predicted.Data()[i]))
	}
	slices.Sort(errs)
	// One more than the samples: the next one takes any place with equal chance.
	k := int(math.Ceil(share*float64(len(errs)+1) - 1e-9))
	if !(share > 0) || k < 1 {
		return 0
	}
	if k > len(errs) {
		return math.Inf(1)
	}
	return errs[k-1]
}
