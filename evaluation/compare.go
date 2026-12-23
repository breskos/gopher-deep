package evaluation

import (
	"context"
	"math"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
)

// Comparison tells which of two networks is better on the same samples.
type Comparison struct {
	// Samples is the number of samples with a target.
	Samples int
	// Current and Candidate are the accuracies for classes, and the mean absolute
	// errors for values.
	Current, Candidate float64
	// Gain is the advantage of the candidate, positive if it is better. Error is
	// the standard error of Gain: how much it varies by the choice of samples.
	Gain, Error float64
}

// Better reports whether the candidate is better by more than chance explains:
// if both were equally good, it would be true in about 1 of 20 cases.
func (c *Comparison) Better() bool { return c.Samples > 1 && c.Gain > 1.645*c.Error }

// Compare runs two networks on the same data, which neither of them should have
// seen in training. Both are measured by their accuracy, or by the mean absolute
// error if the targets are values.
func Compare(ctx context.Context, current, candidate *nn.Network, set data.Dataset) (*Comparison, error) {
	a, err := scores(ctx, current, set)
	if err != nil {
		return nil, err
	}
	b, err := scores(ctx, candidate, set)
	if err != nil {
		return nil, err
	}
	c := &Comparison{}
	var squares float64
	for i := range a.values {
		if math.IsNaN(a.values[i]) { // no target
			continue
		}
		c.Samples++
		c.Current += a.values[i]
		c.Candidate += b.values[i]
		gain := b.values[i] - a.values[i]
		c.Gain += gain
		squares += gain * gain
	}
	n := float64(c.Samples)
	c.Current, c.Candidate, c.Gain = c.Current/n, c.Candidate/n, c.Gain/n
	if n > 1 {
		c.Error = math.Sqrt(max(squares/n-c.Gain*c.Gain, 0) / (n - 1))
	}
	if a.errors {
		c.Gain = -c.Gain
	}
	return c, nil
}

type sampleScores struct {
	values []float64 // one per sample, NaN without a target
	errors bool      // smaller is better
}

// scores returns the accuracy or the error of every sample. The steps of one
// sample belong together, so they count as one.
func scores(ctx context.Context, n *nn.Network, set data.Dataset) (sampleScores, error) {
	out, want, err := nn.Outputs(ctx, n, set)
	if err != nil {
		return sampleScores{}, err
	}
	if want.Y != nil {
		e, err := NewRegression(out, want.Y)
		if err != nil {
			return sampleScores{}, err
		}
		s := sampleScores{values: make([]float64, e.Actual.Dim(0)), errors: true}
		for i, p := range e.Predicted.Data() {
			s.values[i/e.Actual.Dim(1)] += math.Abs(float64(p)-float64(e.Actual.Data()[i])) / float64(e.Actual.Dim(1))
		}
		return s, nil
	}
	e, err := NewClassification(n.Labels(), out, want.Classes)
	if err != nil {
		return sampleScores{}, err
	}
	s := sampleScores{values: make([]float64, len(e.Actual)/e.perItem)}
	for i := range s.values {
		right, rows := 0.0, 0.0
		for r := i * e.perItem; r < (i+1)*e.perItem; r++ {
			if e.Actual[r] >= 0 {
				rows++
				if e.Actual[r] == e.Predicted[r] {
					right++
				}
			}
		}
		s.values[i] = right / rows
	}
	return s, nil
}
