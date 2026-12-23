package evaluation

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strconv"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// MultiLabel holds the predictions for samples that can have several labels at
// once, for networks trained with nn.BinaryCrossEntropy. Create it with Tag or
// NewMultiLabel.
type MultiLabel struct {
	Labels []string
	// Threshold is the probability from which a label is predicted.
	Threshold float64

	scores, want *tensor.Tensor // probabilities and 0 or 1, [samples, labels]
}

// Tag runs a network on a data set whose targets are 1 for every label that
// applies and 0 for the others. A label is predicted from a probability of
// threshold, usually 0.5.
func Tag(ctx context.Context, n *nn.Network, set data.Dataset, threshold float64) (*MultiLabel, error) {
	out, want, err := nn.Outputs(ctx, n, set)
	if err != nil {
		return nil, err
	}
	return NewMultiLabel(n.Labels(), out, want.Y, threshold)
}

// NewMultiLabel evaluates raw outputs [samples, labels]. Without labels, they
// are named by their numbers.
func NewMultiLabel(labels []string, out, want *tensor.Tensor, threshold float64) (*MultiLabel, error) {
	o, w, err := rows(out, want)
	if err != nil {
		return nil, err
	}
	if !(threshold > 0 && threshold < 1) {
		return nil, fmt.Errorf("evaluation: the threshold must be between 0 and 1, got %v", threshold)
	}
	if len(labels) == 0 {
		for i := range o.Dim(1) {
			labels = append(labels, strconv.Itoa(i))
		}
	}
	if len(labels) != o.Dim(1) {
		return nil, fmt.Errorf("%w: %d labels for %d outputs", ErrTargets, len(labels), o.Dim(1))
	}
	p := o.Clone()
	for i, v := range p.Data() {
		p.Data()[i] = float32(1 / (1 + math.Exp(-float64(v))))
	}
	return &MultiLabel{Labels: slices.Clone(labels), Threshold: threshold, scores: p, want: w}, nil
}

// counts compares predictions with targets for one label, or all if c is -1.
func (e *MultiLabel) counts(c int) (right, wrong, missed int) {
	for i, p := range e.scores.Data() {
		if c >= 0 && i%len(e.Labels) != c {
			continue
		}
		switch yes, said := e.want.Data()[i] >= 0.5, float64(p) >= e.Threshold; {
		case yes && said:
			right++
		case said:
			wrong++
		case yes:
			missed++
		}
	}
	return right, wrong, missed
}

// Precision returns how many of the predictions of a label are right, or NaN
// if there are none.
func (e *MultiLabel) Precision(label string) float64 {
	c := slices.Index(e.Labels, label)
	if c < 0 {
		return math.NaN()
	}
	right, wrong, _ := e.counts(c)
	return ratio(right, right+wrong)
}

// Recall returns how many of the samples with a label are found.
func (e *MultiLabel) Recall(label string) float64 {
	c := slices.Index(e.Labels, label)
	if c < 0 {
		return math.NaN()
	}
	right, _, missed := e.counts(c)
	return ratio(right, right+missed)
}

// F1 returns the harmonic mean of precision and recall of a label.
func (e *MultiLabel) F1(label string) float64 {
	c := slices.Index(e.Labels, label)
	if c < 0 {
		return math.NaN()
	}
	return e.f1(c)
}

func (e *MultiLabel) f1(c int) float64 {
	right, wrong, missed := e.counts(c)
	return ratio(2*right, 2*right+wrong+missed)
}

// MicroF1 returns F1 over all predictions together.
func (e *MultiLabel) MicroF1() float64 { return e.f1(-1) }

// MacroF1 returns the mean of F1 over all labels.
func (e *MultiLabel) MacroF1() float64 {
	sum, n := 0.0, 0
	for c := range e.Labels {
		if v := e.f1(c); !math.IsNaN(v) {
			sum, n = sum+v, n+1
		}
	}
	if n == 0 {
		return math.NaN()
	}
	return sum / float64(n)
}

// AUC returns the area under the ROC curve of a label, see
// Classification.AUC.
func (e *MultiLabel) AUC(label string) float64 {
	c := slices.Index(e.Labels, label)
	if c < 0 {
		return math.NaN()
	}
	var scores []float32
	var yes []bool
	for i := c; i < e.scores.Len(); i += len(e.Labels) {
		scores, yes = append(scores, e.scores.Data()[i]), append(yes, e.want.Data()[i] >= 0.5)
	}
	return auc(scores, yes)
}

// ExactMatch returns the share of samples for which every label is right.
func (e *MultiLabel) ExactMatch() float64 {
	n, right := len(e.Labels), 0
	for s := range e.scores.Dim(0) {
		ok := true
		for i := s * n; i < (s+1)*n; i++ {
			ok = ok && (e.want.Data()[i] >= 0.5) == (float64(e.scores.Data()[i]) >= e.Threshold)
		}
		if ok {
			right++
		}
	}
	return ratio(right, e.scores.Dim(0))
}
