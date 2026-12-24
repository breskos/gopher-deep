// Package evaluation measures how good a network is, beyond loss and accuracy:
// confusion matrix, precision, recall, F1, AUC, errors of regressions, and the
// samples a network gets wrong.
//
//	e, err := evaluation.Classify(ctx, net, test)
//	e.WriteSummary(os.Stdout)
//	for _, s := range e.Worst(10) { ... } // look at these samples
//
// The variables of type nn.Metric, such as MacroF1, measure a network during
// training, see nn.FitConfig.Metrics.
package evaluation

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrTargets is returned if the targets do not fit the kind of evaluation or
// the outputs of the network.
var ErrTargets = errors.New("evaluation: targets do not fit the outputs")

// Classification holds the predictions for data with one class per sample, or
// per step of a sequence. Create it with Classify or NewClassification.
type Classification struct {
	// Labels names the classes in the order of the outputs.
	Labels []string
	// Confusion counts the predictions: Confusion[actual][predicted].
	Confusion [][]int
	// Actual and Predicted hold the class of every row, -1 for rows without a
	// target, such as padding.
	Actual, Predicted []int
	// Probabilities holds one value per row and class.
	Probabilities *tensor.Tensor

	losses  []float64
	perItem int // rows per sample
	rows    int // rows with a target
}

// Classify runs a network on a data set with classes.
func Classify(ctx context.Context, n *nn.Network, set data.Dataset) (*Classification, error) {
	out, want, err := nn.Outputs(ctx, n, set)
	if err != nil {
		return nil, err
	}
	if t := n.Temperature(); t != 1 {
		for i := range out.Data() {
			out.Data()[i] /= float32(t)
		}
	}
	return NewClassification(n.Labels(), out, want.Classes)
}

// NewClassification evaluates raw outputs [samples, ..., classes], for example
// of another library, with one class per row. Without labels, the classes are
// named by their numbers.
func NewClassification(labels []string, out *tensor.Tensor, classes []int) (*Classification, error) {
	if out == nil || out.Dims() < 2 || len(classes) == 0 || len(classes)*out.Dim(-1) != out.Len() {
		return nil, fmt.Errorf("%w: outputs %v and %d classes", ErrTargets, out, len(classes))
	}
	n := out.Dim(-1)
	if len(labels) == 0 {
		for i := range n {
			labels = append(labels, strconv.Itoa(i))
		}
	}
	if len(labels) != n {
		return nil, fmt.Errorf("%w: %d labels for %d outputs", ErrTargets, len(labels), n)
	}
	p, err := tensor.New(len(classes), n)
	if err != nil {
		return nil, err
	}
	kernels.Softmax(p.Data(), out.Data(), n)
	e := &Classification{
		Labels: slices.Clone(labels), Confusion: make([][]int, n), Actual: slices.Clone(classes),
		Predicted: make([]int, len(classes)), Probabilities: p, losses: make([]float64, len(classes)), perItem: len(classes) / out.Dim(0),
	}
	for i := range e.Confusion {
		e.Confusion[i] = make([]int, n)
	}
	logs := make([]float64, n)
	row := make([]float64, n)
	for r, c := range classes {
		if c >= n {
			return nil, fmt.Errorf("%w: class %d of %d", ErrTargets, c, n)
		}
		if c < 0 {
			e.Actual[r], e.Predicted[r] = -1, -1
			continue
		}
		for i, v := range out.Data()[r*n : (r+1)*n] {
			row[i] = float64(v)
		}
		kernels.LogSoftmax(logs, row, n)
		e.losses[r] = -logs[c]
		e.Predicted[r] = nn.ArgMax(out.Data()[r*n : (r+1)*n])
		e.Confusion[c][e.Predicted[r]]++
		e.rows++
	}
	if e.rows == 0 {
		return nil, fmt.Errorf("%w: no row has a class", ErrTargets)
	}
	return e, nil
}

func ratio(a, b int) float64 {
	if b == 0 {
		return math.NaN()
	}
	return float64(a) / float64(b)
}

// class returns the number of a label, or -1.
func (e *Classification) class(label string) int { return slices.Index(e.Labels, label) }

// counts returns the right, wrong and missed predictions of a class.
func (e *Classification) counts(c int) (right, wrong, missed int) {
	for i := range e.Labels {
		if i != c {
			wrong += e.Confusion[i][c]
			missed += e.Confusion[c][i]
		}
	}
	return e.Confusion[c][c], wrong, missed
}

// Accuracy returns the share of right predictions.
func (e *Classification) Accuracy() float64 {
	right := 0
	for i := range e.Labels {
		right += e.Confusion[i][i]
	}
	return ratio(right, e.rows)
}

// TopK returns the share of rows whose class is among the k most likely ones.
func (e *Classification) TopK(k int) float64 {
	right := 0
	n := len(e.Labels)
	for r, c := range e.Actual {
		if c < 0 {
			continue
		}
		row := e.Probabilities.Data()[r*n : (r+1)*n]
		better := 0
		for i, p := range row {
			if p > row[c] || p == row[c] && i < c {
				better++
			}
		}
		if better < k {
			right++
		}
	}
	return ratio(right, e.rows)
}

// Precision returns how many of the predictions of a label are right. Like the
// other values per label, it is NaN if it is not defined, here because the
// label was never predicted, or if there is no such label.
func (e *Classification) Precision(label string) float64 {
	c := e.class(label)
	if c < 0 {
		return math.NaN()
	}
	right, wrong, _ := e.counts(c)
	return ratio(right, right+wrong)
}

// Recall returns how many of the samples of a label are found.
func (e *Classification) Recall(label string) float64 {
	c := e.class(label)
	if c < 0 {
		return math.NaN()
	}
	right, _, missed := e.counts(c)
	return ratio(right, right+missed)
}

// Specificity returns how many of the samples of other labels are not
// predicted as this one.
func (e *Classification) Specificity(label string) float64 {
	c := e.class(label)
	if c < 0 {
		return math.NaN()
	}
	right, wrong, missed := e.counts(c)
	others := e.rows - right - missed
	return ratio(others-wrong, others)
}

// F1 returns the harmonic mean of precision and recall of a label.
func (e *Classification) F1(label string) float64 {
	c := e.class(label)
	if c < 0 {
		return math.NaN()
	}
	return e.f1(c)
}

func (e *Classification) f1(c int) float64 {
	right, wrong, missed := e.counts(c)
	return ratio(2*right, 2*right+wrong+missed)
}

// mean returns the mean of the defined values of all classes.
func (e *Classification) mean(f func(c int) float64) float64 {
	sum, n := 0.0, 0
	for c := range e.Labels {
		if v := f(c); !math.IsNaN(v) {
			sum, n = sum+v, n+1
		}
	}
	if n == 0 {
		return math.NaN()
	}
	return sum / float64(n)
}

// MacroF1 returns the mean of F1 over all labels, so rare ones count as much
// as frequent ones.
func (e *Classification) MacroF1() float64 { return e.mean(e.f1) }

// BalancedAccuracy returns the mean of Recall over all labels. Unlike
// Accuracy, it is not high just because a network always predicts the most
// frequent label.
func (e *Classification) BalancedAccuracy() float64 {
	return e.mean(func(c int) float64 { return e.Recall(e.Labels[c]) })
}

// IoU returns how well the predicted area of a label and the real one overlap,
// for networks that assign a class to every pixel: the pixels that both share,
// divided by those that at least one of them covers. 1 is perfect. It is NaN if
// the label occurs in neither.
func (e *Classification) IoU(label string) float64 {
	c := e.class(label)
	if c < 0 {
		return math.NaN()
	}
	return e.iou(c)
}

func (e *Classification) iou(c int) float64 {
	either := -e.Confusion[c][c]
	for i := range e.Labels {
		either += e.Confusion[c][i] + e.Confusion[i][c]
	}
	if either == 0 {
		return math.NaN()
	}
	return float64(e.Confusion[c][c]) / float64(either)
}

// MeanIoU returns the mean of IoU over all labels that occur, the usual measure
// for the segmentation of images.
func (e *Classification) MeanIoU() float64 {
	var sum float64
	n := 0
	for c := range e.Labels {
		if v := e.iou(c); !math.IsNaN(v) {
			sum, n = sum+v, n+1
		}
	}
	return sum / float64(n)
}

// AUC returns the area under the ROC curve of a label against all others: the
// probability that a sample of the label gets a higher score than another one.
// 0.5 is guessing, 1 is perfect.
func (e *Classification) AUC(label string) float64 {
	c := e.class(label)
	if c < 0 {
		return math.NaN()
	}
	return e.auc(c)
}

func (e *Classification) auc(c int) float64 {
	var scores []float32
	var yes []bool
	for r, a := range e.Actual {
		if a >= 0 {
			scores = append(scores, e.Probabilities.Data()[r*len(e.Labels)+c])
			yes = append(yes, a == c)
		}
	}
	return auc(scores, yes)
}

// auc returns the area under the ROC curve from the ranks of the scores.
func auc(scores []float32, yes []bool) float64 {
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		switch {
		case scores[a] < scores[b]:
			return -1
		case scores[a] > scores[b]:
			return 1
		}
		return 0
	})
	ranks, positives := 0.0, 0
	for i := 0; i < len(order); {
		j, tied := i, 0
		for ; j < len(order) && scores[order[j]] == scores[order[i]]; j++ {
			if yes[order[j]] {
				tied++
			}
		}
		ranks += float64(tied) * float64(i+j+1) / 2 // equal scores share the mean rank
		positives += tied
		i = j
	}
	p, n := float64(positives), float64(len(scores)-positives)
	if p == 0 || n == 0 {
		return math.NaN()
	}
	return (ranks - p*(p+1)/2) / (p * n)
}

// MacroAUC returns the mean of AUC over all labels.
func (e *Classification) MacroAUC() float64 { return e.mean(e.auc) }

// LogLoss returns the mean loss, the same as nn.CrossEntropy.
func (e *Classification) LogLoss() float64 {
	sum := 0.0
	for _, l := range e.losses {
		sum += l
	}
	return sum / float64(e.rows)
}

// Prediction is the result for one row.
type Prediction struct {
	// Sample is the number of the sample in the data set, Step the position
	// within a sequence, or 0.
	Sample, Step int
	// Actual and Predicted are the right and the predicted label.
	Actual, Predicted string
	// Probability is the probability of the predicted label.
	Probability float64
	// Loss is high if the network was sure and wrong.
	Loss float64
}

func (e *Classification) prediction(r int) Prediction {
	return Prediction{
		Sample: r / e.perItem, Step: r % e.perItem, Actual: e.Labels[e.Actual[r]], Predicted: e.Labels[e.Predicted[r]],
		Probability: float64(e.Probabilities.Data()[r*len(e.Labels)+e.Predicted[r]]), Loss: e.losses[r],
	}
}

// Worst returns the n rows with the highest loss, the worst first. Looking at
// them is the quickest way to understand a network: they show wrong labels,
// bad inputs and cases that the training data lacks.
func (e *Classification) Worst(n int) []Prediction {
	var rows []int
	for r, c := range e.Actual {
		if c >= 0 {
			rows = append(rows, r)
		}
	}
	slices.SortStableFunc(rows, func(a, b int) int {
		if e.losses[a] > e.losses[b] {
			return -1
		}
		if e.losses[a] < e.losses[b] {
			return 1
		}
		return 0
	})
	out := make([]Prediction, 0, max(min(n, len(rows)), 0))
	for _, r := range rows[:cap(out)] {
		out = append(out, e.prediction(r))
	}
	return out
}

// Mistake is a pair of labels that a network confuses.
type Mistake struct {
	Actual, Predicted string
	Count             int
	// Share is the share of the samples of Actual.
	Share float64
}

// Mistakes returns the n most frequent confusions.
func (e *Classification) Mistakes(n int) []Mistake {
	var out []Mistake
	for a, row := range e.Confusion {
		total := 0
		for _, k := range row {
			total += k
		}
		for p, k := range row {
			if a != p && k > 0 {
				out = append(out, Mistake{e.Labels[a], e.Labels[p], k, ratio(k, total)})
			}
		}
	}
	slices.SortStableFunc(out, func(a, b Mistake) int { return b.Count - a.Count })
	return out[:max(min(n, len(out)), 0)]
}
