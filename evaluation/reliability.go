package evaluation

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// CalibrationBin holds the predictions with similar probabilities.
type CalibrationBin struct {
	// Low and High are the limits of the probability.
	Low, High float64
	// Count is the number of predictions.
	Count int
	// Confidence is their mean probability, Accuracy the share of right ones.
	// Both are the same for an honest network.
	Confidence, Accuracy float64
}

// Calibration tells whether the probabilities can be taken literally: of all
// predictions with 90 %, are 90 % right? It divides the predictions into bins,
// usually 10. gap is the mean difference between probability and accuracy, known
// as expected calibration error; below 0.02 is good. See Temperature for a
// remedy.
func (e *Classification) Calibration(bins int) (table []CalibrationBin, gap float64) {
	bins = max(bins, 1)
	table = make([]CalibrationBin, bins)
	for i := range table {
		table[i].Low, table[i].High = float64(i)/float64(bins), float64(i+1)/float64(bins)
	}
	n := len(e.Labels)
	for r, c := range e.Actual {
		if c < 0 {
			continue
		}
		p := float64(e.Probabilities.Data()[r*n+e.Predicted[r]])
		b := &table[min(int(p*float64(bins)), bins-1)]
		b.Count++
		b.Confidence += p
		if e.Predicted[r] == c {
			b.Accuracy++
		}
	}
	for i := range table {
		b := &table[i]
		if b.Count == 0 {
			b.Confidence, b.Accuracy = math.NaN(), math.NaN()
			continue
		}
		gap += math.Abs(b.Confidence-b.Accuracy) / float64(e.rows)
		b.Confidence, b.Accuracy = b.Confidence/float64(b.Count), b.Accuracy/float64(b.Count)
	}
	return table, gap
}

// Temperature finds the value for nn.Network.SetTemperature that makes the
// probabilities fit the data best. Use validation data, which the network was
// not trained on.
func Temperature(ctx context.Context, n *nn.Network, set data.Dataset) (float64, error) {
	out, want, err := nn.Outputs(ctx, n, set)
	if err != nil {
		return 0, err
	}
	size := max(out.Dim(-1), 1)
	if len(want.Classes)*size != out.Len() || slices.Max(want.Classes) < 0 || slices.Max(want.Classes) >= size {
		return 0, fmt.Errorf("%w: outputs %v and %d classes", ErrTargets, out, len(want.Classes))
	}
	scaled := make([]float64, out.Len())
	loss := func(log float64) float64 {
		factor := math.Exp(-log)
		for i, v := range out.Data() {
			scaled[i] = float64(v) * factor
		}
		return kernels.CrossEntropy(scaled, want.Classes, size)
	}
	// The loss has a single minimum. Search between 1/50 and 50.
	low, high := -math.Log(50), math.Log(50)
	const golden = 0.6180339887498949
	a, b := high-golden*(high-low), low+golden*(high-low)
	fa, fb := loss(a), loss(b)
	for high-low > 1e-4 {
		if fa < fb {
			high, b, fb = b, a, fa
			a = high - golden*(high-low)
			fa = loss(a)
		} else {
			low, a, fa = a, b, fb
			b = low + golden*(high-low)
			fb = loss(b)
		}
	}
	if t := math.Exp((low + high) / 2); !math.IsNaN(fa) {
		return t, nil
	}
	return 0, errors.New("evaluation: the outputs of the network are not finite")
}

// BestThreshold returns the probability from which a label should be predicted
// if mistakes have different costs, and the total cost on the samples of e.
// falseAlarm is the cost of predicting the label wrongly, miss that of
// overlooking it. For example, an overlooked defect may cost 50 times as much as
// checking a good part again.
func (e *Classification) BestThreshold(label string, falseAlarm, miss float64) (threshold, cost float64, err error) {
	c := e.class(label)
	if c < 0 {
		return 0, 0, fmt.Errorf("evaluation: no label %q", label)
	}
	if !(falseAlarm >= 0) || !(miss >= 0) || math.IsInf(falseAlarm+miss, 0) {
		return 0, 0, fmt.Errorf("evaluation: costs must not be negative, got %v and %v", falseAlarm, miss)
	}
	type row struct {
		p   float32
		yes bool
	}
	var rows []row
	for r, a := range e.Actual {
		if a >= 0 {
			rows = append(rows, row{e.Probabilities.Data()[r*len(e.Labels)+c], a == c})
			if a == c {
				cost += miss // predict nothing at first
			}
		}
	}
	slices.SortFunc(rows, func(a, b row) int {
		switch {
		case a.p > b.p:
			return -1
		case a.p < b.p:
			return 1
		}
		return 0
	})
	threshold = math.Nextafter(1, 2)
	now := cost
	for i, r := range rows {
		if r.yes {
			now -= miss
		} else {
			now += falseAlarm
		}
		if i+1 < len(rows) && rows[i+1].p == r.p || now >= cost {
			continue
		}
		// Between this row and the next one.
		below := 0.0
		if i+1 < len(rows) {
			below = float64(rows[i+1].p)
		}
		threshold, cost = (float64(r.p)+below)/2, now
	}
	return threshold, cost, nil
}

// Suspect is a sample whose label may be wrong.
type Suspect struct {
	Prediction
	// Given is the probability of the label in the data.
	Given float64
}

// Suspects returns up to n samples whose labels are probably wrong, the clearest
// first: the network is as sure of another label as it usually is for real
// samples of that label. Check them by hand. The predictions must come from
// samples that the network was not trained on; use tune.CrossPredict to get them
// for all of your data.
func (e *Classification) Suspects(n int) []Suspect {
	k := len(e.Labels)
	usual, count := make([]float64, k), make([]int, k)
	for r, c := range e.Actual {
		if c >= 0 {
			usual[c] += float64(e.Probabilities.Data()[r*k+c])
			count[c]++
		}
	}
	for c := range usual {
		usual[c] /= float64(max(count[c], 1))
	}
	var out []Suspect
	for r, c := range e.Actual {
		if c < 0 || e.Predicted[r] == c || count[e.Predicted[r]] == 0 {
			continue
		}
		if p := e.prediction(r); p.Probability >= usual[e.Predicted[r]] {
			out = append(out, Suspect{p, float64(e.Probabilities.Data()[r*k+c])})
		}
	}
	slices.SortStableFunc(out, func(a, b Suspect) int {
		switch da, db := a.Probability-a.Given, b.Probability-b.Given; {
		case da > db:
			return -1
		case da < db:
			return 1
		}
		return 0
	})
	return out[:max(min(n, len(out)), 0)]
}

// Uncertainty runs a network several times for one sample, usually 30 times,
// with a different random part of the values dropped each time. It returns the
// mean of the outputs and their deviation. A large deviation tells that the
// sample is unlike the training data. For networks with labels, the values are
// probabilities. The network needs Dropout layers.
//
// A nil rng uses a randomly seeded source. It stops with the error of ctx when ctx ends.
func Uncertainty(ctx context.Context, n *nn.Network, x *tensor.Tensor, runs int, rng *rand.Rand) (mean, deviation []float64, err error) {
	if n == nil || x == nil || !slices.Equal(x.Shape(), n.Input()) {
		return nil, nil, fmt.Errorf("evaluation: a network and a sample of its input shape are needed, got %v", x)
	}
	if runs < 2 {
		return nil, nil, fmt.Errorf("evaluation: at least 2 runs are needed, got %d", runs)
	}
	t := grad.NewTape(grad.NoGrad(), grad.ActiveDropout(rng))
	var squares []float64
	for k := range runs {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		t.Reset()
		y := n.Forward(t, t.Reshape(t.Const(x), append([]int{1}, x.Shape()...)...))
		if len(n.Labels()) > 0 {
			y = t.Softmax(t.Scale(y, 1/n.Temperature()))
		}
		if err := t.Err(); err != nil {
			return nil, nil, err
		}
		if k == 0 {
			mean, squares = make([]float64, len(y.Data())), make([]float64, len(y.Data()))
		}
		for i, v := range y.Data() {
			d := float64(v) - mean[i]
			mean[i] += d / float64(k+1)
			squares[i] += d * (float64(v) - mean[i])
		}
	}
	same := true
	for i, s := range squares {
		squares[i] = math.Sqrt(s / float64(runs-1))
		same = same && s == 0
	}
	if same {
		return nil, nil, errors.New("evaluation: all runs are the same; the network needs Dropout layers")
	}
	return mean, squares, nil
}
