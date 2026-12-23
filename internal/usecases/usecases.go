// Package usecases trains networks on the data sets of gopher-deep-data and
// compares them with simple methods.
package usecases

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"path/filepath"
	"runtime"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Case is one use case. Its data is in the folder of the same name.
type Case struct {
	Name   string
	Metric string
	// Lower is true if lower scores are better, as for errors.
	Lower bool
	// Want is the score that the test demands. It leaves some room for the
	// rounding of other processors.
	Want float64
	// Slow is true if the training takes more than a few minutes. It only runs
	// if it is asked for.
	Slow bool
	run  func(ctx context.Context, dir string) (Result, error)
}

// Result is the outcome of a use case on the test data.
type Result struct {
	Score    float64
	Baseline float64 // score of the best simple method
	Simple   string  // the name of that method
	Samples  int     // for training
	Params   int
	Epochs   int
	Train    time.Duration
	Predict  time.Duration // for one sample on one core
	Note     string
}

// ErrNoData is returned if the data has to be downloaded first.
var ErrNoData = errors.New("the data is not there, see the README of the folder")

// All lists the use cases.
func All() []Case {
	return []Case{
		{Name: "images/digits", Metric: "accuracy", Want: 0.99, run: digits},
		{Name: "images/few-photos", Metric: "accuracy", Want: 0.9, run: fewPhotos},
		{Name: "images/cifar10", Metric: "accuracy", Want: 0.89, Slow: true, run: cifar},
		{Name: "sequences/bike-demand", Metric: "mean absolute error in bikes", Lower: true, Want: 42, run: bikeDemand},
		{Name: "sensors/machine-faults", Metric: "accuracy", Want: 0.82, run: machineFaults},
		{Name: "sensors/machine-faults/unusual", Metric: "area under the ROC curve, trained without faults", Want: 0.79, run: func(ctx context.Context, dir string) (Result, error) {
			return unusual(ctx, filepath.Dir(dir))
		}},
		{Name: "sensors/activity", Metric: "accuracy", Want: 0.9, run: activity},
		{Name: "text/reviews", Metric: "accuracy", Want: 0.8, run: reviews},
		{Name: "text/fairy-tales", Metric: "accuracy of the next character", Want: 0.55, run: fairyTales},
	}
}

// Run trains and tests the use case with the data below root.
func (c Case) Run(ctx context.Context, root string) (Result, error) {
	r, err := c.run(ctx, root+"/"+c.Name)
	if errors.Is(err, fs.ErrNotExist) {
		return r, fmt.Errorf("%s: %w: %w", c.Name, ErrNoData, err)
	}
	if err != nil {
		return r, fmt.Errorf("%s: %w", c.Name, err)
	}
	return r, nil
}

// train fits a network and measures the time for training and predictions.
func train(ctx context.Context, layers []nn.Layer, input []int, set data.Dataset, cfg nn.FitConfig) (*nn.Network, Result, error) {
	n, err := nn.New(nn.Config{Input: input, Layers: layers, Rand: random(1)})
	if err != nil {
		return nil, Result{}, err
	}
	r, err := fit(ctx, n, set, cfg)
	return n, r, err
}

func fit(ctx context.Context, n *nn.Network, set data.Dataset, cfg nn.FitConfig) (Result, error) {
	cfg.Rand = random(2)
	start := time.Now()
	h, err := nn.Fit(ctx, n, set, nil, cfg)
	if err != nil {
		return Result{}, err
	}
	r := Result{Samples: set.Len(), Params: n.NumParams(), Epochs: len(h.Epochs), Train: time.Since(start)}
	r.Predict, err = latency(n, set)
	return r, err
}

// latency returns the time of the median prediction of single samples.
func latency(n *nn.Network, set data.Dataset) (time.Duration, error) {
	b, err := set.Batch([]int{0})
	if err != nil {
		return 0, err
	}
	x, err := b.X.Row(0)
	if err != nil {
		return 0, err
	}
	p := n.NewPredictor()
	runtime.GC()
	best := time.Duration(math.MaxInt64)
	for range 20 { // the fastest of several rounds is the least disturbed one
		const rounds = 5
		start := time.Now()
		for range rounds {
			if _, err := p.Predict(x); err != nil {
				return 0, err
			}
		}
		best = min(best, time.Since(start)/rounds)
	}
	return best, nil
}

func accuracy(ctx context.Context, n *nn.Network, test data.Dataset) (float64, error) {
	e, err := nn.Evaluate(ctx, n, test)
	return e.Accuracy, err
}

// scale brings every column of x [..., columns] to mean 0 and deviation 1,
// with the values of the first rows only.
func scale(x *tensor.Tensor, rows int) {
	c := x.Dim(-1)
	v := x.Data()
	for j := range c {
		var s, q float64
		for i := range rows {
			s += float64(v[i*c+j])
		}
		mean := s / float64(rows)
		for i := range rows {
			d := float64(v[i*c+j]) - mean
			q += d * d
		}
		deviation := max(math.Sqrt(q/float64(rows)), 1e-6)
		for i := j; i < len(v); i += c {
			v[i] = float32((float64(v[i]) - mean) / deviation)
		}
	}
}

// majority returns the accuracy of always choosing the most frequent class.
func majority(train, test []int) float64 {
	count := map[int]int{}
	best := 0
	for _, c := range train {
		if count[c]++; count[c] > count[best] {
			best = c
		}
	}
	right := 0
	for _, c := range test {
		if c == best {
			right++
		}
	}
	return float64(right) / float64(len(test))
}
