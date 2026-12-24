package nn

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
)

// RateSearch is the result of FindLearningRate.
type RateSearch struct {
	// Rates and Losses belong together: the loss, smoothed over the last
	// steps, at every learning rate that was tried.
	Rates  []float64 `json:"rates"`
	Losses []float64 `json:"losses"`
	// Best is the suggested learning rate: the one at which the loss fell
	// fastest.
	Best float64 `json:"best"`
}

// FindLearningRate suggests a learning rate for Fit. It trains for the given
// number of steps, 100 are usual, while the rate grows from 1e-6 to 1, and
// stops early when the loss explodes. The network and the optimizer are the
// same afterwards as before. Epochs, Schedule and callbacks of cfg are not
// used.
func FindLearningRate(ctx context.Context, n *Network, train data.Dataset, steps int, cfg FitConfig) (*RateSearch, error) {
	if n == nil {
		return nil, errNoNetwork
	}
	if train == nil || train.Len() == 0 {
		return nil, errors.New("nn: no training data")
	}
	if steps < 10 {
		return nil, fmt.Errorf("nn: the search for a learning rate needs at least 10 steps, got %d", steps)
	}
	if err := cfg.check(); err != nil {
		return nil, err
	}
	cfg.WarmupSteps, cfg.Average, cfg.OnStep = 0, 0, nil
	cfg.defaults()
	cfg.Team = nil // a single computer is enough
	opt, ok := cfg.Optimizer.(StatefulOptimizer)
	if !ok {
		return nil, errors.New("nn: the search needs an optimizer that implements StatefulOptimizer")
	}
	state := map[string][]float32{}
	for name, v := range opt.State() {
		state[name] = append([]float32(nil), v...)
	}
	tr := &trainer{n: n, cfg: cfg, tape: grad.NewTape(grad.Training(cfg.Rand), grad.Workers(cfg.Workers), grad.On(cfg.Device))}
	weights := tr.snapshot(nil)
	defer func() {
		restore(n.params, weights)
		_ = opt.SetState(state) // it comes from State
	}()

	const first, last, smooth = 1e-6, 1.0, 0.9
	r := &RateSearch{}
	var next func() (data.Batch, error)
	stop := func() {}
	defer func() { stop() }()
	group := cfg.BatchSize * cfg.Accumulate
	left, average, lowest := 0, 0.0, math.Inf(1)
	for i := range steps {
		if left == 0 {
			stop()
			next, stop = batches(train, slices.Collect(slices.Chunk(cfg.Rand.Perm(train.Len()), cfg.BatchSize)), cfg.Prefetch)
			left = train.Len()
		}
		samples := min(group, left)
		left -= samples
		var sizes []int
		for rest := samples; rest > 0; rest -= cfg.BatchSize {
			sizes = append(sizes, min(rest, cfg.BatchSize))
		}
		rate := first * math.Pow(last/first, float64(i)/float64(steps-1))
		var s StepStats
		if err := tr.step(ctx, next, sizes, samples, rate, &s); err != nil {
			return nil, err
		}
		if s.Skipped {
			break
		}
		average = smooth*average + (1-smooth)*s.Loss
		loss := average / (1 - math.Pow(smooth, float64(i+1)))
		r.Rates, r.Losses = append(r.Rates, rate), append(r.Losses, loss)
		if lowest = min(lowest, loss); i > 5 && loss > 4*lowest {
			break
		}
	}
	if len(r.Rates) < 5 {
		return nil, errors.New("nn: the loss is not finite even for the smallest learning rates")
	}
	r.Best = r.Rates[0]
	steepest := math.Inf(1)
	for i := 2; i < len(r.Rates)-2; i++ {
		if slope := r.Losses[i+2] - r.Losses[i-2]; slope < steepest {
			steepest, r.Best = slope, r.Rates[i]
		}
	}
	return r, nil
}

// defaults fills in the values that are not set.
func (c *FitConfig) defaults() {
	if c.Epochs == 0 {
		c.Epochs = 100
	}
	if c.BatchSize == 0 {
		c.BatchSize = 32
	}
	if c.LearningRate == 0 {
		c.LearningRate = 0.001
	}
	c.Accumulate = max(c.Accumulate, 1)
	if c.Optimizer == nil {
		c.Optimizer = DefaultAdam()
	}
	if c.Loss == nil {
		c.Loss = defaultLoss
	}
	if c.Workers == 0 {
		c.Workers = runtime.GOMAXPROCS(0)
	}
	if c.Rand == nil {
		c.Rand = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
}
