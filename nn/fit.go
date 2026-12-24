package nn

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

// Schedule returns the learning rate for an epoch (starting at 0) from the
// base learning rate.
type Schedule func(epoch int, base float64) float64

// StepDecay multiplies the learning rate by factor every `every` epochs.
func StepDecay(every int, factor float64) Schedule {
	return func(epoch int, base float64) float64 {
		return base * math.Pow(factor, float64(epoch/max(every, 1)))
	}
}

// CosineDecay lowers the learning rate along a cosine curve from base to
// almost zero over the given number of epochs.
func CosineDecay(epochs int) Schedule {
	return func(epoch int, base float64) float64 {
		return base * 0.5 * (1 + math.Cos(math.Pi*float64(min(epoch, epochs))/float64(max(epochs, 1))))
	}
}

// OneCycle raises the learning rate during the first 30 % of the epochs from a
// 25th of base to base and lowers it to almost zero afterwards. It often needs
// fewer epochs than a constant rate and allows a higher base.
func OneCycle(epochs int) Schedule {
	return func(epoch int, base float64) float64 {
		peak := max(0.3*float64(epochs-1), 1)
		e := float64(min(epoch, epochs-1))
		wave := func(from, to, share float64) float64 { return to + (from-to)*0.5*(1+math.Cos(math.Pi*share)) }
		if e < peak {
			return wave(base/25, base, e/peak)
		}
		return wave(base, base/1000, (e-peak)/max(float64(epochs-1)-peak, 1))
	}
}

// FitConfig configures Fit. The zero value of every field selects its default;
// negative values are errors. The defaults are Adam with learning rate
// 0.001, mini-batches of 32 and at most 100 epochs.
type FitConfig struct {
	// Epochs is the maximum number of passes over the training data. Default 100.
	Epochs int
	// BatchSize is the mini-batch size. Default 32.
	BatchSize int
	// Optimizer defaults to DefaultAdam.
	Optimizer Optimizer
	// LearningRate is the base learning rate. Default 0.001.
	LearningRate float64
	// Schedule adjusts the learning rate per epoch. Nil keeps it constant.
	Schedule Schedule
	// RateFor returns a factor for the learning rate of a parameter, for
	// example 0.1 for the pretrained layers of a network. Nil uses 1 for all.
	RateFor func(param string) float64
	// WarmupSteps raises the learning rate from almost zero to its full value
	// over the first steps (batches). Transformers need it, a few hundred steps
	// are common; zero disables it.
	WarmupSteps int
	// WeightDecay shrinks the weights a little in every step, e.g. 1e-4, to
	// reduce overfitting. Biases are not changed.
	WeightDecay float64
	// Loss defaults to CrossEntropy for data with classes and to
	// MeanSquaredError otherwise.
	Loss Loss
	// Accumulate adds up the gradients of this many batches before every step.
	// The result is that of batches so many times larger, without their memory.
	// Default 1.
	Accumulate int
	// Average keeps a running average of the weights over the last steps and
	// uses it for validation and as the result, which is often a little better
	// than the last weights. It is the share of the old average in every step,
	// typically 0.99 to 0.999; zero disables it.
	Average float64
	// Metrics are computed on the validation data after every epoch, next to
	// the loss. Package evaluation has the common ones.
	Metrics []Metric
	// Monitor is the name of the metric that selects the best epoch and decides
	// about Patience. Empty uses the validation loss.
	Monitor string
	// Patience stops training when the validation loss, or the metric of
	// Monitor, has not improved for this many epochs. Zero disables early
	// stopping. It needs validation data.
	Patience int
	// MinDelta is the smallest change that counts as an improvement.
	MinDelta float64
	// Checkpoint saves the training after every epoch and continues from there
	// if Fit is called again with the same network, data and configuration. The
	// result is the same as without the interruption, bit for bit. A finished
	// training is not repeated, but it continues with a larger number of
	// Epochs. See persist.Checkpoint.
	Checkpoint Checkpoint
	// Rand shuffles the training data and drives dropout. Nil uses a randomly
	// seeded source.
	Rand *rand.Rand
	// KeepZeros leaves weights at zero that are exactly zero at the start, for
	// training after Network.Prune. Biases are not affected.
	KeepZeros bool
	// ClipNorm limits the L2 norm of every gradient step; zero disables it.
	ClipNorm float64
	// Workers is the number of goroutines that compute at the same time. Zero
	// uses GOMAXPROCS. The result does not depend on it.
	Workers int
	// Shards is the number of parts into which every batch is divided. The parts
	// are computed at the same time, which uses many cores best. Zero chooses it
	// by the size of the network, the same on every computer. One turns it off:
	// single operations are divided then, which needs less memory. The number
	// changes the last digits of the result and what Dropout leaves out.
	//
	// Networks with layers of your own are only divided if you set Shards. Such
	// layers must not change anything in Forward and must treat every sample
	// on its own.
	Shards int
	// Device computes on a graphics card, see the module gopher-deep/gpu. The
	// last digits of the result differ from those of the CPU, and Shards has no
	// effect. Nil uses the CPU.
	Device grad.Device
	// Team trains together with other computers, see package cluster. All must call Fit
	// with the same network, data and configuration. Every batch is divided among them, so
	// BatchSize is that of all together. In the end, all have the same weights. Those at the
	// start, the seed of Rand and the Checkpoint come from the computer that leads; the
	// others need no Checkpoint. If OnStep or OnEpoch returns false on one computer, all
	// stop together. An error on one of them ends the training everywhere.
	Team Team
	// CacheFrozen computes the frozen layers at the start of the network only
	// once per sample instead of in every epoch, which makes fine-tuning many
	// times faster. The result is the same, bit for bit. The data must return
	// the same samples every time, so do not use it with random changes from
	// data.Apply. The results are kept in memory, and a Loss of your own sees
	// them as Batch.X. See Network.Freeze.
	CacheFrozen bool
	// Prefetch is the number of batches that a second goroutine prepares while
	// the network trains, which helps with data that is read from disk. The
	// data must not share its random source with Rand. Zero disables it.
	Prefetch int
	// Progress receives one line per epoch, for example os.Stderr. A terminal
	// also shows the course of the current epoch.
	Progress io.Writer
	// OnStep is called after every step. The gradients of the step are still in
	// Network.Params. Returning false stops training after this step.
	OnStep func(StepStats) bool
	// OnEpoch is called after every epoch. Returning false stops training.
	OnEpoch func(EpochStats) bool
}

// Metric measures the quality of a network on the validation data. Package
// evaluation has the common ones.
type Metric struct {
	// Name identifies the metric, e.g. "macro f1".
	Name string
	// Higher reports whether larger values are better.
	Higher bool
	// Value computes the metric from the outputs for all samples and their
	// targets. The first dimension of out are the samples; want has no X.
	Value func(out *tensor.Tensor, want data.Batch) (float64, error)
}

// StepStats describes one step of the training.
type StepStats struct {
	// Epoch and Step count from 0. Steps is the number of steps per epoch.
	Epoch, Step, Steps int
	// Loss is the loss of the batch before the step.
	Loss float64
	// GradNorm is the L2 norm of all gradients before ClipNorm.
	GradNorm float64
	// LearningRate is the rate of this step, before RateFor.
	LearningRate float64
	// Skipped tells that the weights were not changed because Loss or GradNorm
	// is NaN or infinite.
	Skipped bool
}

// EpochStats describes one finished epoch.
type EpochStats struct {
	// Epoch counts from 0.
	Epoch int `json:"epoch"`
	// LearningRate is the rate of this epoch, after Schedule and before
	// WarmupSteps and RateFor.
	LearningRate float64 `json:"learning_rate"`
	// TrainLoss is the mean loss over the training data, measured while the
	// weights change. It is NaN if every step was skipped.
	TrainLoss float64 `json:"train_loss"`
	// ValLoss is the loss on the validation data after the epoch.
	ValLoss float64 `json:"val_loss"`
	// ValAccuracy is the share of right classes on the validation data. It is
	// zero for regression.
	ValAccuracy float64 `json:"val_accuracy"`
	// Metrics holds the values of FitConfig.Metrics by name. A metric that is
	// not defined for the data is left out.
	Metrics map[string]float64 `json:"metrics,omitempty"`
	// HasVal tells whether there was validation data.
	HasVal bool `json:"has_val"`
	// Skipped counts steps that were left out because the loss or a gradient
	// was NaN or infinite.
	Skipped int `json:"skipped,omitempty"`
	// Duration is the time for training and validation, in nanoseconds in JSON.
	Duration time.Duration `json:"duration"`
}

// StopReason tells why Fit ended.
type StopReason string

// The reasons why Fit ends.
const (
	StopEpochs   StopReason = "max epochs reached"
	StopPatience StopReason = "validation stopped improving"
	StopCallback StopReason = "stopped by a callback"
	StopDiverged StopReason = "loss diverged (NaN or infinite)"
)

// History records the course of a training run.
type History struct {
	// Epochs has one entry per epoch.
	Epochs []EpochStats `json:"epochs"`
	// BestEpoch is the epoch with the lowest validation loss or the best value
	// of FitConfig.Monitor. Without validation data, the training loss counts. With validation data, its weights are in the
	// network.
	BestEpoch int `json:"best_epoch"`
	// Stop tells why training ended.
	Stop StopReason `json:"stop"`
}

// maxSkipped is the number of consecutive unusable steps after which training
// has diverged.
const maxSkipped = 10

var errNoNetwork = errors.New("nn: the network is nil")

// check finds values that make no sense, such as a negative learning rate.
func (c FitConfig) check() error {
	for name, v := range map[string]float64{
		"Epochs": float64(c.Epochs), "BatchSize": float64(c.BatchSize), "LearningRate": c.LearningRate,
		"WarmupSteps": float64(c.WarmupSteps), "WeightDecay": c.WeightDecay, "Patience": float64(c.Patience),
		"MinDelta": c.MinDelta, "ClipNorm": c.ClipNorm, "Workers": float64(c.Workers),
		"Accumulate": float64(c.Accumulate), "Average": c.Average, "Prefetch": float64(c.Prefetch), "Shards": float64(c.Shards),
	} {
		if !(v >= 0) || !finite(v) {
			return fmt.Errorf("nn: FitConfig.%s must not be negative or infinite, got %v", name, v)
		}
	}
	if c.Average >= 1 {
		return fmt.Errorf("nn: FitConfig.Average must be below 1, got %v", c.Average)
	}
	names := map[string]bool{"": true}
	for _, m := range c.Metrics {
		if m.Value == nil || names[m.Name] {
			return fmt.Errorf("nn: metric %q needs a function and a name of its own", m.Name)
		}
		names[m.Name] = true
	}
	if !names[c.Monitor] {
		return fmt.Errorf("nn: FitConfig.Monitor %q is not one of the Metrics", c.Monitor)
	}
	return nil
}

// Fit trains the network and returns the course of the training. If val is not
// nil, the validation loss is computed after every epoch and the network keeps
// the weights of the best epoch.
//
// Fit can be cancelled through ctx. It then returns the history so far and the
// error of ctx; the network keeps its current weights. A step with a NaN or
// infinite gradient is skipped, so it never destroys the network.
//
// The same data, configuration and seeds give the same network, bit for bit,
// on the same machine and for every number of Workers.
func Fit(ctx context.Context, n *Network, train, val data.Dataset, cfg FitConfig) (*History, error) {
	h, err := prepareAndFit(ctx, n, train, val, cfg)
	if err != nil && cfg.Team != nil {
		_ = cfg.Team.Close() // do not let the others wait
	}
	return h, err
}

func prepareAndFit(ctx context.Context, n *Network, train, val data.Dataset, cfg FitConfig) (*History, error) {
	if n == nil {
		return nil, errNoNetwork
	}
	if n.fixed {
		return nil, ErrInt8
	}
	if err := cfg.check(); err != nil {
		return nil, err
	}
	if train == nil || train.Len() == 0 {
		return nil, errors.New("nn: no training data")
	}
	if val != nil && val.Len() == 0 {
		val = nil
	}
	if val == nil && (cfg.Patience > 0 || len(cfg.Metrics) > 0) {
		return nil, errors.New("nn: early stopping and metrics need validation data")
	}
	if _, ok := cfg.Optimizer.(StatefulOptimizer); cfg.Checkpoint != nil && cfg.Optimizer != nil && !ok {
		return nil, errors.New("nn: a checkpoint needs an optimizer that implements StatefulOptimizer")
	}
	cfg.defaults()
	if cfg.Team != nil {
		samples := 0
		if val != nil {
			samples = val.Len()
		}
		if err := meet(ctx, n, cfg, train.Len(), samples); err != nil {
			return nil, err
		}
	}
	if cfg.CacheFrozen {
		layers := n.frozenLayers()
		if layers == 0 {
			return nil, errors.New("nn: CacheFrozen needs frozen layers without dropout at the start of the network")
		}
		var err error
		if train, err = cacheLayers(ctx, n, layers, train, cfg.Workers); err != nil {
			return nil, err
		}
		if val != nil {
			if val, err = cacheLayers(ctx, n, layers, val, cfg.Workers); err != nil {
				return nil, err
			}
		}
		n = n.from(layers)
	}

	return fit(ctx, n, train, val, cfg)
}

// fit trains with a complete configuration.
func fit(ctx context.Context, n *Network, train, val data.Dataset, cfg FitConfig) (*History, error) {
	r := &run{stateInfo: stateInfo{History: &History{}}}
	if cfg.Checkpoint != nil || cfg.Team != nil {
		r.Seed = [2]uint64{cfg.Rand.Uint64(), cfg.Rand.Uint64()}
		r.source = rand.NewPCG(0, 0)
		cfg.Rand = rand.New(r.source)
	}
	tr := &trainer{n: n, cfg: cfg, tape: grad.NewTape(grad.Training(cfg.Rand), grad.Workers(cfg.Workers), grad.On(cfg.Device))}
	if cfg.Average > 0 {
		tr.average = tr.snapshot(nil)
	}
	if cfg.Team != nil {
		if err := r.shareStart(ctx, &tr.cfg); err != nil {
			return nil, err
		}
		cfg = tr.cfg
	}
	if cfg.Checkpoint != nil {
		if err := r.load(cfg.Checkpoint, tr); err != nil {
			return nil, err
		}
		if cfg.Team != nil && cfg.Team.Rank() > 0 {
			cfg.Checkpoint = nil // the leader saves
		}
	}
	if cfg.KeepZeros {
		tr.findZeros()
	}
	bar := newProgress(cfg)
	h := r.History
	h.Stop = StopEpochs
	for ; r.Epoch < cfg.Epochs; r.Epoch++ {
		if cfg.Patience > 0 && r.SinceBest >= cfg.Patience {
			h.Stop = StopPatience
			break
		}
		r.seed(r.Epoch)
		start := time.Now()
		stats := EpochStats{Epoch: r.Epoch, LearningRate: cfg.LearningRate}
		if cfg.Schedule != nil {
			stats.LearningRate = cfg.Schedule(r.Epoch, cfg.LearningRate)
		}
		goOn, err := tr.epoch(ctx, train, r, &stats, bar)
		if err != nil {
			return h, err
		}
		if cfg.Team != nil {
			if err := tr.align(ctx); err != nil {
				return h, err
			}
		}
		tr.swapAverage()
		if val != nil {
			if err := validate(ctx, n, val, cfg, &stats); err != nil {
				tr.swapAverage()
				return h, fmt.Errorf("nn: validation: %w", err)
			}
		}
		if cfg.Team != nil {
			if err := stats.share(ctx, cfg); err != nil {
				tr.swapAverage()
				return h, err
			}
		}
		stats.Duration = time.Since(start)
		h.Epochs = append(h.Epochs, stats)
		better, diverged := r.judge(cfg, stats)
		if better && val != nil {
			r.best = tr.snapshot(r.best)
		}
		tr.swapAverage()
		bar.epoch(stats, better)
		if diverged || tr.skipped >= maxSkipped {
			h.Stop = StopDiverged
			break
		}
		if cfg.Checkpoint != nil {
			r.Epoch++
			err := r.save(cfg.Checkpoint, tr)
			r.Epoch--
			if err != nil {
				return h, err
			}
		}
		if cfg.OnEpoch != nil && !cfg.OnEpoch(stats) {
			goOn = false
		}
		if cfg.Team != nil {
			if goOn, err = agree(ctx, cfg.Team, goOn); err != nil {
				return h, err
			}
		}
		if !goOn {
			h.Stop = StopCallback
			break
		}
	}
	if cfg.Patience > 0 && r.SinceBest >= cfg.Patience && h.Stop == StopEpochs {
		h.Stop = StopPatience
	}
	if r.best != nil {
		restore(n.params, r.best)
	} else {
		tr.swapAverage()
	}
	return h, nil
}

// validate adds the results on the validation data to stats.
func validate(ctx context.Context, n *Network, val data.Dataset, cfg FitConfig, stats *EpochStats) error {
	var all *outputs
	if len(cfg.Metrics) > 0 {
		all = &outputs{}
	}
	e, err := evaluate(ctx, n, val, cfg.Loss, cfg.BatchSize, cfg.Workers, cfg.Device, cfg.Team, all)
	if err != nil {
		return err
	}
	stats.ValLoss, stats.ValAccuracy, stats.HasVal = e.Loss, e.Accuracy, true
	if all == nil {
		return nil
	}
	out, want, err := all.tensors()
	if err != nil {
		return err
	}
	stats.Metrics = map[string]float64{}
	for _, m := range cfg.Metrics {
		v, err := m.Value(out, want)
		if err != nil {
			return fmt.Errorf("%s: %w", m.Name, err)
		}
		if finite(v) {
			stats.Metrics[m.Name] = v
		}
	}
	return nil
}

// judge compares an epoch with the best one so far.
func (r *run) judge(cfg FitConfig, stats EpochStats) (better, diverged bool) {
	value, higher := stats.TrainLoss, false
	if stats.HasVal {
		value = stats.ValLoss
	}
	if !finite(value) {
		return false, true
	}
	if cfg.Monitor != "" {
		v, ok := stats.Metrics[cfg.Monitor]
		if !ok {
			r.SinceBest++
			return false, false
		}
		value = v
		for _, m := range cfg.Metrics {
			higher = higher || m.Name == cfg.Monitor && m.Higher
		}
	}
	better = r.Best == nil || !higher && value < *r.Best-cfg.MinDelta || higher && value > *r.Best+cfg.MinDelta
	if better {
		r.Best, r.SinceBest, r.History.BestEpoch = &value, 0, stats.Epoch
	} else {
		r.SinceBest++
	}
	return better, false
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

type trainer struct {
	n       *Network
	cfg     FitConfig
	tape    *grad.Tape
	skipped int         // consecutive unusable steps
	steps   int         // steps so far, for WarmupSteps
	calls   int         // of Trainer.Step
	average [][]float32 // nil without FitConfig.Average
	zeros   [][]int32   // places that KeepZeros protects, per parameter
	sums    []float64   // see squares
	flat    []float32   // the gradients of all parameters, for the team
	stop    bool        // the team should stop after this step
}

// swapAverage exchanges the weights and their running average.
func (tr *trainer) swapAverage() {
	for i, a := range tr.average {
		for k, w := range tr.n.params[i].Value.Data() {
			tr.n.params[i].Value.Data()[k], a[k] = a[k], w
		}
	}
}

// updateAverage moves the running average towards the current weights.
func (tr *trainer) updateAverage() {
	// At the start, the average must forget the random weights quickly.
	keep := float32(min(tr.cfg.Average, float64(1+tr.steps)/float64(10+tr.steps)))
	for i, a := range tr.average {
		p := tr.n.params[i]
		if p.Buffer {
			copy(a, p.Value.Data())
			continue
		}
		for k, w := range p.Value.Data() {
			a[k] += (1 - keep) * (w - a[k])
		}
	}
}

// epoch trains on all samples once in random order. goOn is false if OnStep
// asked to stop.
func (tr *trainer) epoch(ctx context.Context, train data.Dataset, r *run, stats *EpochStats, bar *progress) (goOn bool, err error) {
	order := tr.cfg.Rand.Perm(train.Len())
	group := tr.cfg.BatchSize * tr.cfg.Accumulate
	steps := (len(order) + group - 1) / group
	var chunks [][]int            // the samples of every batch
	sizes := make([][]int, steps) // of the batches of every step
	for step := range steps {
		mine := order[step*group : min((step+1)*group, len(order))]
		if tr.cfg.Team != nil {
			lo, hi := tr.cfg.Team.Part(len(mine))
			mine = mine[lo:hi]
		}
		for chunk := range slices.Chunk(mine, tr.cfg.BatchSize) {
			chunks = append(chunks, chunk)
			sizes[step] = append(sizes[step], len(chunk))
		}
	}
	if tr.cfg.Team != nil {
		r.source.Seed(r.Seed[0]+uint64(tr.cfg.Team.Rank()), ^r.Seed[1]-uint64(stats.Epoch)) // dropout differs
	}
	next, stop := batches(train, chunks, tr.cfg.Prefetch)
	defer stop()
	var total float64
	seen := 0
	goOn = true
	for step := 0; step < steps && tr.skipped < maxSkipped && goOn; step++ {
		samples := min(group, len(order)-step*group)
		s := StepStats{Epoch: stats.Epoch, Step: step, Steps: steps}
		if err := tr.step(ctx, next, sizes[step], samples, stats.LearningRate, &s); err != nil {
			return false, err
		}
		if tr.cfg.Team != nil {
			goOn = !tr.stop
		}
		if s.Skipped {
			tr.skipped++
			stats.Skipped++
		} else {
			tr.skipped = 0
			total += s.Loss * float64(samples)
			seen += samples
			if tr.average != nil {
				tr.updateAverage()
			}
		}
		bar.step(s, total/float64(seen))
		if tr.cfg.OnStep != nil {
			on := tr.cfg.OnStep(s)
			if tr.cfg.Team == nil {
				goOn = on
			} else {
				tr.stop = tr.stop || !on // the others learn it with the next step
			}
		}
	}
	goOn = goOn && !tr.stop
	stats.TrainLoss = total / float64(seen) // NaN if every step was skipped
	return goOn, nil
}

// batches returns a function that returns the batches with the given samples, and
// one that ends the preparation.
func batches(set data.Dataset, chunks [][]int, prefetch int) (next func() (data.Batch, error), stop func()) {
	at := 0
	load := func() (data.Batch, error) {
		b, err := set.Batch(chunks[at])
		at++
		if err == nil && b.X == nil {
			err = errors.New("nn: the data set returned a batch without X")
		}
		return b, err
	}
	if prefetch == 0 {
		return load, func() {}
	}
	type result struct {
		b   data.Batch
		err error
	}
	ready, done, ended := make(chan result, prefetch), make(chan struct{}), make(chan struct{})
	go func() {
		defer close(ended)
		for at < len(chunks) {
			b, err := load()
			select {
			case ready <- result{b, err}:
			case <-done:
				return
			}
			if err != nil {
				return
			}
		}
	}()
	return func() (data.Batch, error) { r := <-ready; return r.b, r.err }, func() { close(done); <-ended }
}

// step trains on the next batches, which have the given sizes. samples is the number of samples in all batches of the
// step, including those of the team. It is skipped if the loss or a gradient is not finite.
func (tr *trainer) step(ctx context.Context, next func() (data.Batch, error), sizes []int, samples int, lr float64, s *StepStats) error {
	params := tr.n.params
	for _, p := range params {
		p.ZeroGrad()
	}
	t := tr.tape
	for _, n := range sizes {
		if err := ctx.Err(); err != nil {
			return err
		}
		b, err := next()
		if err != nil {
			return err
		}
		if err := tr.n.checkBatch(b.X); err != nil {
			return err
		}
		t.Reset()
		parts := tr.cfg.Shards
		if parts == 0 {
			parts = tr.n.parts(n, true)
		}
		l := tr.cfg.Loss(t, tr.n.forward(t, t.Const(b.X), parts), b)
		if n != samples {
			l = t.Scale(l, float64(n)/float64(samples))
		}
		if err := t.Backward(l); err != nil {
			return err
		}
		s.Loss += l.Item()
	}
	if tr.cfg.Team != nil {
		if err := tr.reduce(ctx, s); err != nil {
			return err
		}
	}
	tr.apply(lr, s)
	return nil
}

// apply changes the weights along the gradients, unless something is not finite.
func (tr *trainer) apply(lr float64, s *StepStats) {
	var norm float64
	for _, p := range tr.n.params {
		if p.Grad != nil {
			norm += tr.squares(p.Grad.Data())
		}
	}
	norm = math.Sqrt(norm)
	s.GradNorm, s.LearningRate = norm, lr
	if !finite(s.Loss) || !finite(norm) {
		s.Skipped = true
		return
	}
	if tr.steps++; tr.steps < tr.cfg.WarmupSteps {
		lr *= float64(tr.steps) / float64(tr.cfg.WarmupSteps)
		s.LearningRate = lr
	}
	tr.update(lr, norm)
}

// squares returns the sum of the squares. It adds up blocks of a fixed size, so
// that the result does not depend on the number of goroutines.
func (tr *trainer) squares(x []float32) (sum float64) {
	const block = 1 << 14
	tr.sums = append(tr.sums[:0], make([]float64, (len(x)+block-1)/block)...)
	kernels.Workers(tr.cfg.Workers).Do(len(tr.sums), block, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			var s float64
			for _, v := range x[i*block : min((i+1)*block, len(x))] {
				s += float64(v) * float64(v)
			}
			tr.sums[i] = s
		}
	})
	for _, s := range tr.sums {
		sum += s
	}
	return sum
}

// update changes the weights by one step along the gradients.
func (tr *trainer) update(lr, norm float64) {
	params, run := tr.n.params, kernels.Workers(tr.cfg.Workers)
	if o, ok := tr.cfg.Optimizer.(interface{ use(kernels.Workers) }); ok {
		o.use(run)
	}
	if o, ok := tr.cfg.Optimizer.(*muon); ok {
		o.learn(params, tr.n.tables)
	}
	if c := tr.cfg.ClipNorm; c > 0 && norm > c {
		for _, p := range params {
			if p.Grad != nil {
				g := p.Grad.Data()
				for i := range g {
					g[i] *= float32(c / norm)
				}
			}
		}
	}
	for i, p := range params {
		if p.Buffer || p.Frozen || p.Grad == nil {
			continue
		}
		w, lr := p.Value.Data(), lr
		if tr.cfg.RateFor != nil {
			lr *= tr.cfg.RateFor(p.Name)
		}
		if tr.cfg.WeightDecay > 0 && p.Value.Dims() > 1 {
			keep := float32(1 - lr*tr.cfg.WeightDecay)
			run.Do(len(w), 1, func(lo, hi int) {
				for k := lo; k < hi; k++ {
					w[k] *= keep
				}
			})
		}
		tr.cfg.Optimizer.Step(i, w, p.Grad.Data(), lr)
		if tr.zeros != nil {
			for _, k := range tr.zeros[i] {
				w[k] = 0
			}
		}
	}
}

// findZeros remembers which weights are zero.
func (tr *trainer) findZeros() {
	tr.zeros = make([][]int32, len(tr.n.params))
	for i, p := range tr.n.params {
		if p.Buffer || p.Value.Dims() < 2 {
			continue
		}
		for k, w := range p.Value.Data() {
			if w == 0 {
				tr.zeros[i] = append(tr.zeros[i], int32(k))
			}
		}
	}
}

// snapshot copies all parameters, reusing the memory of dst.
func (tr *trainer) snapshot(dst [][]float32) [][]float32 {
	params := tr.n.params
	if dst == nil {
		dst = make([][]float32, len(params))
	}
	for i, p := range params {
		dst[i] = append(dst[i][:0], p.Value.Data()...)
	}
	return dst
}

// Evaluation is the result of Evaluate.
type Evaluation struct {
	// Samples is the size of the data set.
	Samples int `json:"samples"`
	// Loss is the mean loss per sample.
	Loss float64 `json:"loss"`
	// Accuracy is the share of right classes. It is zero for regression.
	Accuracy float64 `json:"accuracy"`
}

// Evaluate computes the loss and, for classification, the accuracy on a data
// set, for example on test data that was not used for training.
func Evaluate(ctx context.Context, n *Network, set data.Dataset) (Evaluation, error) {
	if n == nil {
		return Evaluation{}, errNoNetwork
	}
	if set == nil || set.Len() == 0 {
		return Evaluation{}, errors.New("nn: no data to evaluate")
	}
	return evaluate(ctx, n, set, defaultLoss, 64, runtime.GOMAXPROCS(0), nil, nil, nil)
}

// Outputs runs the network on a data set and returns the raw outputs for all
// samples together with their targets. The first dimension of out are the
// samples; want has no X. Package evaluation computes metrics from them.
func Outputs(ctx context.Context, n *Network, set data.Dataset) (out *tensor.Tensor, want data.Batch, err error) {
	if n == nil {
		return nil, want, errNoNetwork
	}
	if set == nil || set.Len() == 0 {
		return nil, want, errors.New("nn: no data to evaluate")
	}
	all := &outputs{}
	if _, err := evaluate(ctx, n, set, nil, 64, runtime.GOMAXPROCS(0), nil, nil, all); err != nil {
		return nil, want, err
	}
	return all.tensors()
}

// outputs collects the results of a network and the targets.
type outputs struct {
	out, y           []float32
	outShape, yShape []int
	classes          []int
	samples          int
}

func (o *outputs) add(out *grad.Var, b data.Batch) {
	o.out, o.outShape = append(o.out, out.Data()...), out.Shape()
	o.targets(out.Dim(0), b)
}

// skip leaves zeros for outputs that another computer adds.
func (o *outputs) skip(shape []int, b data.Batch) {
	values := 1
	for _, n := range shape {
		values *= n
	}
	o.out, o.outShape = append(o.out, make([]float32, values)...), shape
	o.targets(shape[0], b)
}

func (o *outputs) targets(samples int, b data.Batch) {
	o.samples += samples
	o.classes = append(o.classes, b.Classes...)
	if b.Y != nil {
		o.y, o.yShape = append(o.y, b.Y.Data()...), b.Y.Shape()
	}
}

func (o *outputs) tensors() (out *tensor.Tensor, want data.Batch, err error) {
	want.Classes = o.classes
	if o.y != nil {
		o.yShape[0] = o.samples
		if want.Y, err = tensor.FromSlice(o.y, o.yShape...); err != nil {
			return nil, want, err
		}
	}
	o.outShape[0] = o.samples
	out, err = tensor.FromSlice(o.out, o.outShape...)
	return out, want, err
}

func evaluate(ctx context.Context, n *Network, set data.Dataset, loss Loss, batchSize, workers int, device grad.Device, team Team, all *outputs) (Evaluation, error) {
	e := Evaluation{Samples: set.Len()}
	t := grad.NewTape(grad.NoGrad(), grad.Workers(workers), grad.On(device), grad.KeepParams())
	right, classes := 0, 0
	indices := make([]int, 0, batchSize)
	first, last := 0, (set.Len()+batchSize-1)/batchSize
	if team != nil {
		first, last = team.Part(last)
	}
	for start := 0; start < set.Len(); start += batchSize {
		mine := start/batchSize >= first && start/batchSize < last
		if !mine && all == nil {
			continue
		}
		if err := ctx.Err(); err != nil {
			return e, err
		}
		indices = indices[:0]
		for i := start; i < min(start+batchSize, set.Len()); i++ {
			indices = append(indices, i)
		}
		b, err := set.Batch(indices)
		if err != nil {
			return e, err
		}
		if err := n.checkBatch(b.X); err != nil {
			return e, err
		}
		t.Reset()
		if !mine {
			all.skip(append([]int{len(indices)}, n.output...), b)
			continue
		}
		out := n.forward(t, t.Const(b.X), n.parts(len(indices), false))
		if loss != nil {
			e.Loss += loss(t, out, b).Item() * float64(len(indices))
		}
		values := out.Data()
		if err := t.Err(); err != nil {
			return e, err
		}
		if all != nil {
			all.add(out, b)
		}
		width := out.Dim(-1)
		for i, c := range b.Classes {
			if c >= 0 && (i+1)*width <= len(values) {
				classes++
				if ArgMax(values[i*width:(i+1)*width]) == c {
					right++
				}
			}
		}
	}
	if team != nil {
		if err := addUp(ctx, team, &e.Loss, &right, &classes, all); err != nil {
			return e, err
		}
	}
	e.Loss /= float64(e.Samples)
	if classes > 0 {
		e.Accuracy = float64(right) / float64(classes)
	}
	return e, nil
}
