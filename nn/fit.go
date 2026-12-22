package nn

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
)

// Loss compares the outputs of a network with the targets of a batch and
// returns a single value on the tape.
type Loss func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var

// CrossEntropy is the loss for classification. It needs Batch.Classes.
func CrossEntropy(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	return t.CrossEntropy(out, b.Classes)
}

// MeanSquaredError is the loss for regression. It needs Batch.Y with as many
// values as the network returns.
func MeanSquaredError(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	return t.MSE(out, t.Reshape(t.Const(b.Y), out.Shape()...))
}

// defaultLoss chooses the loss from the targets of the batch.
func defaultLoss(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	if b.Classes != nil {
		return CrossEntropy(t, out, b)
	}
	return MeanSquaredError(t, out, b)
}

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
	// Patience stops training when the validation loss has not improved for
	// this many epochs. Zero disables early stopping. It needs validation data.
	Patience int
	// MinDelta is the smallest decrease of the validation loss that counts as
	// an improvement.
	MinDelta float64
	// Rand shuffles the training data and drives dropout. Nil uses a randomly
	// seeded source.
	Rand *rand.Rand
	// ClipNorm limits the L2 norm of every gradient step; zero disables it.
	ClipNorm float64
	// Workers is the number of goroutines for training. Zero uses GOMAXPROCS,
	// one trains on the calling goroutine only. The result does not depend on
	// it.
	Workers int
	// CacheFrozen computes the frozen layers at the start of the network only
	// once per sample instead of in every epoch, which makes fine-tuning many
	// times faster. The result is the same, bit for bit. The data must return
	// the same samples every time, so do not use it with random changes from
	// data.Apply. The results are kept in memory, and a Loss of your own sees
	// them as Batch.X. See Network.Freeze.
	CacheFrozen bool
	// OnEpoch is called after every epoch. Returning false stops training.
	OnEpoch func(EpochStats) bool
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
	StopPatience StopReason = "validation loss stopped improving"
	StopCallback StopReason = "stopped by OnEpoch"
	StopDiverged StopReason = "loss diverged (NaN or infinite)"
)

// History records the course of a training run.
type History struct {
	// Epochs has one entry per epoch.
	Epochs []EpochStats `json:"epochs"`
	// BestEpoch is the epoch with the lowest validation loss, or training loss
	// without validation data. With validation data, its weights are in the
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
	} {
		if !(v >= 0) || !finite(v) {
			return fmt.Errorf("nn: FitConfig.%s must not be negative or infinite, got %v", name, v)
		}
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
	if n == nil {
		return nil, errNoNetwork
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
	if cfg.Patience > 0 && val == nil {
		return nil, errors.New("nn: early stopping needs validation data")
	}
	if cfg.Epochs == 0 {
		cfg.Epochs = 100
	}
	if cfg.BatchSize == 0 {
		cfg.BatchSize = 32
	}
	if cfg.LearningRate == 0 {
		cfg.LearningRate = 0.001
	}
	if cfg.Optimizer == nil {
		cfg.Optimizer = DefaultAdam()
	}
	if cfg.Loss == nil {
		cfg.Loss = defaultLoss
	}
	if cfg.Workers == 0 {
		cfg.Workers = runtime.GOMAXPROCS(0)
	}
	if cfg.Rand == nil {
		cfg.Rand = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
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

	tr := &trainer{n: n, cfg: cfg, tape: grad.NewTape(grad.Training(cfg.Rand), grad.Workers(cfg.Workers))}
	h := &History{Stop: StopEpochs}
	best, sinceBest := math.Inf(1), 0
	var bestWeights [][]float32
	restore := func() {
		for i, w := range bestWeights {
			copy(n.params[i].Value.Data(), w)
		}
	}
	for epoch := range cfg.Epochs {
		start := time.Now()
		stats := EpochStats{Epoch: epoch, LearningRate: cfg.LearningRate}
		if cfg.Schedule != nil {
			stats.LearningRate = cfg.Schedule(epoch, cfg.LearningRate)
		}
		if err := tr.epoch(ctx, train, &stats); err != nil {
			return h, err
		}
		monitored := stats.TrainLoss
		if val != nil {
			e, err := evaluate(ctx, n, val, cfg.Loss, cfg.BatchSize, cfg.Workers)
			if err != nil {
				return h, fmt.Errorf("nn: validation: %w", err)
			}
			stats.ValLoss, stats.ValAccuracy, stats.HasVal = e.Loss, e.Accuracy, true
			monitored = e.Loss
		}
		stats.Duration = time.Since(start)
		h.Epochs = append(h.Epochs, stats)

		if tr.skipped >= maxSkipped || !finite(monitored) {
			h.Stop = StopDiverged
			break
		}
		if monitored < best-cfg.MinDelta {
			best, h.BestEpoch, sinceBest = monitored, epoch, 0
			if val != nil {
				bestWeights = tr.snapshot(bestWeights)
			}
		} else {
			sinceBest++
		}
		if cfg.OnEpoch != nil && !cfg.OnEpoch(stats) {
			h.Stop = StopCallback
			break
		}
		if cfg.Patience > 0 && sinceBest >= cfg.Patience {
			h.Stop = StopPatience
			break
		}
	}
	restore()
	return h, nil
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

type trainer struct {
	n       *Network
	cfg     FitConfig
	tape    *grad.Tape
	skipped int // consecutive unusable steps
	steps   int // steps so far, for WarmupSteps
}

// epoch trains on all samples once in random order.
func (tr *trainer) epoch(ctx context.Context, train data.Dataset, stats *EpochStats) error {
	order := tr.cfg.Rand.Perm(train.Len())
	var total float64
	seen := 0
	for start := 0; start < len(order) && tr.skipped < maxSkipped; start += tr.cfg.BatchSize {
		if err := ctx.Err(); err != nil {
			return err
		}
		indices := order[start:min(start+tr.cfg.BatchSize, len(order))]
		b, err := train.Batch(indices)
		if err != nil {
			return err
		}
		loss, ok, err := tr.step(b, stats.LearningRate)
		if err != nil {
			return err
		}
		if !ok {
			tr.skipped++
			stats.Skipped++
			continue
		}
		tr.skipped = 0
		total += loss * float64(len(indices))
		seen += len(indices)
	}
	stats.TrainLoss = total / float64(seen) // NaN if every step was skipped
	return nil
}

// step trains on one batch. ok is false if the step was skipped because the
// loss or a gradient is not finite.
func (tr *trainer) step(b data.Batch, lr float64) (loss float64, ok bool, err error) {
	if err := tr.n.checkBatch(b.X); err != nil {
		return 0, false, err
	}
	params := tr.n.params
	for _, p := range params {
		p.ZeroGrad()
	}
	t := tr.tape
	t.Reset()
	l := tr.cfg.Loss(t, tr.n.Forward(t, t.Const(b.X)), b)
	if err := t.Backward(l); err != nil {
		return 0, false, err
	}
	var norm float64
	for _, p := range params {
		if p.Grad != nil {
			for _, g := range p.Grad.Data() {
				norm += float64(g) * float64(g)
			}
		}
	}
	norm = math.Sqrt(norm)
	loss = l.Item()
	if !finite(loss) || !finite(norm) {
		return loss, false, nil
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
	if tr.steps++; tr.steps < tr.cfg.WarmupSteps {
		lr *= float64(tr.steps) / float64(tr.cfg.WarmupSteps)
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
			for k := range w {
				w[k] *= keep
			}
		}
		tr.cfg.Optimizer.Step(i, w, p.Grad.Data(), lr)
	}
	return loss, true, nil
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
	return evaluate(ctx, n, set, defaultLoss, 64, runtime.GOMAXPROCS(0))
}

func evaluate(ctx context.Context, n *Network, set data.Dataset, loss Loss, batchSize, workers int) (Evaluation, error) {
	e := Evaluation{Samples: set.Len()}
	t := grad.NewTape(grad.NoGrad(), grad.Workers(workers))
	right, classes := 0, 0
	indices := make([]int, 0, batchSize)
	for start := 0; start < set.Len(); start += batchSize {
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
		out := n.Forward(t, t.Const(b.X))
		l := loss(t, out, b)
		if err := t.Err(); err != nil {
			return e, err
		}
		e.Loss += l.Item() * float64(len(indices))
		width := out.Dim(-1)
		for i, c := range b.Classes {
			if c >= 0 && (i+1)*width <= len(out.Data()) {
				classes++
				if ArgMax(out.Data()[i*width:(i+1)*width]) == c {
					right++
				}
			}
		}
	}
	e.Loss /= float64(e.Samples)
	if classes > 0 {
		e.Accuracy = float64(right) / float64(classes)
	}
	return e, nil
}
