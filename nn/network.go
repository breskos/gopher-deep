// Package nn builds, trains and runs neural networks.
//
// Describe a network as a list of layers, train it with Fit and use Classify,
// Scores or Predict:
//
//	net, err := nn.New(nn.Config{
//		Input:  []int{4},
//		Layers: []nn.Layer{nn.Dense(16), nn.ReLU(), nn.Dense(2)},
//		Labels: []string{"ok", "faulty"},
//	})
//	history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{})
//	label, err := net.Classify(x)
//
// The last layer returns raw values. For classification it needs one output
// per class and no Softmax: the loss and Scores take care of that.
//
// Predictions are safe for concurrent use as long as no training happens at
// the same time.
package nn

import (
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"
	"text/tabwriter"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

var (
	// ErrShape is returned when an input does not have the shape the network
	// expects. It matches tensor.ErrShape with errors.Is.
	ErrShape error = shapeError("nn: input shape mismatch")
	// ErrNoLabels is returned by Classify and Scores on a network without
	// labels.
	ErrNoLabels = errors.New("nn: network has no labels")
)

// Config describes a new network.
type Config struct {
	// Input is the shape of one sample, for example []int{4} for four values.
	Input []int
	// Layers run one after another.
	Layers []Layer
	// Labels names the classes in the order of the outputs, every name once. It
	// is needed for Classify and Scores.
	Labels []string
	// Rand is the source of the start values. Nil uses a randomly seeded
	// source.
	Rand *rand.Rand
}

// Network is a neural network. Create it with New.
type Network struct {
	input, output []int
	batchOfOne    []int // [1, input...]
	labels        []string
	body          *sequential
	params        []*grad.Param
	dense         []namedDense
	convs         []*conv
	joins         []pairing
	tables        map[*grad.Param]bool
	fixed         bool      // made by Optimize with Int8, cannot be trained
	pool          sync.Pool // *Predictor
	temperature   float64   // 0 stands for 1
	costOnce      sync.Once
	cost          int64 // multiply-adds per sample, 0 for networks with custom layers
}

// New builds a network. It works out the input shape of every layer and
// returns an error that names the layer if something does not fit.
func New(cfg Config) (*Network, error) {
	if _, err := tensor.Size(cfg.Input); err != nil || len(cfg.Input) == 0 {
		return nil, fmt.Errorf("nn: invalid input shape %v", cfg.Input)
	}
	rng := cfg.Rand
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	n, err := build(cfg, &Builder{rng: rng})
	if err != nil {
		return nil, err
	}
	// A trial run finds custom layers whose Forward does not match Build.
	x, err := tensor.New(cfg.Input...)
	if err != nil {
		return nil, fmt.Errorf("nn: %w", err)
	}
	y, err := n.NewPredictor().Predict(x)
	if err != nil {
		return nil, fmt.Errorf("nn: trial run: %w", err)
	}
	if size, _ := tensor.Size(n.output); len(y) != size {
		return nil, fmt.Errorf("nn: trial run: got %d values, the layers announced %v", len(y), n.output)
	}
	return n, nil
}

func build(cfg Config, b *Builder) (*Network, error) {
	body := &sequential{layers: slices.Clone(cfg.Layers)}
	out, err := b.build(body, cfg.Input)
	if err != nil {
		return nil, fmt.Errorf("nn: %w", err)
	}
	// A sequence model has one row of class scores per step.
	if n := len(cfg.Labels); n > 0 && out[len(out)-1] != n {
		return nil, fmt.Errorf("nn: %d labels, but the last layer returns %v", n, out)
	}
	labels := slices.Clone(cfg.Labels)
	slices.Sort(labels)
	if n := len(slices.Compact(labels)); n != len(cfg.Labels) {
		return nil, errors.New("nn: every label must be unique")
	}
	return &Network{
		input: slices.Clone(cfg.Input), output: out,
		batchOfOne: append([]int{1}, cfg.Input...),
		labels:     slices.Clone(cfg.Labels), body: body, params: b.params, dense: b.dense, convs: b.convs, joins: b.joins,
		tables: b.tables,
	}, nil
}

// Input returns the shape of one sample.
func (n *Network) Input() []int { return slices.Clone(n.input) }

// Output returns the shape of the result for one sample.
func (n *Network) Output() []int { return slices.Clone(n.output) }

// Labels returns the class names.
func (n *Network) Labels() []string { return slices.Clone(n.labels) }

// Temperature returns the value of SetTemperature, 1 by default.
func (n *Network) Temperature() float64 {
	if n.temperature == 0 {
		return 1
	}
	return n.temperature
}

// SetTemperature divides the outputs by t before Scores turns them into
// probabilities. Networks are often too sure; a value above 1 makes them more
// modest without changing the order of the labels. evaluation.Temperature finds
// the right one. It is saved with the network and does not change Predict. Do
// not call it while predictions run.
func (n *Network) SetTemperature(t float64) error {
	if !(t > 0) || !finite(t) {
		return fmt.Errorf("nn: the temperature must be positive, got %v", t)
	}
	n.temperature = t
	if t == 1 {
		n.temperature = 0
	}
	return nil
}

// Params returns all parameters. Their names, such as "0.weight", are unique
// within the network.
func (n *Network) Params() []*grad.Param { return slices.Clone(n.params) }

// NumParams returns the number of trained values, including frozen ones.
func (n *Network) NumParams() int { return count(n.params) }

// Forward runs the network on a tape, for training loops of your own. The
// first dimension of x are the samples.
func (n *Network) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return n.body.Forward(t, x) }

// WriteSummary writes a table with the output shape and the number of trained
// values of every layer.
func (n *Network) WriteSummary(w io.Writer) error {
	// The table is written by Flush, which returns the errors.
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	_, _ = fmt.Fprintf(tw, "layer\toutput\tparameters\n")
	_, _ = fmt.Fprintf(tw, "input\t%v\t\n", n.input)
	for i, l := range n.body.layers {
		_, _ = fmt.Fprintf(tw, "%d %s\t%v\t%d\n", i, layerName(l), n.body.shapes[i], n.body.counts[i])
	}
	_, _ = fmt.Fprintf(tw, "total\t\t%d\n", n.NumParams())
	return tw.Flush()
}

// Predict returns the raw outputs for one sample. It is safe for concurrent
// use.
func (n *Network) Predict(x *tensor.Tensor) ([]float32, error) {
	p := n.predictor()
	defer n.pool.Put(p)
	y, err := p.Predict(x)
	return slices.Clone(y), err
}

// Classify returns the label with the highest output for one sample. It is
// safe for concurrent use.
func (n *Network) Classify(x *tensor.Tensor) (string, error) {
	p := n.predictor()
	defer n.pool.Put(p)
	return p.Classify(x)
}

// Scores returns the probability of every label for one sample. It is safe for
// concurrent use.
func (n *Network) Scores(x *tensor.Tensor) (map[string]float32, error) {
	p := n.predictor()
	defer n.pool.Put(p)
	return p.Scores(x)
}

// classifies returns an error unless the network assigns one label per sample.
func (n *Network) classifies() error {
	if len(n.labels) == 0 {
		return ErrNoLabels
	}
	if size, _ := tensor.Size(n.output); size != len(n.labels) {
		return fmt.Errorf("nn: the network returns %v, not one label per sample; use Predict", n.output)
	}
	return nil
}

// PredictBatch returns the raw outputs for several samples. The first
// dimension of x and of the result are the samples. Large batches are divided
// among all cores.
func (n *Network) PredictBatch(x *tensor.Tensor) (*tensor.Tensor, error) {
	if err := n.checkBatch(x); err != nil {
		return nil, err
	}
	workers := runtime.GOMAXPROCS(0)
	if workers > 1 && n.parts(x.Dim(0), false) > 1 {
		return n.predictPortions(x, workers)
	}
	t := grad.NewTape(grad.NoGrad(), grad.Workers(workers))
	y := n.Forward(t, t.Const(x))
	if err := t.Err(); err != nil {
		return nil, err
	}
	return tensor.FromSlice(y.Data(), y.Shape()...)
}

// predictPortions divides a batch into small portions. Every goroutine takes one after
// another and reuses its memory, so large batches need little of it.
func (n *Network) predictPortions(x *tensor.Tensor, workers int) (*tensor.Tensor, error) {
	samples := x.Dim(0)
	size, _ := tensor.Size(n.output)
	out, err := tensor.New(append([]int{samples}, n.output...)...)
	if err != nil {
		return nil, err
	}
	portion := int(max(1, (partWork+n.cost-1)/n.cost))
	count, in := (samples+portion-1)/portion, x.Len()/samples
	workers = min(workers, count)
	errs := make([]error, workers)
	kernels.Workers(workers).Each(count, func(worker, i int) {
		if errs[worker] != nil {
			return
		}
		from, to := i*portion, min((i+1)*portion, samples)
		p := n.predictor()
		defer n.pool.Put(p)
		some, err := tensor.FromSlice(x.Data()[from*in:to*in], append([]int{to - from}, n.input...)...)
		if err != nil {
			errs[worker] = err
			return
		}
		p.tape.Reset()
		y := n.Forward(p.tape, p.tape.Const(some))
		if errs[worker] = p.tape.Err(); errs[worker] == nil {
			copy(out.Data()[from*size:to*size], y.Data())
		}
	})
	return out, errors.Join(errs...)
}

func (n *Network) checkBatch(x *tensor.Tensor) error {
	if x == nil || x.Dims() != len(n.input)+1 || !slices.Equal(x.Shape()[1:], n.input) {
		return fmt.Errorf("%w: got batch %v, the network expects samples of %v", ErrShape, x, n.input)
	}
	return nil
}

func (n *Network) predictor() *Predictor {
	if p, ok := n.pool.Get().(*Predictor); ok {
		return p
	}
	return n.NewPredictor()
}

// Predictor runs predictions and reuses its memory, so repeated calls allocate
// little or nothing. It must not be used by several goroutines at the same
// time; create one per goroutine.
type Predictor struct {
	n    *Network
	tape *grad.Tape
}

// NewPredictor returns a Predictor for the network.
func (n *Network) NewPredictor() *Predictor {
	return &Predictor{n: n, tape: grad.NewTape(grad.NoGrad())}
}

// PredictorOn returns a Predictor that computes on a graphics card, see the
// module gopher-deep/gpu. It copies the weights once, so create a new one after
// changing them. A card needs work to be fast: use PredictBatch with many
// samples, or a large network.
func (n *Network) PredictorOn(d grad.Device) *Predictor {
	return &Predictor{n: n, tape: grad.NewTape(grad.NoGrad(), grad.On(d), grad.KeepParams(), grad.Workers(runtime.GOMAXPROCS(0)))}
}

// PredictBatch returns the raw outputs for several samples. The first dimension
// of x and of the result are the samples. The result belongs to the Predictor and
// is overwritten by the next call.
func (p *Predictor) PredictBatch(x *tensor.Tensor) (*tensor.Tensor, error) {
	if err := p.n.checkBatch(x); err != nil {
		return nil, err
	}
	p.tape.Reset()
	y := p.n.Forward(p.tape, p.tape.Const(x))
	out := y.Data()
	if err := p.tape.Err(); err != nil {
		return nil, err
	}
	return tensor.FromSlice(out, y.Shape()...)
}

// Predict returns the raw outputs for one sample. The slice belongs to the
// Predictor and is overwritten by the next call; copy it to keep it.
func (p *Predictor) Predict(x *tensor.Tensor) ([]float32, error) {
	n := p.n
	ok := x != nil && x.Dims() == len(n.input)
	for i := 0; ok && i < len(n.input); i++ {
		ok = x.Dim(i) == n.input[i]
	}
	if !ok {
		return nil, fmt.Errorf("%w: got %v, the network expects %v", ErrShape, x, n.input)
	}
	p.tape.Reset()
	y := n.Forward(p.tape, p.tape.Reshape(p.tape.Const(x), n.batchOfOne...))
	out := y.Data()
	if err := p.tape.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// Classify returns the label with the highest output for one sample.
func (p *Predictor) Classify(x *tensor.Tensor) (string, error) {
	if err := p.n.classifies(); err != nil {
		return "", err
	}
	y, err := p.Predict(x)
	if err != nil {
		return "", err
	}
	return p.n.labels[ArgMax(y)], nil
}

// Scores returns the probability of every label for one sample.
func (p *Predictor) Scores(x *tensor.Tensor) (map[string]float32, error) {
	if err := p.n.classifies(); err != nil {
		return nil, err
	}
	y, err := p.Predict(x)
	if err != nil {
		return nil, err
	}
	if p.n.temperature != 0 {
		scale := float32(1 / p.n.temperature)
		for i := range y {
			y[i] *= scale
		}
	}
	kernels.Softmax(y, y, len(y))
	scores := make(map[string]float32, len(y))
	for i, label := range p.n.labels {
		scores[label] = y[i]
	}
	return scores, nil
}

// ArgMax returns the index of the largest value, or -1 for an empty slice.
func ArgMax(x []float32) int {
	best := -1
	for i, v := range x {
		if best < 0 || v > x[best] {
			best = i
		}
	}
	return best
}

// String describes the network, for example "network [4] -> [2], 114 parameters".
func (n *Network) String() string {
	return fmt.Sprintf("network %v -> %v, %d parameters", n.input, n.output, n.NumParams())
}

// shapeError is a shape error that matches tensor.ErrShape with errors.Is.
type shapeError string

func (e shapeError) Error() string { return string(e) }

func (shapeError) Is(target error) bool { return target == tensor.ErrShape }
