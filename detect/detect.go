// Package detect finds unusual signals: a machine that sounds different, a
// sensor that drifts, a payment unlike all others. It needs only normal data,
// because faults are rare and the next one is never like the last.
//
// A small network learns to squeeze normal samples into a few numbers and to
// draw them again. What it draws badly is unusual. The limit comes from normal
// data that the network has not seen in training.
//
//	d, err := detect.Train(ctx, windows, detect.Config{})
//	r, err := d.Check(x) // r.Unusual, r.Score, r.Values
//
// Detector.NewStream follows a signal value by value.
package detect

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

// Config sets how a detector learns. The zero value of every field selects its
// default.
type Config struct {
	// Alarms is the share of normal samples that may count as unusual. The
	// default is 0.01. Fewer false alarms also mean that fewer faults are found.
	// A share of 0.001 needs thousands of normal samples to be reliable.
	Alarms float64
	// Code is the number of values into which a sample is squeezed. More values
	// draw normal samples better, but faults too. The default is an eighth of the
	// values of a sample, between 2 and 32.
	Code int
	// Holdout is the share of the data, from its end, that sets the limit
	// instead of training the network. Default 0.25.
	Holdout float64
	// Layers replace the network. Its output must have the shape of its input,
	// see models.Autoencoder for images.
	Layers []nn.Layer
	// Fit changes the training. The defaults are 30 epochs with a learning rate of
	// 0.002 that decreases to zero.
	Fit nn.FitConfig
	// Rand chooses the start weights. The default is a random seed.
	Rand *rand.Rand
}

// Result is the judgement of one sample.
type Result struct {
	// Unusual reports whether the score is above 1.
	Unusual bool
	// Score is the largest of Values. At 1, the limit is reached.
	Score float64
	// Values has one score for every value of a step of sequences [steps, values],
	// for example for every sensor, and tells where to look. If two sensors
	// contradict each other, either can have the higher score. For other samples
	// it has one entry.
	Values []float64
}

// Detector judges samples. It can be used by several goroutines at the same
// time.
type Detector struct {
	network *nn.Network // draws the normalized sample
	mean    []float32
	scale   []float32
	limits  []float64 // error of every value at a score of 1
}

// Train returns a detector for samples like those of normal, whose classes and
// targets do not matter. For a time series, create them with data.Windows; their
// order should be that of time, so that the limit comes from later data.
//
// The data should contain every normal state, for example day and night, and as
// few faults as possible. A few do little harm.
func Train(ctx context.Context, normal data.Dataset, cfg Config) (*Detector, error) {
	d, err := train(ctx, normal, cfg)
	if err != nil {
		return nil, fmt.Errorf("detect: %w", err)
	}
	return d, nil
}

func train(ctx context.Context, normal data.Dataset, cfg Config) (*Detector, error) {
	cfg.Alarms, cfg.Holdout = cmp.Or(cfg.Alarms, 0.01), cmp.Or(cfg.Holdout, 0.25)
	if !(cfg.Alarms > 0 && cfg.Alarms < 1) || cfg.Code < 0 {
		return nil, fmt.Errorf("invalid settings: Alarms %v, Code %d", cfg.Alarms, cfg.Code)
	}
	learn, check, err := data.Cut(normal, cfg.Holdout)
	if err != nil {
		return nil, err
	}
	first, err := learn.Batch([]int{0})
	if err != nil {
		return nil, err
	}
	shape := first.X.Shape()[1:]
	size := first.X.Len()
	d := &Detector{}
	if d.mean, d.scale, err = data.Moments(learn); err != nil {
		return nil, err
	}
	layers := cfg.Layers
	if layers == nil {
		code := cmp.Or(cfg.Code, min(max(size/8, 2), 32))
		layers = models.DenseAutoencoder(shape, code)
	}
	if d.network, err = nn.New(nn.Config{Input: shape, Layers: layers, Rand: cfg.Rand}); err != nil {
		return nil, err
	}
	if out := d.network.Output(); !slices.Equal(out, shape) {
		return nil, fmt.Errorf("the network turns %v into %v; both must be the same", shape, out)
	}
	fit := cfg.Fit
	fit.Epochs, fit.LearningRate = cmp.Or(fit.Epochs, 30), cmp.Or(fit.LearningRate, 0.002)
	if fit.Schedule == nil {
		fit.Schedule = nn.CosineDecay(fit.Epochs)
	}
	if fit.Rand == nil {
		fit.Rand = cfg.Rand
	}
	scaled := data.Apply(learn, nil, func(_ *rand.Rand, x *tensor.Tensor) { d.normalize(x.Data(), x.Data(), x.Shape()) })
	if _, err := nn.Fit(ctx, d.network, data.Reconstruction(scaled), nil, fit); err != nil {
		return nil, err
	}
	return d, d.setLimits(ctx, check, cfg.Alarms)
}

// setLimits chooses the errors that only the given share of the samples
// exceeds. With several values, each one gets its part of the share.
func (d *Detector) setLimits(ctx context.Context, set data.Dataset, share float64) error {
	var all [][]float64
	for i := range set.Len() {
		if err := ctx.Err(); err != nil {
			return err
		}
		b, err := set.Batch([]int{i})
		if err != nil {
			return err
		}
		e, err := d.errors(b.X.Data())
		if err != nil {
			return err
		}
		for k, v := range e {
			if len(all) <= k {
				all = append(all, nil)
			}
			all[k] = append(all[k], v)
		}
	}
	for _, e := range all {
		slices.Sort(e)
		above := int(share / float64(len(all)) * float64(len(e)))
		// Values that never changed would have a limit of 0.
		d.limits = append(d.limits, max(e[len(e)-1-above], 1e-6))
	}
	return nil
}

// normalize scales a sample, or a batch if shape has one more dimension.
func (d *Detector) normalize(dst, x []float32, shape []int) {
	c := len(d.mean)
	size := 1
	if images := len(d.network.Input()) == 3; images {
		size = shape[len(shape)-1] * shape[len(shape)-2]
	}
	for i, v := range x {
		k := i / size % c
		dst[i] = (v - d.mean[k]) / d.scale[k]
	}
}

// errors returns the mean squared error of every value, relative to its normal
// variance.
func (d *Detector) errors(x []float32) ([]float64, error) {
	shape := d.network.Input()
	in, _ := tensor.New(shape...) // the input shape of a network is valid
	d.normalize(in.Data(), x, shape)
	y, err := d.network.Predict(in)
	if err != nil {
		return nil, err
	}
	values := 1
	if len(shape) == 2 {
		values = shape[1]
	}
	e := make([]float64, values)
	for i, v := range y {
		diff := float64(v - in.Data()[i])
		e[i%values] += diff * diff * float64(values) / float64(len(y))
	}
	return e, nil
}

// Input returns the shape of the samples.
func (d *Detector) Input() []int { return d.network.Input() }

// Check judges one sample. One with values that are not finite is an error.
func (d *Detector) Check(x *tensor.Tensor) (Result, error) {
	if x == nil || !slices.Equal(x.Shape(), d.network.Input()) {
		return Result{}, fmt.Errorf("detect: %w: a sample has the shape %v", nn.ErrShape, d.network.Input())
	}
	return d.check(x.Data())
}

func (d *Detector) check(x []float32) (Result, error) {
	for _, v := range x {
		if f := float64(v); math.IsNaN(f) || math.IsInf(f, 0) {
			return Result{}, errors.New("detect: the sample has values that are not finite")
		}
	}
	e, err := d.errors(x)
	if err != nil {
		return Result{}, fmt.Errorf("detect: %w", err)
	}
	r := Result{Values: e}
	for k := range e {
		e[k] /= d.limits[k]
		if !(e[k] < math.MaxFloat64) {
			e[k] = math.MaxFloat64 // far beyond everything
		}
		r.Score = max(r.Score, e[k])
	}
	r.Unusual = r.Score > 1
	return r, nil
}

// settings is what the model file holds besides the network.
type settings struct {
	Mean   []float32 `json:"mean"`
	Scale  []float32 `json:"scale"`
	Limits []float64 `json:"limits"`
}

// Save writes the detector to one file, a model of package persist.
func (d *Detector) Save(path string) error {
	b, err := json.Marshal(settings{d.mean, d.scale, d.limits})
	if err != nil {
		return fmt.Errorf("detect: %w", err)
	}
	return persist.SaveModel(path, &persist.Model{Network: d.network, Notes: string(b)})
}

// Load reads a detector that Save has written.
func Load(path string) (*Detector, error) {
	m, err := persist.LoadModel(path)
	if err != nil {
		return nil, err
	}
	var s settings
	if err := json.Unmarshal([]byte(m.Notes), &s); err != nil {
		return nil, fmt.Errorf("detect: %s does not contain a detector: %w", path, err)
	}
	in := m.Network.Input()
	channels, values := in[len(in)-1], 1
	switch len(in) {
	case 2:
		values = in[1]
	case 3:
		channels = in[0]
	}
	bad := func(v float64) bool { return !(v > 0) || math.IsInf(v, 0) }
	if !slices.Equal(in, m.Network.Output()) || len(s.Mean) != channels || len(s.Scale) != channels || len(s.Limits) != values ||
		slices.ContainsFunc(s.Limits, bad) || slices.ContainsFunc(s.Scale, func(v float32) bool { return bad(float64(v)) }) {
		return nil, fmt.Errorf("detect: %s does not contain a valid detector", path)
	}
	return &Detector{network: m.Network, mean: s.Mean, scale: s.Scale, limits: s.Limits}, nil
}

// Stream judges a signal while it arrives. It must not be used by several
// goroutines at the same time; create one per signal.
type Stream struct {
	d      *Detector
	values int
	window []float32
}

// NewStream returns a Stream for a detector of sequences [steps, values].
func (d *Detector) NewStream() (*Stream, error) {
	in := d.network.Input()
	if len(in) != 2 {
		return nil, fmt.Errorf("detect: a stream needs a detector for sequences [steps, values], not %v", in)
	}
	return &Stream{d: d, values: in[1]}, nil
}

// Step adds the values of the next step and judges the last steps together. ok
// is false until there are enough of them.
func (s *Stream) Step(values ...float32) (r Result, ok bool, err error) {
	if len(values) != s.values {
		return Result{}, false, fmt.Errorf("detect: %w: a step has %d values, got %d", nn.ErrShape, s.values, len(values))
	}
	size := s.d.network.Input()[0] * s.values
	if len(s.window) == size {
		s.window = s.window[:copy(s.window, s.window[s.values:])]
	}
	s.window = append(s.window, values...)
	if len(s.window) < size {
		return Result{}, false, nil
	}
	r, err = s.d.check(s.window)
	return r, err == nil, err
}

// Reset forgets all steps, for example after a gap in the signal.
func (s *Stream) Reset() { s.window = s.window[:0] }
