// Package generate creates new samples that look like those of a data set:
// images, measurements, or rows of a table. There are three ways:
//
//   - TrainDiffusion learns to turn noise into samples in small steps. The
//     results are the best, and it can draw what you ask for.
//   - TrainVAE learns a code of a few values for every sample. It is fast, similar
//     codes give similar samples, but the results are a little blurred.
//   - TrainGAN lets two networks compete. The results are sharp and take a single
//     step, but the training is delicate.
//
// For texts, see models.Generate.
//
//	d, err := generate.TrainDiffusion(ctx, set, generate.Config{Classes: 10})
//	images, err := d.Sample(ctx, generate.SampleConfig{Classes: []int{7, 7, 7}})
package generate

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

// Config sets how a generator learns. The zero value of every field selects its
// default.
type Config struct {
	// Classes is the number of classes, if the generator should draw samples of a
	// class that you choose. The data then needs one class per sample. Only
	// TrainDiffusion uses it.
	Classes int
	// Width is the number of channels or values inside the networks. Default 32
	// for images and 128 for everything else.
	Width int
	// Code is the number of values that describe a sample, for TrainVAE and
	// TrainGAN. Default 16.
	Code int
	// Beta is the weight of order among the codes compared with the exactness of
	// the samples, for TrainVAE. Large values make new samples more plausible and
	// blurred. Default 1.
	Beta float64
	// Fit changes the training. Without LearningRate, each way uses one that suits
	// it. TrainGAN uses only the fields of nn.NewTrainer, Epochs, BatchSize and
	// OnStep.
	Fit nn.FitConfig
	// Rand chooses start weights, noise and the order of the samples. The default
	// is a random seed.
	Rand *rand.Rand
}

func (c Config) check(set data.Dataset) (Config, []int, error) {
	if set == nil || set.Len() < 2 {
		return c, nil, errors.New("generate: needs a data set of at least two samples")
	}
	if c.Classes < 0 || c.Width < 0 || c.Code < 0 || !(c.Beta >= 0) || math.IsInf(c.Beta, 0) {
		return c, nil, errors.New("generate: Classes, Width, Code and Beta must not be negative")
	}
	b, err := set.Batch([]int{0})
	if err != nil {
		return c, nil, err
	}
	shape := b.X.Shape()[1:]
	c.Width = cmp.Or(c.Width, map[bool]int{true: 32, false: 128}[len(shape) == 3])
	c.Code, c.Beta = cmp.Or(c.Code, 16), cmp.Or(c.Beta, 1)
	if c.Rand == nil {
		c.Rand = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	if c.Fit.Rand == nil {
		c.Fit.Rand = c.Rand
	}
	return c, shape, nil
}

// scale turns samples into values with mean 0 and deviation 1 and back.
type scale struct {
	Mean      float32 `json:"mean"`
	Deviation float32 `json:"deviation"`
}

// measure looks at up to 2,000 samples.
func measure(set data.Dataset) (scale, error) {
	var sum, squares, n float64
	for i := 0; i < set.Len(); i += max(set.Len()/2000, 1) {
		b, err := set.Batch([]int{i})
		if err != nil {
			return scale{}, err
		}
		for _, v := range b.X.Data() {
			sum, squares, n = sum+float64(v), squares+float64(v)*float64(v), n+1
		}
	}
	mean := sum / n
	deviation := math.Sqrt(max(squares/n-mean*mean, 0))
	if !(deviation > 0) || math.IsInf(deviation, 0) {
		return scale{}, fmt.Errorf("generate: the samples have mean %v and deviation %v", mean, deviation)
	}
	return scale{float32(mean), float32(deviation)}, nil
}

func (s scale) valid() bool {
	m, d := float64(s.Mean), float64(s.Deviation)
	return d > 0 && !math.IsInf(d, 0) && m-m == 0
}

func (s scale) in(x []float32) {
	for i, v := range x {
		x[i] = (v - s.Mean) / s.Deviation
	}
}

func (s scale) out(x []float32) {
	for i, v := range x {
		x[i] = v*s.Deviation + s.Mean
	}
}

// scaled returns the samples of a set after scale, without targets.
type scaled struct {
	data.Dataset
	scale scale
}

func (s scaled) Batch(indices []int) (data.Batch, error) {
	b, err := s.Dataset.Batch(indices)
	if err != nil {
		return b, err
	}
	b.X = b.X.Clone()
	s.scale.in(b.X.Data())
	return data.Batch{X: b.X, Y: b.X, Classes: nil}, nil
}

// notes is what a file holds next to the network.
type notes struct {
	Kind    string `json:"kind"`
	Shape   []int  `json:"shape"`
	Classes int    `json:"classes,omitempty"`
	Code    int    `json:"code,omitempty"`
	Split   int    `json:"split,omitempty"`
	Scale   scale  `json:"scale"`
}

func save(path string, net *nn.Network, n notes) error {
	b, err := json.Marshal(n)
	if err != nil {
		return fmt.Errorf("generate: %w", err)
	}
	return persist.SaveModel(path, &persist.Model{Network: net, Notes: string(b)})
}

func load(path, kind string) (*nn.Network, notes, error) {
	var n notes
	m, err := persist.LoadModel(path)
	if err != nil {
		return nil, n, err
	}
	if err := json.Unmarshal([]byte(m.Notes), &n); err != nil || n.Kind != kind || !n.Scale.valid() {
		return nil, n, fmt.Errorf("generate: %s does not contain a generator of the kind %q", path, kind)
	}
	if _, err := tensor.Size(n.Shape); err != nil || len(n.Shape) == 0 || n.Classes < 0 || n.Code < 0 {
		return nil, n, fmt.Errorf("generate: %s does not contain a valid generator", path)
	}
	return m.Network, n, nil
}

// normal fills x with random values.
func normal(x []float32, rng *rand.Rand) {
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
}

// fixed returns rng, or a random source if it is nil.
func fixed(rng *rand.Rand) *rand.Rand {
	if rng == nil {
		return rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return rng
}

func volume(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

func with(first int, shape []int) []int { return append([]int{first}, shape...) }

// halvings returns how often width and height can be halved, up to most.
func halvings(shape []int, most int) int {
	n := 0
	for n < most && shape[1]>>n%2 == 0 && shape[2]>>n%2 == 0 && min(shape[1], shape[2])>>n >= 8 {
		n++
	}
	return n
}

func groups(channels int) int {
	for g := 8; g > 1; g /= 2 {
		if channels%g == 0 {
			return g
		}
	}
	return 1
}

func sameShape(want []int, x *tensor.Tensor) bool {
	return x != nil && slices.Equal(want, x.Shape())
}
