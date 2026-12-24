package nn

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrBuilt is returned when a layer value is used a second time. Two networks
// would silently share parameters, so create a new layer instead.
var ErrBuilt = errors.New("nn: layer is already part of a network")

// Layer is a building block of a network. Implement it for blocks of your own;
// they can contain other layers.
type Layer interface {
	// Build creates the parameters for an input shape, which has no batch
	// dimension, and returns the output shape. New calls it once.
	Build(b *Builder, in []int) (out []int, err error)
	// Forward computes the output for a batch. The first dimension of x are
	// the samples. Problems are reported with t.Fail.
	Forward(t *grad.Tape, x *grad.Var) *grad.Var
}

// dense is a fully connected layer.
type dense struct {
	outputs      int
	weight, bias *grad.Param // no bias inside SwiGLU
	noBias       bool
	adapter      *lora             // nil without LoRA
	small        *grad.Int8Weights // for predictions, nil without Int8
}

// Dense returns a fully connected layer: every output depends on every input.
// It works on the last dimension, so for a sequence it is applied to every
// step. Put Flatten before it to connect all values of an image.
func Dense(outputs int) Layer { return &dense{outputs: outputs} }

func (d *dense) Build(b *Builder, in []int) ([]int, error) {
	if d.weight != nil {
		return nil, ErrBuilt
	}
	if d.outputs <= 0 {
		return nil, fmt.Errorf("outputs must be positive, got %d", d.outputs)
	}
	n := in[len(in)-1]
	d.weight = b.Weights("weight", n, d.outputs, d.outputs, n)
	if !d.noBias {
		d.bias = b.Constant("bias", 0, d.outputs)
	}
	b.dense = append(b.dense, namedDense{strings.Join(b.path, "."), d})
	return append(slices.Clone(in[:len(in)-1]), d.outputs), nil
}

func (d *dense) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	var bias *grad.Var
	if d.bias != nil {
		bias = t.Param(d.bias)
	}
	if d.small != nil && !t.Records() {
		return t.LinearInt8(x, d.small, bias)
	}
	y := t.Linear(x, t.Param(d.weight), bias)
	if d.adapter != nil {
		return d.adapter.forward(t, x, y)
	}
	return y
}

func (d *dense) spec() spec { return spec{Type: "dense", Size: d.outputs} }

// activation applies a function to every value.
type activation struct {
	name string
	f    func(*grad.Tape, *grad.Var) *grad.Var
}

// ReLU returns the activation max(x, 0), the usual choice between layers.
func ReLU() Layer { return activation{"relu", (*grad.Tape).ReLU} }

// Sigmoid returns the activation 1 / (1 + exp(-x)).
func Sigmoid() Layer { return activation{"sigmoid", (*grad.Tape).Sigmoid} }

// Tanh returns the hyperbolic tangent as activation.
func Tanh() Layer { return activation{"tanh", (*grad.Tape).Tanh} }

// SiLU returns a smooth variant of ReLU, also known as Swish.
func SiLU() Layer { return activation{"silu", (*grad.Tape).SiLU} }

// Softplus returns the activation log(1 + exp(x)), a smooth ReLU whose results
// are always positive. It suits outputs that must not be negative.
func Softplus() Layer { return activation{"softplus", (*grad.Tape).Softplus} }

// Mish returns a smooth variant of ReLU, x·Tanh(Softplus(x)). Some networks that
// find objects use it.
func Mish() Layer { return activation{"mish", (*grad.Tape).Mish} }

// HardSwish returns an activation that is close to SiLU but as fast as ReLU.
// MobileNetV3 uses it.
func HardSwish() Layer { return activation{"hardswish", (*grad.Tape).HardSwish} }

type prelu struct {
	slope *grad.Param
	dim   int
}

// PReLU returns a LeakyReLU that learns its slopes: one for every channel of an
// image or volume, otherwise one for every value of the last dimension. They
// start at 0.25.
func PReLU() Layer { return &prelu{} }

func (p *prelu) Build(b *Builder, in []int) ([]int, error) {
	if p.slope != nil {
		return nil, ErrBuilt
	}
	p.dim = -1
	n := in[len(in)-1]
	if len(in) > 2 {
		p.dim, n = 1, in[0] // the samples are dimension 0
	}
	p.slope = b.Constant("slope", 0.25, n)
	return in, nil
}

func (p *prelu) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.PReLU(x, t.Param(p.slope), p.dim)
}
func (p *prelu) spec() spec { return spec{Type: "prelu"} }

// ReLU6 returns a ReLU that never exceeds 6. MobileNet uses it.
func ReLU6() Layer {
	return activation{"relu6", func(t *grad.Tape, x *grad.Var) *grad.Var { return t.Clamp(x, 0, 6) }}
}

type leaky struct{ slope float64 }

// LeakyReLU returns the activation x for positive values and slope·x for
// others, typically with a slope of 0.01 to 0.2. Unlike with ReLU, a neuron
// cannot stop learning.
func LeakyReLU(slope float64) Layer { return leaky{slope} }

func (l leaky) Build(_ *Builder, in []int) ([]int, error) {
	if !(l.slope > 0 && l.slope < 1) {
		return nil, fmt.Errorf("slope must be between 0 and 1, got %v", l.slope)
	}
	return in, nil
}
func (l leaky) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return t.LeakyReLU(x, l.slope) }
func (l leaky) spec() spec                                  { return spec{Type: "leakyrelu", Rate: l.slope} }

func (a activation) Build(_ *Builder, in []int) ([]int, error)   { return in, nil }
func (a activation) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return a.f(t, x) }
func (a activation) spec() spec                                  { return spec{Type: a.name} }

type dropout struct{ rate float64 }

// Dropout returns a layer that sets a random share of the values to zero
// during training to reduce overfitting. Predictions use all values.
func Dropout(rate float64) Layer { return dropout{rate} }

func (d dropout) Build(_ *Builder, in []int) ([]int, error) {
	if !(d.rate >= 0 && d.rate < 1) {
		return nil, fmt.Errorf("rate must be in [0, 1), got %v", d.rate)
	}
	return in, nil
}
func (d dropout) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return t.Dropout(x, d.rate) }
func (d dropout) spec() spec                                  { return spec{Type: "dropout", Rate: d.rate} }

type flatten struct{}

// Flatten returns a layer that turns every sample into one row of values.
func Flatten() Layer { return flatten{} }

func (flatten) Build(_ *Builder, in []int) ([]int, error) {
	n, err := tensor.Size(in)
	return []int{n}, err
}
func (flatten) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Reshape(x, max(x.Dim(0), 1), -1)
}
func (flatten) spec() spec { return spec{Type: "flatten"} }
