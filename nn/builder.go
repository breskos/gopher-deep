package nn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// Builder creates the parameters of layers. Its methods return no errors: the
// first one is kept and reported by New, so Build methods stay short.
type Builder struct {
	rng    *rand.Rand
	source Source // values of a saved network instead of random ones
	path   []string
	params []*grad.Param
	dense  []namedDense
	convs  []*conv
	joins  []pairing
	tables map[*grad.Param]bool // rows that are looked up, not multiplied
	err    error
	// condition is the number of values that Conditional gives to Modulate.
	condition int
	// links and linkValues are the settings of Linked for the layers inside.
	links, linkValues int
}

// pairing is a normalization that directly follows a convolution or dense layer.
type pairing struct {
	in   *sequential
	norm *batchNorm
	// One of these is not nil.
	conv  *conv
	dense *dense
}

// namedDense is a dense layer somewhere inside a network.
type namedDense struct {
	name  string // such as "2.body.1.query"
	layer *dense
}

// Weights returns a trained parameter with random start values from
// ±sqrt(6 / (in + out)), known as Glorot or Xavier initialization. in and out
// are the number of values that a neuron reads and feeds.
func (b *Builder) Weights(name string, in, out int, shape ...int) *grad.Param {
	limit := math.Sqrt(6 / (float64(in) + float64(out)))
	return b.param(name, shape, func() float64 { return (2*b.rng.Float64() - 1) * limit })
}

// Normal returns a trained parameter with random start values from a normal
// distribution with mean zero.
func (b *Builder) Normal(name string, deviation float64, shape ...int) *grad.Param {
	return b.param(name, shape, func() float64 { return b.rng.NormFloat64() * deviation })
}

// Constant returns a trained parameter that starts with the same value
// everywhere.
func (b *Builder) Constant(name string, value float64, shape ...int) *grad.Param {
	return b.param(name, shape, func() float64 { return value })
}

// Buffer returns a value that is saved with the network but not trained by
// gradients, such as a running average.
func (b *Builder) Buffer(name string, value float64, shape ...int) *grad.Param {
	p := b.Constant(name, value, shape...)
	p.Buffer = true
	return p
}

func (b *Builder) param(name string, shape []int, next func() float64) *grad.Param {
	name = strings.Join(append(slices.Clone(b.path), name), ".")
	p := grad.NewParam(name, nil)
	if b.err != nil {
		return p
	}
	if slices.ContainsFunc(b.params, func(q *grad.Param) bool { return q.Name == name }) {
		b.err = fmt.Errorf("parameter %q exists twice", name)
		return p
	}
	if b.source != nil {
		values, err := b.source(name, slices.Clone(shape))
		if err == nil {
			p.Value, err = tensor.FromSlice(values, shape...)
		}
		b.err = err
	} else {
		p.Value, b.err = tensor.New(shape...)
		if b.err == nil {
			for i := range p.Value.Data() {
				p.Value.Data()[i] = float32(next())
			}
		}
	}
	b.params = append(b.params, p)
	return p
}

// Build builds a layer inside another one. name becomes part of the names of
// its parameters and must be unique within the outer layer. It returns the
// output shape for the input shape in.
func (b *Builder) Build(name string, l Layer, in []int) ([]int, error) {
	b.path = append(b.path, name)
	defer func() { b.path = b.path[:len(b.path)-1] }()
	return b.build(l, in)
}

func (b *Builder) build(l Layer, in []int) ([]int, error) {
	out, err := l.Build(b, slices.Clone(in))
	if err == nil {
		err = b.err
	}
	if err != nil {
		return nil, err
	}
	if _, err := tensor.Size(out); err != nil || len(out) == 0 {
		return nil, fmt.Errorf("invalid output shape %v", out)
	}
	return slices.Clone(out), nil
}

// table marks a parameter whose rows are looked up.
func (b *Builder) table(p *grad.Param) *grad.Param {
	if b.tables == nil {
		b.tables = map[*grad.Param]bool{}
	}
	b.tables[p] = true
	return p
}

// count returns the number of trained values.
func count(params []*grad.Param) int {
	n := 0
	for _, p := range params {
		if !p.Buffer {
			n += p.Value.Len()
		}
	}
	return n
}
