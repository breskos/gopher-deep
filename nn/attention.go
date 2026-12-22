package nn

import (
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/grad"
)

// AttentionOption changes the defaults of Attention.
type AttentionOption func(*attention)

// Causal lets every step see only itself and earlier steps. Networks that
// predict the next token need it.
func Causal() AttentionOption { return func(a *attention) { a.causal = true } }

type attention struct {
	heads                     int
	causal                    bool
	query, key, value, output Layer
}

// Attention returns multi-head self-attention for sequences [steps, values]:
// every step collects information from the other steps that matter to it. The
// values are divided among the heads, which look for different things, so
// their number must be a multiple of heads.
//
// Attention does not know the order of the steps; add Positions before the
// first one. models.TransformerBlock combines it with the other layers of a
// transformer.
func Attention(heads int, opts ...AttentionOption) Layer {
	a := &attention{heads: heads}
	for _, o := range opts {
		o(a)
	}
	return a
}

func (a *attention) Build(b *Builder, in []int) ([]int, error) {
	if a.query != nil {
		return nil, ErrBuilt
	}
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	if a.heads < 1 || in[1]%a.heads != 0 {
		return nil, fmt.Errorf("%d values cannot be divided among %d heads", in[1], a.heads)
	}
	a.query, a.key, a.value, a.output = Dense(in[1]), Dense(in[1]), Dense(in[1]), Dense(in[1])
	for _, l := range []struct {
		name  string
		layer Layer
	}{{"query", a.query}, {"key", a.key}, {"value", a.value}, {"output", a.output}} {
		if _, err := b.Build(l.name, l.layer, in); err != nil {
			return nil, err
		}
	}
	return in, nil
}

func (a *attention) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	y := t.Attention(a.query.Forward(t, x), a.key.Forward(t, x), a.value.Forward(t, x), a.heads, a.causal)
	return a.output.Forward(t, y)
}

func (a *attention) spec() spec { return spec{Type: "attention", Heads: a.heads, Causal: a.causal} }

type layerNorm struct{ gain, shift *grad.Param }

// LayerNorm returns a layer that normalizes the last dimension, for example
// the values of every step, to mean 0 and deviation 1. Unlike BatchNorm it does
// not depend on the other samples of a batch.
func LayerNorm() Layer { return &layerNorm{} }

func (n *layerNorm) Build(b *Builder, in []int) ([]int, error) {
	if n.gain != nil {
		return nil, ErrBuilt
	}
	size := in[len(in)-1]
	n.gain, n.shift = b.Constant("gain", 1, size), b.Constant("shift", 0, size)
	return in, nil
}

func (n *layerNorm) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.LayerNorm(x, t.Param(n.gain), t.Param(n.shift))
}
func (n *layerNorm) spec() spec { return spec{Type: "layernorm"} }

type positions struct{ table *grad.Param }

// Positions returns a layer that adds a trained row of values to every step of
// a sequence, so that Attention can tell the steps apart.
func Positions() Layer { return &positions{} }

func (p *positions) Build(b *Builder, in []int) ([]int, error) {
	if p.table != nil {
		return nil, ErrBuilt
	}
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	p.table = b.Normal("weight", 1/math.Sqrt(float64(in[1])), slices.Clone(in)...)
	return in, nil
}

func (p *positions) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Add(x, t.Param(p.table))
}
func (p *positions) spec() spec { return spec{Type: "positions"} }

// GELU returns a smooth variant of ReLU that is common in transformers.
func GELU() Layer { return activation{"gelu", (*grad.Tape).GELU} }
