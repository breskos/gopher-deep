package nn

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// AttentionOption changes the defaults of Attention.
type AttentionOption func(*attention)

// Causal lets every step see only itself and earlier steps. Networks that
// predict the next token need it.
func Causal() AttentionOption { return func(a *attention) { a.causal = true } }

// IgnorePadding keeps the steps from looking at padding. It needs an Embedding
// with MarkPadding.
func IgnorePadding() AttentionOption { return func(a *attention) { a.ignorePadding = true } }

// Rotary tells Attention the distance between steps by turning the queries and
// keys, instead of Positions. It often works better for long sequences. The
// number of values per head must be even.
func Rotary() AttentionOption { return func(a *attention) { a.rotary = true } }

// KeyHeads lets neighboring heads share their keys and values, so that there are only n
// heads of them. n must divide the number of heads. It saves weights and, when a network
// writes texts, memory for the earlier steps. Large language models do so.
func KeyHeads(n int) AttentionOption { return func(a *attention) { a.keyHeads, a.shared = n, true } }

type attention struct {
	heads                     int
	keyHeads                  int // 0 without KeyHeads
	shared                    bool
	causal                    bool
	ignorePadding, rotary     bool
	cross                     bool
	source                    int // steps that CrossAttention looks at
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
	if a.shared && (a.keyHeads < 1 || a.heads%a.keyHeads != 0) {
		return nil, fmt.Errorf("%d heads cannot share %d heads of keys", a.heads, a.keyHeads)
	}
	if a.rotary && in[1]/a.heads%2 != 0 {
		return nil, fmt.Errorf("Rotary needs an even number of values per head, got %d", in[1]/a.heads)
	}
	if a.cross && (a.source < 1 || a.source >= in[0]) {
		return nil, fmt.Errorf("the source needs between 1 and %d steps, got %d", in[0]-1, a.source)
	}
	if a.cross && (a.causal || a.rotary) {
		return nil, errors.New("Causal and Rotary are not possible for CrossAttention")
	}
	keys := in[1]
	if a.shared {
		keys = in[1] / a.heads * a.keyHeads
	}
	a.query, a.key, a.value, a.output = Dense(in[1]), Dense(keys), Dense(keys), Dense(in[1])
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
	cfg := grad.AttentionConfig{Heads: a.heads, KeyHeads: a.keyHeads, Causal: a.causal}
	if a.ignorePadding {
		mask, ok := padding(t, x)
		if !ok {
			return x
		}
		cfg.Ignore = mask
	}
	if a.cross {
		return a.look(t, x, cfg)
	}
	q, k := a.query.Forward(t, x), a.key.Forward(t, x)
	if a.rotary {
		q, k = a.turn(t, q, k, 0)
	}
	return a.output.Forward(t, t.AttentionWith(q, k, a.value.Forward(t, x), cfg))
}

// turn applies Rotary to queries and keys from step first on.
func (a *attention) turn(t *grad.Tape, q, k *grad.Var, first int) (*grad.Var, *grad.Var) {
	if t.Err() != nil {
		return q, k
	}
	angles := grad.NewAngles(first, q.Dim(1), grad.RotarySpeeds(q.Dim(2)/a.heads, 10000))
	return t.RotaryWith(q, angles), t.RotaryWith(k, angles)
}

// look lets the steps after the source look at the source.
func (a *attention) look(t *grad.Tape, x *grad.Var, cfg grad.AttentionConfig) *grad.Var {
	n, steps, size := x.Dim(0), x.Dim(1), x.Dim(2)
	source, rest := t.Slice(x, 1, 0, a.source), t.Slice(x, 1, a.source, steps)
	if cfg.Ignore != nil {
		cfg.Ignore = cutMask(cfg.Ignore, n, steps, 0, a.source)
	}
	y := a.output.Forward(t, t.AttentionWith(a.query.Forward(t, rest), a.key.Forward(t, source), a.value.Forward(t, source), cfg))
	zeros, err := tensor.New(n, a.source, size)
	if err != nil {
		return t.Fail(err)
	}
	return t.Concat(1, t.Const(zeros), y)
}

func (a *attention) spec() spec {
	s := spec{Type: "attention", Heads: a.heads, Causal: a.causal, Padding: a.ignorePadding, Rotary: a.rotary, KeyHeads: a.keyHeads}
	if a.cross {
		s.Type, s.To = "crossattention", a.source
	}
	return s
}

// CrossAttention lets the later steps of a sequence look at the first source
// steps, for networks that turn one sequence into another: the first part is
// the input, the rest the output so far. The result is zero for the steps of
// the source, so use it inside Residual. Of the options, only IgnorePadding is
// possible. models.Translator is a complete network.
func CrossAttention(heads, source int, opts ...AttentionOption) Layer {
	a := Attention(heads, opts...).(*attention)
	a.cross, a.source = true, source
	return a
}

type part struct {
	from, to int
	body     *sequential
}

// Part applies layers only to the steps of a sequence from (included) to to
// (excluded) and returns the others unchanged. Zero as to means the end. The
// layers must keep the shape.
func Part(from, to int, layers ...Layer) Layer {
	return &part{from: from, to: to, body: &sequential{layers: slices.Clone(layers)}}
}

func (p *part) Build(b *Builder, in []int) ([]int, error) {
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	to, err := stepRange(p.from, p.to, in[0])
	if err != nil {
		return nil, err
	}
	shape := []int{to - p.from, in[1]}
	out, err := b.Build("body", p.body, shape)
	if err != nil {
		return nil, err
	}
	if !slices.Equal(out, shape) {
		return nil, fmt.Errorf("the layers turn %v into %v, but must keep the shape", shape, out)
	}
	return in, nil
}

func (p *part) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if t.Err() != nil {
		return x
	}
	n, steps, to, outer := x.Dim(0), x.Dim(1), p.to, t.Padding()
	if to == 0 {
		to = steps
	}
	if len(outer) == n*steps {
		t.SetPadding(cutMask(outer, n, steps, p.from, to))
	}
	parts := []*grad.Var{p.body.Forward(t, t.Slice(x, 1, p.from, to))}
	t.SetPadding(outer)
	if p.from > 0 {
		parts = slices.Insert(parts, 0, t.Slice(x, 1, 0, p.from))
	}
	if to < steps {
		parts = append(parts, t.Slice(x, 1, to, steps))
	}
	return t.Concat(1, parts...)
}

func (p *part) spec() spec {
	return spec{Type: "part", From: p.from, To: p.to, Layers: specsOf(p.body.layers)}
}

type layerNorm struct {
	gain, shift *grad.Param
	epsilon     float64 // 0 for the default
}

// NormOption changes the defaults of LayerNorm.
type NormOption func(*layerNorm)

// Epsilon sets the small number that LayerNorm adds to the variance, so that
// equal values do not divide by zero. The default is 1e-5. Only networks with
// weights from elsewhere need another one; BERT uses 1e-12.
func Epsilon(e float64) NormOption { return func(n *layerNorm) { n.epsilon = e } }

// LayerNorm returns a layer that normalizes the last dimension, for example
// the values of every step, to mean 0 and deviation 1. Unlike BatchNorm it does
// not depend on the other samples of a batch.
func LayerNorm(opts ...NormOption) Layer {
	n := &layerNorm{}
	for _, o := range opts {
		o(n)
	}
	return n
}

func (n *layerNorm) Build(b *Builder, in []int) ([]int, error) {
	if n.gain != nil {
		return nil, ErrBuilt
	}
	if n.epsilon < 0 || !finite(n.epsilon) {
		return nil, fmt.Errorf("epsilon must be positive, got %v", n.epsilon)
	}
	size := in[len(in)-1]
	n.gain, n.shift = b.Constant("gain", 1, size), b.Constant("shift", 0, size)
	return in, nil
}

func (n *layerNorm) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if n.epsilon > 0 {
		return t.LayerNormWith(x, t.Param(n.gain), t.Param(n.shift), n.epsilon)
	}
	return t.LayerNorm(x, t.Param(n.gain), t.Param(n.shift))
}
func (n *layerNorm) spec() spec { return spec{Type: "layernorm", Epsilon: n.epsilon} }

type rmsNorm struct {
	gain    *grad.Param
	epsilon float64
}

// RMSNorm returns a layer that divides the last dimension, for example the values of every
// step, by the square root of its mean square. It is a simpler LayerNorm that most large
// language models use.
func RMSNorm() Layer { return &rmsNorm{epsilon: 1e-6} }

func (n *rmsNorm) Build(b *Builder, in []int) ([]int, error) {
	if n.gain != nil {
		return nil, ErrBuilt
	}
	n.gain = b.Constant("gain", 1, in[len(in)-1])
	return in, nil
}

func (n *rmsNorm) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.RMSNorm(x, t.Param(n.gain), n.epsilon)
}
func (n *rmsNorm) spec() spec { return spec{Type: "rmsnorm"} }

type swiGLU struct {
	hidden              int
	gate, value, output Layer
}

// SwiGLU returns the dense part of the blocks of most large language models:
// output(SiLU(gate(x))·value(x)), three dense layers without bias. hidden is the number of
// values in between, often 8/3 of the width. It learns a little better than Dense, GELU and
// Dense of the same size.
func SwiGLU(hidden int) Layer { return &swiGLU{hidden: hidden} }

func (s *swiGLU) Build(b *Builder, in []int) ([]int, error) {
	if s.gate != nil {
		return nil, ErrBuilt
	}
	s.gate, s.value = &dense{outputs: s.hidden, noBias: true}, &dense{outputs: s.hidden, noBias: true}
	s.output = &dense{outputs: in[len(in)-1], noBias: true}
	inner, err := b.Build("gate", s.gate, in)
	if err != nil {
		return nil, err
	}
	if _, err := b.Build("value", s.value, in); err != nil {
		return nil, err
	}
	return b.Build("output", s.output, inner)
}

func (s *swiGLU) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return s.output.Forward(t, t.Mul(t.SiLU(s.gate.Forward(t, x)), s.value.Forward(t, x)))
}
func (s *swiGLU) spec() spec { return spec{Type: "swiglu", Size: s.hidden} }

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
	p.table = b.table(b.Normal("weight", 1/math.Sqrt(float64(in[1])), slices.Clone(in)...))
	return in, nil
}

func (p *positions) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Add(x, t.Param(p.table))
}
func (p *positions) spec() spec { return spec{Type: "positions"} }

// GELU returns a smooth variant of ReLU that is common in transformers.
func GELU() Layer { return activation{"gelu", (*grad.Tape).GELU} }
