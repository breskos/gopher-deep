package nn

import (
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/grad"
)

func errSequence(in []int) error {
	return fmt.Errorf("needs sequences of shape [steps, values], got %v", in)
}

type embedding struct {
	entries, size int
	table         *grad.Param
}

// Embedding returns a layer that replaces every token, a whole number from 0
// to entries-1, with a trained row of size values. An input of shape [steps]
// becomes [steps, size].
func Embedding(entries, size int) Layer { return &embedding{entries: entries, size: size} }

func (e *embedding) Build(b *Builder, in []int) ([]int, error) {
	if e.table != nil {
		return nil, ErrBuilt
	}
	if e.entries < 1 || e.size < 1 {
		return nil, fmt.Errorf("invalid embedding: %d entries of size %d", e.entries, e.size)
	}
	// Rows have a length of about one, whatever their size.
	e.table = b.Normal("weight", 1/math.Sqrt(float64(e.size)), e.entries, e.size)
	return append(in, e.size), nil
}

func (e *embedding) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Embedding(t.Param(e.table), x)
}
func (e *embedding) spec() spec { return spec{Type: "embedding", Entries: e.entries, Size: e.size} }

type recurrent struct {
	lstm           bool
	hidden         int
	wx, wh, bx, bh *grad.Param
}

// GRU returns a gated recurrent unit. It reads a sequence [steps, values] step
// by step, keeps what matters in a state of hidden values and returns the
// state after every step, [steps, hidden]. Add LastStep to get one result per
// sequence, or another GRU to stack them.
func GRU(hidden int) Layer { return &recurrent{hidden: hidden} }

// LSTM returns a long short-term memory. It is used like GRU and has a second,
// internal state. GRU has fewer parameters, is faster and often as good.
func LSTM(hidden int) Layer { return &recurrent{lstm: true, hidden: hidden} }

func (r *recurrent) Build(b *Builder, in []int) ([]int, error) {
	if r.wx != nil {
		return nil, ErrBuilt
	}
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	if r.hidden < 1 {
		return nil, fmt.Errorf("the state needs at least one value, got %d", r.hidden)
	}
	gates := 3
	if r.lstm {
		gates = 4
	}
	h := r.hidden
	r.wx = b.Weights("input_weight", in[1], h, gates*h, in[1])
	r.wh = b.Weights("state_weight", h, h, gates*h, h)
	r.bx = b.Constant("input_bias", 0, gates*h)
	r.bh = b.Constant("state_bias", 0, gates*h)
	if r.lstm && b.source == nil && b.err == nil {
		// An open forget gate lets the network remember from the start.
		for i := range h {
			r.bx.Value.Data()[h+i] = 1
		}
	}
	return []int{in[0], h}, nil
}

func (r *recurrent) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	wx, wh, bx, bh := t.Param(r.wx), t.Param(r.wh), t.Param(r.bx), t.Param(r.bh)
	if r.lstm {
		return t.LSTM(x, wx, wh, bx, bh)
	}
	return t.GRU(x, wx, wh, bx, bh)
}

func (r *recurrent) spec() spec {
	if r.lstm {
		return spec{Type: "lstm", Size: r.hidden}
	}
	return spec{Type: "gru", Size: r.hidden}
}

type conv1d struct{ conv }

// Conv1D returns a convolution over sequences [steps, values]: every filter
// looks at size neighboring steps with all their values. The result has the
// shape [steps, filters]. It takes the options of Conv.
func Conv1D(filters, size int, opts ...ConvOption) Layer {
	c := &conv1d{conv{filters: filters, size: size, stride: 1, pad: (size - 1) / 2}}
	for _, o := range opts {
		o(&c.conv)
	}
	return c
}

func (c *conv1d) Build(b *Builder, in []int) ([]int, error) {
	if c.weight != nil {
		return nil, ErrBuilt
	}
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	if err := c.check(); err != nil {
		return nil, err
	}
	free := in[0] + 2*c.pad - c.size
	if free < 0 {
		return nil, fmt.Errorf("filters of size %d are longer than the sequence", c.size)
	}
	n := c.size * in[1]
	c.weight = b.Weights("weight", n, c.filters*c.size, c.filters, n)
	if !c.noBias {
		c.bias = b.Constant("bias", 0, c.filters)
	}
	return []int{free/c.stride + 1, c.filters}, nil
}

func (c *conv1d) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	var bias *grad.Var
	if c.bias != nil {
		bias = t.Param(c.bias)
	}
	return t.Linear(t.Windows(x, c.size, c.stride, c.pad, c.pad), t.Param(c.weight), bias)
}

func (c *conv1d) spec() spec {
	s := c.conv.spec()
	s.Type = "conv1d"
	return s
}

// steps reduces a sequence to one row of values.
type steps struct {
	name string
	f    func(*grad.Tape, *grad.Var) *grad.Var
}

// LastStep returns a layer that keeps only the last step of a sequence, which
// for GRU and LSTM is the state after reading everything.
func LastStep() Layer {
	return steps{"laststep", func(t *grad.Tape, x *grad.Var) *grad.Var { return t.Step(x, -1) }}
}

// MeanSteps returns a layer that computes the mean over all steps of a
// sequence.
func MeanSteps() Layer { return steps{"meansteps", (*grad.Tape).MeanSteps} }

// MaxSteps returns a layer that keeps the largest value over all steps of a
// sequence: did a pattern appear anywhere? It fits well after Conv1D.
func MaxSteps() Layer { return steps{"maxsteps", (*grad.Tape).MaxSteps} }

func (s steps) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	return in[1:], nil
}
func (s steps) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return s.f(t, x) }
func (s steps) spec() spec                                  { return spec{Type: s.name} }
