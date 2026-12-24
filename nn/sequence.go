package nn

import (
	"errors"
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

func errSequence(in []int) error {
	return fmt.Errorf("needs sequences of shape [steps, values], got %v", in)
}

type embedding struct {
	entries, size int
	padding       bool // tell later layers about steps with pad
	pad           int
	table         *grad.Param
}

// EmbeddingOption changes the defaults of Embedding.
type EmbeddingOption func(*embedding)

// MarkPadding remembers which steps hold the token pad, for the layers that can
// leave them out: Attention with IgnorePadding and MeanTokens. For a
// data.Vocabulary, pad is its Padding.
func MarkPadding(pad int) EmbeddingOption {
	return func(e *embedding) { e.padding, e.pad = true, pad }
}

// Embedding returns a layer that replaces every token, a whole number from 0
// to entries-1, with a trained row of size values. An input of shape [steps]
// becomes [steps, size].
func Embedding(entries, size int, opts ...EmbeddingOption) Layer {
	e := &embedding{entries: entries, size: size}
	for _, o := range opts {
		o(e)
	}
	return e
}

func (e *embedding) Build(b *Builder, in []int) ([]int, error) {
	if e.table != nil {
		return nil, ErrBuilt
	}
	if e.entries < 1 || e.size < 1 {
		return nil, fmt.Errorf("invalid embedding: %d entries of size %d", e.entries, e.size)
	}
	// Rows have a length of about one, whatever their size.
	e.table = b.table(b.Normal("weight", 1/math.Sqrt(float64(e.size)), e.entries, e.size))
	return append(in, e.size), nil
}

func (e *embedding) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if e.padding && x.Dims() == 2 {
		mask := make([]bool, len(x.Data()))
		for i, v := range x.Data() {
			mask[i] = v == float32(e.pad)
		}
		t.SetPadding(mask)
	}
	return t.Embedding(t.Param(e.table), x)
}
func (e *embedding) spec() spec {
	return spec{Type: "embedding", Entries: e.entries, Size: e.size, Padding: e.padding, Pad: e.pad}
}

// RecurrentOption changes the defaults of GRU and LSTM.
type RecurrentOption func(*recurrent)

// Bidirectional reads the sequence a second time from the end to the start, with
// weights of its own. The result has the values of both directions, so twice as
// many, and every step knows what comes before and after it. Follow it with
// MeanSteps or MaxSteps instead of LastStep, because at the last step the second
// direction has only just begun.
func Bidirectional() RecurrentOption { return func(r *recurrent) { r.both = true } }

type recurrent struct {
	lstm           bool
	hidden         int
	both           bool
	back           *recurrent // the other direction, or nil
	wx, wh, bx, bh *grad.Param
}

// GRU returns a gated recurrent unit. It reads a sequence [steps, values] step
// by step, keeps what matters in a state of hidden values and returns the
// state after every step, [steps, hidden]. Add LastStep to get one result per
// sequence, or another GRU to stack them.
func GRU(hidden int, opts ...RecurrentOption) Layer { return newRecurrent(false, hidden, opts) }

// LSTM returns a long short-term memory. It is used like GRU and has a second,
// internal state. GRU has fewer parameters, is faster and often as good.
func LSTM(hidden int, opts ...RecurrentOption) Layer { return newRecurrent(true, hidden, opts) }

func newRecurrent(lstm bool, hidden int, opts []RecurrentOption) Layer {
	r := &recurrent{lstm: lstm, hidden: hidden}
	for _, o := range opts {
		o(r)
	}
	return r
}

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
	if r.both {
		r.back = &recurrent{lstm: r.lstm, hidden: h}
		if _, err := b.Build("back", r.back, in); err != nil {
			return nil, err
		}
		return []int{in[0], 2 * h}, nil
	}
	return []int{in[0], h}, nil
}

func (r *recurrent) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	y := r.forward(t, x)
	if r.back == nil {
		return y
	}
	return t.Concat(-1, y, t.ReverseSteps(r.back.forward(t, t.ReverseSteps(x))))
}

func (r *recurrent) forward(t *grad.Tape, x *grad.Var) *grad.Var {
	wx, wh, bx, bh := t.Param(r.wx), t.Param(r.wh), t.Param(r.bx), t.Param(r.bh)
	if r.lstm {
		return t.LSTM(x, wx, wh, bx, bh)
	}
	return t.GRU(x, wx, wh, bx, bh)
}

func (r *recurrent) spec() spec {
	if r.lstm {
		return spec{Type: "lstm", Size: r.hidden, Bidirectional: r.both}
	}
	return spec{Type: "gru", Size: r.hidden, Bidirectional: r.both}
}

type conv1d struct{ conv }

// Conv1D returns a convolution over sequences [steps, values]: every filter
// looks at size neighboring steps with all their values. The result has the
// shape [steps, filters]. It takes the options Stride, Padding, NoBias, Dilation
// and PastOnly.
func Conv1D(filters, size int, opts ...ConvOption) Layer {
	c := &conv1d{conv{filters: filters, size: size, stride: 1}}
	for _, o := range opts {
		o(&c.conv)
	}
	return c
}

// spacing returns the distance between the steps of a filter.
func (c *conv1d) spacing() int { return max(c.dilation, 1) }

// reach returns how many steps before the current one a filter covers.
func (c *conv1d) reach() int { return (c.size - 1) * c.spacing() }

// border returns the steps of zeros before and after the sequence.
func (c *conv1d) border() (before, after int) {
	switch {
	case c.past:
		return c.reach(), 0
	case c.padSet:
		return c.pad, c.pad
	}
	return c.reach() / 2, c.reach() / 2
}

func (c *conv1d) Build(b *Builder, in []int) ([]int, error) {
	if c.weight != nil {
		return nil, ErrBuilt
	}
	if c.flat {
		return nil, errors.New("Flat is an option for volumes")
	}
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	if err := c.check(); err != nil {
		return nil, err
	}
	if c.groups != 0 {
		return nil, errors.New("Conv1D has no Groups")
	}
	const largest = 1 << 20
	if c.dilation < 0 || c.size > largest || c.dilation > largest {
		return nil, fmt.Errorf("invalid filters of size %d with Dilation %d", c.size, c.dilation)
	}
	if c.past && c.padSet {
		return nil, errors.New("PastOnly sets the padding itself")
	}
	if c.pad > c.reach() {
		return nil, fmt.Errorf("padding %d must be smaller than the %d steps of a filter", c.pad, c.reach()+1)
	}
	before, after := c.border()
	free := in[0] + before + after - c.reach() - 1
	if free < 0 {
		return nil, fmt.Errorf("filters over %d steps are longer than the sequence", c.reach()+1)
	}
	b.convs = append(b.convs, &c.conv)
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
	before, after := c.border()
	x = t.SpacedWindows(x, c.size, c.spacing(), c.stride, before, after)
	if c.small != nil && !t.Records() {
		return t.LinearInt8(x, c.small, bias)
	}
	return t.Linear(x, t.Param(c.weight), bias)
}

func (c *conv1d) spec() spec {
	s := c.conv.spec()
	s.Type, s.Causal = "conv1d", c.past
	if c.dilation > 1 {
		s.Dilation = c.dilation
	}
	if !c.past {
		s.Pad, _ = c.border()
	}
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

// MeanTokens returns a layer that computes the mean over all steps of a text
// that are not padding. It needs an Embedding with MarkPadding. A text without
// any token gives zeros.
func MeanTokens() Layer { return steps{"meantokens", meanTokens} }

func meanTokens(t *grad.Tape, x *grad.Var) *grad.Var {
	mask, ok := padding(t, x)
	if !ok {
		return x
	}
	n, count := x.Dim(0), x.Dim(1)
	weights, err := tensor.New(n, 1, count)
	if err != nil {
		return t.Fail(err)
	}
	for i := range n {
		row, used := mask[i*count:(i+1)*count], 0
		for _, pad := range row {
			if !pad {
				used++
			}
		}
		for k, pad := range row {
			if !pad {
				weights.Data()[i*count+k] = 1 / float32(used)
			}
		}
	}
	return t.Reshape(t.MatMul(t.Const(weights), x), n, -1)
}

// padding returns which steps of x are padding. ok is false after an error.
func padding(t *grad.Tape, x *grad.Var) (mask []bool, ok bool) {
	if t.Err() != nil {
		return nil, false
	}
	mask = t.Padding()
	if mask == nil {
		t.Fail(errors.New("nn: the padding is not known; use Embedding with MarkPadding"))
		return nil, false
	}
	if len(mask) != x.Dim(0)*x.Dim(1) {
		t.Fail(errors.New("nn: a layer after the Embedding changed the number of steps, so the padding is not known any more"))
		return nil, false
	}
	return mask, true
}

type selectSteps struct{ from, to int }

// Steps returns a layer that keeps only the steps of a sequence from (included)
// to to (excluded). Zero as to means the end.
func Steps(from, to int) Layer { return selectSteps{from, to} }

func (s selectSteps) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	to, err := stepRange(s.from, s.to, in[0])
	return []int{to - s.from, in[1]}, err
}

func (s selectSteps) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	n, steps := x.Dim(0), x.Dim(1)
	to := s.to
	if to == 0 {
		to = steps
	}
	if mask := t.Padding(); t.Err() == nil && len(mask) == n*steps {
		t.SetPadding(cutMask(mask, n, steps, s.from, to))
	}
	return t.Slice(x, 1, s.from, to)
}
func (s selectSteps) spec() spec { return spec{Type: "steps", From: s.from, To: s.to} }

// stepRange checks a range of steps and returns its end.
func stepRange(from, to, steps int) (int, error) {
	if to == 0 {
		to = steps
	}
	if from < 0 || to > steps || from >= to {
		return 0, fmt.Errorf("steps %d to %d do not exist in %d steps", from, to, steps)
	}
	return to, nil
}

// cutMask returns the values of some steps of a mask for n samples.
func cutMask(mask []bool, n, steps, from, to int) []bool {
	out := make([]bool, 0, n*(to-from))
	for i := range n {
		out = append(out, mask[i*steps+from:i*steps+to]...)
	}
	return out
}

func (s steps) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 2 {
		return nil, errSequence(in)
	}
	return in[1:], nil
}
func (s steps) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return s.f(t, x) }
func (s steps) spec() spec                                  { return spec{Type: s.name} }
