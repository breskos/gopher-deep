package nn

import (
	"errors"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

var (
	// ErrNoStepper is returned by NewStepper for networks that cannot work step
	// by step, because a layer needs to see the whole sequence.
	ErrNoStepper = errors.New("nn: the network cannot work step by step")
	// ErrFull is returned by Stepper.Step if a network with Positions has read as
	// many steps as its input has. Call Reset.
	ErrFull = errors.New("nn: the network has no positions for more steps")
)

// Stepper runs a network for sequences one step at a time and remembers what it
// needs of the earlier ones: the state of GRU and LSTM, the last inputs of
// Conv1D, the keys and values of Attention. So a new step costs little, however many came before. Use it to
// write texts or to follow a stream of measurements. The results are those of
// Predict for the same step, except for rounding errors.
//
// It must not be used by several goroutines at the same time; create one per
// goroutine.
type Stepper struct {
	n      *Network
	tape   *grad.Tape
	shape  []int // of one step with batch and step dimensions
	steps  int
	memory map[Layer][][]float32
	sums   []float64 // of MeanSteps or MaxSteps
}

// NewStepper returns a Stepper for a network whose steps do not depend on later
// ones: Embedding, Positions, Dense, activations, Dropout, LayerNorm, RMSNorm, SwiGLU, Normalize, GRU, LSTM,
// Attention with Causal and Conv1D with PastOnly, also inside Sequential,
// Residual, Skip and Parallel. LastStep, MeanSteps and MaxSteps are possible,
// too, with layers behind them that need no sequence: they give the result for
// all steps so far.
//
// All these layers but Attention and Positions need the same memory and time
// for every step, so they can follow a stream that never ends.
func (n *Network) NewStepper() (*Stepper, error) {
	if len(n.input) > 2 {
		return nil, fmt.Errorf("%w: it does not read sequences", ErrNoStepper)
	}
	for i, l := range n.body.layers {
		if s, ok := l.(steps); ok && s.name != "meantokens" && i > 0 {
			// The steps so far are the sequence. What follows has no steps.
			for _, l := range n.body.layers[i+1:] {
				if !stepwise(l) || remembers(l) {
					return nil, fmt.Errorf("%w: %s", ErrNoStepper, layerName(l))
				}
			}
			break
		}
		if !stepwise(l) {
			return nil, fmt.Errorf("%w: %s", ErrNoStepper, layerName(l))
		}
	}
	return &Stepper{
		n: n, tape: grad.NewTape(grad.NoGrad()), memory: map[Layer][][]float32{},
		shape: append([]int{1, 1}, n.input[1:]...),
	}, nil
}

// inner returns the layers inside a block, or nil.
func inner(l Layer) []Layer {
	switch l := l.(type) {
	case *sequential:
		return l.layers
	case *residual:
		if l.shortcut != nil {
			return []Layer{l.body, l.shortcut}
		}
		return l.body.layers
	case *skip:
		return l.body.layers
	case *parallel:
		return l.branches
	}
	return nil
}

// stepwise reports whether a layer computes a step without the later ones.
func stepwise(l Layer) bool {
	if layers := inner(l); layers != nil {
		return !slices.ContainsFunc(layers, func(l Layer) bool { return !stepwise(l) })
	}
	switch l := l.(type) {
	case *dense, activation, leaky, dropout, *layerNorm, *rmsNorm, *swiGLU, *embedding, *positions, normalize:
		return true
	case *recurrent:
		return !l.both
	case *batchNorm:
		return l.steps
	case *attention:
		return l.causal && !l.ignorePadding && !l.cross
	case *conv1d:
		return l.past && l.stride == 1
	}
	return false
}

// remembers reports whether a layer depends on the earlier steps or the
// position.
func remembers(l Layer) bool {
	switch l.(type) {
	case *recurrent, *attention, *positions, *embedding, *conv1d:
		return true
	}
	return slices.ContainsFunc(inner(l), remembers)
}

// Reset forgets all steps. The next one is the first of a new sequence.
func (s *Stepper) Reset() {
	s.steps = 0
	for _, m := range s.memory {
		for i := range m {
			m[i] = m[i][:0]
		}
	}
}

// Len returns the number of steps since the start or the last Reset.
func (s *Stepper) Len() int { return s.steps }

// Step reads the next step, one token number or the values of one step, and
// returns the raw outputs for it. The slice is overwritten by the next call.
func (s *Stepper) Step(values ...float32) ([]float32, error) {
	x, err := tensor.FromSlice(values, s.shape...)
	if err != nil {
		return nil, fmt.Errorf("%w: a step has the shape %v, got %d values", ErrShape, s.shape[2:], len(values))
	}
	s.tape.Reset()
	y := s.tape.Const(x)
	for _, l := range s.n.body.layers {
		if l, ok := l.(steps); ok {
			y = s.summary(l, y)
			continue
		}
		y = s.run(l, y)
	}
	if err := s.tape.Err(); err != nil {
		// Some layers may have remembered this step already.
		s.Reset()
		return nil, err
	}
	s.steps++
	return y.Data(), nil
}

// run computes one step of a layer.
func (s *Stepper) run(l Layer, x *grad.Var) *grad.Var {
	t := s.tape
	if t.Err() != nil {
		return x
	}
	switch l := l.(type) {
	case *sequential:
		for _, l := range l.layers {
			x = s.run(l, x)
		}
		return x
	case *residual:
		y := s.run(l.body, x)
		if l.shortcut != nil {
			x = s.run(l.shortcut, x)
		}
		return t.Add(x, y)
	case *skip:
		return t.Concat(-1, x, s.run(l.body, x))
	case *parallel:
		out := make([]*grad.Var, len(l.branches))
		for i, b := range l.branches {
			out[i] = s.run(b, x)
		}
		return t.Concat(-1, out...)
	case *positions:
		if s.steps >= l.table.Value.Dim(0) {
			return t.Fail(ErrFull)
		}
		return t.Add(x, t.Slice(t.Param(l.table), 0, s.steps, s.steps+1))
	case *attention:
		q, k, v := l.query.Forward(t, x), l.key.Forward(t, x), l.value.Forward(t, x)
		if l.rotary {
			q, k = l.turn(t, q, k, s.steps)
		}
		return l.output.Forward(t, t.AttentionWith(q, s.append(l, 0, k), s.append(l, 1, v), grad.AttentionConfig{Heads: l.heads, KeyHeads: l.keyHeads}))
	case *recurrent:
		return s.recurrent(l, x)
	case *conv1d:
		return s.convolve(l, x)
	}
	return l.Forward(t, x)
}

// slots returns the memory of a layer with n parts.
func (s *Stepper) slots(l Layer, n int) [][]float32 {
	m := s.memory[l]
	if m == nil {
		m = make([][]float32, n)
		s.memory[l] = m
	}
	return m
}

// append remembers the step x and returns all steps so far.
func (s *Stepper) append(l Layer, slot int, x *grad.Var) *grad.Var {
	if s.tape.Err() != nil {
		return x
	}
	m := s.slots(l, 2)
	m[slot] = append(m[slot], x.Data()...)
	size := x.Dim(-1)
	return s.constant(m[slot], 1, len(m[slot])/size, size)
}

func (s *Stepper) constant(v []float32, shape ...int) *grad.Var {
	x, err := tensor.FromSlice(v, shape...)
	if err != nil {
		return s.tape.Fail(err)
	}
	return s.tape.Const(x)
}

// convolve keeps as many inputs as the filters of l cover, the oldest first.
func (s *Stepper) convolve(l *conv1d, x *grad.Var) *grad.Var {
	t, size := s.tape, x.Dim(-1)
	m, keep := s.slots(l, 1), l.reach()*size
	if len(m[0]) == 0 {
		m[0] = append(m[0], make([]float32, keep)...) // zeros before the first step
	}
	m[0] = append(m[0], x.Data()...)
	y := t.SpacedWindows(s.constant(m[0], 1, l.reach()+1, size), l.size, l.spacing(), 1, 0, 0)
	copy(m[0], m[0][size:])
	m[0] = m[0][:keep]
	var bias *grad.Var
	if l.bias != nil {
		bias = t.Param(l.bias)
	}
	return t.Linear(y, t.Param(l.weight), bias)
}

// summary returns the mean or the largest values of all steps so far.
func (s *Stepper) summary(l steps, x *grad.Var) *grad.Var {
	if l.name == "laststep" || s.tape.Err() != nil {
		return x
	}
	if s.sums == nil {
		s.sums = make([]float64, len(x.Data()))
	}
	y := make([]float32, len(x.Data()))
	for i, v := range x.Data() {
		switch {
		case s.steps == 0:
			s.sums[i] = float64(v)
		case l.name == "maxsteps":
			s.sums[i] = max(s.sums[i], float64(v))
		default:
			s.sums[i] += float64(v)
		}
		y[i] = float32(s.sums[i])
		if l.name == "meansteps" {
			y[i] = float32(s.sums[i] / float64(s.steps+1))
		}
	}
	return s.constant(y, x.Shape()...)
}

// recurrent computes the next state of a GRU or LSTM with the formulas of the
// kernels.
func (s *Stepper) recurrent(r *recurrent, x *grad.Var) *grad.Var {
	t, h := s.tape, r.hidden
	m := s.slots(r, 2)
	for i := range m {
		if len(m[i]) == 0 { // a new sequence
			m[i] = append(m[i], make([]float32, h)...)
		}
	}
	state := s.constant(m[0], 1, 1, h)
	fromX := t.Linear(x, t.Param(r.wx), t.Param(r.bx))
	fromH := t.Linear(state, t.Param(r.wh), t.Param(r.bh))
	gate := func(i int, v *grad.Var) *grad.Var { return t.Slice(v, 2, i*h, (i+1)*h) }
	open := func(i int) *grad.Var { return t.Sigmoid(t.Add(gate(i, fromX), gate(i, fromH))) }
	var next *grad.Var
	if r.lstm {
		cell := t.Add(t.Mul(open(1), s.constant(m[1], 1, 1, h)), t.Mul(open(0), t.Tanh(t.Add(gate(2, fromX), gate(2, fromH)))))
		next = t.Mul(open(3), t.Tanh(cell))
		if t.Err() == nil {
			defer copy(m[1], cell.Data())
		}
	} else {
		reset, keep := open(0), open(1)
		value := t.Tanh(t.Add(gate(2, fromX), t.Mul(reset, gate(2, fromH))))
		next = t.Add(value, t.Mul(keep, t.Sub(state, value)))
	}
	if t.Err() == nil {
		copy(m[0], next.Data())
	}
	return next
}
