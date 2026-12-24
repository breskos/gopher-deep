package language

import (
	"fmt"
	"regexp"
	"strconv"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// experts replace the dense part of a block in models such as Mixtral and Qwen 3 with
// experts: a router chooses a few dense parts for every token, and their results are mixed.
// Only those few compute, so a model with many weights is as fast as a small one.
type experts struct {
	router         *tensor.Tensor // [width, experts]
	gate, up, down []*grad.PackedWeights
	used           int  // per token
	norm           bool // the weights of the chosen experts add up to 1
	// shared computes for every token (Qwen 2 with experts), weighted by the sigmoid
	// of sharedGate [width, 1]. nil without.
	shared     *[3]*grad.PackedWeights
	sharedGate *tensor.Tensor
}

// expertPart is the name of the weights of one expert, which GGUF keeps in one tensor of all
// experts.
var expertPart = regexp.MustCompile(`^blk\.(\d+)\.(ffn_gate|ffn_up|ffn_down)\.e(\d+)\.weight$`)

func expertName(block int, kind string, e int) string {
	return fmt.Sprintf("blk.%d.%s.e%d.weight", block, kind, e)
}

// part splits a name of an expert.
func part(name string) (block, kind string, e int, ok bool) {
	m := expertPart.FindStringSubmatch(name)
	if m == nil {
		return "", "", 0, false
	}
	e, err := strconv.Atoi(m[3])
	return m[1], m[2], e, err == nil
}

// matrix reads the weights [out, in] of a layer as they are and returns them turned, [in, out].
func (l *loader) matrix(name string, out, in int) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	shape, _, ok := l.shape(name)
	if len(shape) == 1 && out == 1 { // the gate of the shared expert in GGUF
		shape = []int{1, shape[0]}
	}
	if !ok || len(shape) != 2 || shape[0] != out || shape[1] != in {
		l.err = fmt.Errorf("%w: %s has shape %v, not [%d %d]", ErrModel, name, shape, out, in)
		return nil
	}
	b, err := l.rows(name, 0, out, nil)
	x := make([]float32, out*in)
	if err == nil {
		err = l.decode(name, b, x)
	}
	y, e := tensor.New(in, out)
	if err = firstError(err, e); err != nil {
		l.err = err
		return nil
	}
	for o := range out {
		for i := range in {
			y.Data()[i*out+o] = x[o*in+i]
		}
	}
	l.weights, l.bytes = l.weights+out*in, l.bytes+4*out*in
	return y
}

func firstError(errs ...error) error {
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// experts reads the experts of block i.
func (l *loader) experts(i int) *experts {
	name := func(s string) string { return fmt.Sprintf("blk.%d.%s.weight", i, s) }
	e := &experts{used: l.used, norm: l.normTop, router: l.matrix(name("ffn_gate_inp"), l.count, l.width)}
	shape, _, ok := l.shape(expertName(i, "ffn_up", 0))
	if l.err == nil && (!ok || len(shape) != 2) {
		l.err = fmt.Errorf("%w: no %s", ErrModel, expertName(i, "ffn_up", 0))
	}
	if l.err != nil {
		return nil
	}
	hidden := shape[0]
	for k := range l.count {
		e.gate = append(e.gate, l.packed(expertName(i, "ffn_gate", k), hidden, l.width, 0))
		e.up = append(e.up, l.packed(expertName(i, "ffn_up", k), hidden, l.width, 0))
		e.down = append(e.down, l.packed(expertName(i, "ffn_down", k), l.width, hidden, 0))
	}
	if shape, _, ok := l.shape(name("ffn_up_shexp")); ok && len(shape) == 2 {
		e.shared = &[3]*grad.PackedWeights{
			l.packed(name("ffn_gate_shexp"), shape[0], l.width, 0), l.packed(name("ffn_up_shexp"), shape[0], l.width, 0),
			l.packed(name("ffn_down_shexp"), l.width, shape[0], 0),
		}
		e.sharedGate = l.matrix(name("ffn_gate_inp_shexp"), 1, l.width)
	}
	return e
}

// feed computes a dense part with a gate.
func feed(t *grad.Tape, gate, up, down *grad.PackedWeights, x *grad.Var) *grad.Var {
	return t.LinearPacked(t.Mul(t.SiLU(t.LinearPacked(x, gate, nil)), t.LinearPacked(x, up, nil)), down, nil)
}

// mixture computes the experts for the values h [..., width]. Every expert computes the
// tokens that chose it at once.
func (m *Model) mixture(t *grad.Tape, e *experts, h *grad.Var) *grad.Var {
	if t.Err() != nil {
		return h
	}
	shape := h.Shape()
	width := shape[len(shape)-1]
	x := t.Reshape(h, -1, width)
	tokens := x.Shape()[0]
	weights, chosen := t.TopK(t.Softmax(t.MatMul(x, t.Const(e.router))), e.used)
	if e.norm { // w/sum(w)
		weights = t.Softmax(t.Log(weights))
	}
	if t.Err() != nil {
		return h
	}
	// The results of all experts are joined, expert by expert; slot tells where the result
	// for every token and choice is.
	rows := make([][]int, len(e.gate))
	for i, k := range chosen {
		rows[k] = append(rows[k], i/e.used)
	}
	first, at := make([]int, len(rows)), 0
	for k, r := range rows {
		first[k], at = at, at+len(r)
	}
	slot := make([]int, len(chosen))
	for i, k := range chosen {
		slot[i], first[k] = first[k], first[k]+1
	}
	var parts []*grad.Var
	for k, r := range rows {
		if len(r) > 0 {
			parts = append(parts, feed(t, e.gate[k], e.up[k], e.down[k], t.Select(x, 0, r...)))
		}
	}
	y := t.Reshape(t.Select(t.Concat(0, parts...), 0, slot...), tokens, e.used, width)
	out := t.Reshape(t.MatMul(t.Reshape(weights, tokens, 1, e.used), y), tokens, width)
	if e.shared != nil {
		s := feed(t, e.shared[0], e.shared[1], e.shared[2], x)
		gate := t.Reshape(t.Sigmoid(t.MatMul(x, t.Const(e.sharedGate))), tokens, 1, 1)
		out = t.Add(out, t.Reshape(t.MatMul(gate, t.Reshape(s, tokens, 1, width)), tokens, width))
	}
	return t.Reshape(out, shape...)
}
