package nn

import (
	"errors"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

type linked struct {
	links, about int
	body         *sequential
}

// Linked is the first layer of a network for graphs: things and the links between
// them, such as atoms and bonds or people and friendships. The layers inside get the
// nodes as a sequence [nodes, values]; Message and LinkAttention let every node read
// those that are linked to it.
//
// A sample is [nodes, values + links·(1+about)]. Behind the values of a node stand the
// numbers of up to links nodes that it reads, counted from 1, and 0 where there are
// fewer. Then follow about values for each of these links, for example the kind of a
// bond. -1 as the first number marks a node that does not exist, because the graph is
// smaller than others; MeanTokens leaves it out. Package graphs creates such samples.
func Linked(links, about int, layers ...Layer) Layer {
	return &linked{links, about, &sequential{layers: slices.Clone(layers)}}
}

func (l *linked) Build(b *Builder, in []int) ([]int, error) {
	if l.links < 1 || l.about < 0 || l.links > 1<<16 || l.about > 1<<16 {
		return nil, fmt.Errorf("invalid number of links %d or of their values %d", l.links, l.about)
	}
	values := 0
	if len(in) == 2 {
		values = in[1] - l.links*(1+l.about)
	}
	if values < 1 {
		return nil, fmt.Errorf("needs [nodes, values + %d·(1+%d)], got %v", l.links, l.about, in)
	}
	links, about := b.links, b.linkValues
	b.links, b.linkValues = l.links, l.about
	defer func() { b.links, b.linkValues = links, about }()
	return b.Build("body", l.body, []int{in[0], values})
}

func (l *linked) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if t.Err() != nil {
		return x
	}
	n, nodes, wide := x.Dim(0), x.Dim(1), x.Dim(2)
	values := wide - l.links*(1+l.about)
	links := &grad.Links{Count: l.links, From: make([]int32, n*nodes*l.links), Values: make([]float32, n*nodes*l.links*l.about), Size: l.about}
	missing := make([]bool, n*nodes)
	for i := range missing {
		row := x.Data()[i*wide+values : (i+1)*wide]
		missing[i] = row[0] < 0
		for k, v := range row[:l.links] {
			if !(v >= -1 && v <= float32(nodes)) || v != float32(int(v)) {
				return t.Fail(fmt.Errorf("nn: node %v of %d does not exist", v, nodes))
			}
			links.From[i*l.links+k] = max(int32(v)-1, -1)
		}
		copy(links.Values[i*l.links*l.about:], row[l.links:])
	}
	outer, padding := t.Links(), t.Padding()
	t.SetLinks(links)
	t.SetPadding(missing)
	y := l.body.Forward(t, t.Slice(x, 2, 0, values))
	t.SetLinks(outer)
	t.SetPadding(padding)
	return y
}

func (l *linked) spec() spec {
	return spec{Type: "linked", Entries: l.links, Size: l.about, Layers: specsOf(l.body.layers)}
}

// MessageOption changes the defaults of Message.
type MessageOption func(*message)

// SumLinks adds up what a node reads instead of computing the mean. The result also
// tells how many links there are.
func SumLinks() MessageOption { return func(m *message) { m.how = grad.SumOfLinks } }

// MaxLinks takes the largest of all values that a node reads.
func MaxLinks() MessageOption { return func(m *message) { m.how = grad.MaxOfLinks } }

type message struct {
	size               int
	how                grad.Gathering
	weight, bias, gate *grad.Param
	links              int
}

// Message returns a layer for graphs, inside Linked. Every node reads the values of
// the nodes that are linked to it, takes their mean and mixes it with its own values:
// size results per node, [nodes, size]. The values of the links decide how much of
// each value arrives. After k such layers, a node knows about all nodes that are k
// links away.
func Message(size int, opts ...MessageOption) Layer {
	m := &message{size: size}
	for _, o := range opts {
		o(m)
	}
	return m
}

var errLinked = errors.New("this layer only works inside Linked, with [nodes, values]")

func (m *message) Build(b *Builder, in []int) ([]int, error) {
	if m.weight != nil {
		return nil, ErrBuilt
	}
	if b.links == 0 || len(in) != 2 {
		return nil, errLinked
	}
	if m.size < 1 {
		return nil, fmt.Errorf("invalid size %d", m.size)
	}
	m.links = b.linkValues
	wide := 2*in[1] + m.links
	m.weight, m.bias = b.Weights("weight", wide, m.size, m.size, wide), b.Constant("bias", 0, m.size)
	if m.links > 0 {
		m.gate = b.Weights("gate", m.links, in[1], in[1], m.links)
	}
	return []int{in[0], m.size}, nil
}

func (m *message) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if m.gate == nil {
		return t.Linear(t.Concat(2, x, t.Gather(x, nil, m.how)), t.Param(m.weight), t.Param(m.bias))
	}
	read := t.Gather(x, t.Param(m.gate), m.how)
	if t.Err() != nil {
		return read
	}
	about, err := aboutLinks(t.Links(), x.Shape(), m.how)
	if err != nil {
		return t.Fail(err)
	}
	return t.Linear(t.Concat(2, x, read, t.Const(about)), t.Param(m.weight), t.Param(m.bias))
}

// aboutLinks puts together the values of all links of every node.
func aboutLinks(l *grad.Links, nodes []int, how grad.Gathering) (*tensor.Tensor, error) {
	out, err := tensor.New(nodes[0], nodes[1], l.Size)
	if err != nil {
		return nil, err
	}
	for i := range nodes[0] * nodes[1] {
		row, count := out.Data()[i*l.Size:(i+1)*l.Size], 0
		for k := i * l.Count; k < (i+1)*l.Count; k++ {
			if l.From[k] < 0 {
				continue
			}
			for e, v := range l.Values[k*l.Size : (k+1)*l.Size] {
				if how == grad.MaxOfLinks && (count == 0 || v > row[e]) {
					row[e] = v
				} else if how != grad.MaxOfLinks {
					row[e] += v
				}
			}
			count++
		}
		if how == grad.MeanOfLinks && count > 1 {
			for e := range row {
				row[e] /= float32(count)
			}
		}
	}
	return out, nil
}

func (m *message) spec() spec { return spec{Type: "message", Size: m.size, Gather: int(m.how)} }

type linkAttention struct {
	heads                     int
	query, key, value, output *dense
	bias                      *dense // nil if links have no values
}

// LinkAttention returns a layer for graphs, inside Linked. Like Message, it lets every
// node read the nodes that are linked to it, but the node decides which of them
// matter. heads is the number of independent decisions; the number of values must be a
// multiple of it and stays the same. Put it into a Residual block.
func LinkAttention(heads int) Layer { return &linkAttention{heads: heads} }

func (a *linkAttention) Build(b *Builder, in []int) ([]int, error) {
	if a.query != nil {
		return nil, ErrBuilt
	}
	if b.links == 0 || len(in) != 2 {
		return nil, errLinked
	}
	if a.heads < 1 || in[1]%a.heads != 0 {
		return nil, fmt.Errorf("%d values cannot be divided among %d heads", in[1], a.heads)
	}
	part := func(name string, from, size int) *dense {
		d := &dense{outputs: size}
		if _, err := b.Build(name, d, []int{from}); err != nil && b.err == nil {
			b.err = err
		}
		return d
	}
	a.query, a.key, a.value = part("query", in[1], in[1]), part("key", in[1], in[1]), part("value", in[1], in[1])
	a.output = part("output", in[1], in[1])
	if b.linkValues > 0 {
		a.bias = part("links", b.linkValues, a.heads)
	}
	return in, nil
}

func (a *linkAttention) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	var bias *grad.Var
	if l := t.Links(); a.bias != nil && l != nil {
		about, err := tensor.FromSlice(l.Values, len(l.From), l.Size)
		if err != nil {
			return t.Fail(err)
		}
		bias = a.bias.Forward(t, t.Const(about))
	}
	return a.output.Forward(t, t.LinkAttention(a.query.Forward(t, x), a.key.Forward(t, x), a.value.Forward(t, x), bias, a.heads))
}

func (a *linkAttention) spec() spec { return spec{Type: "linkattention", Heads: a.heads} }
