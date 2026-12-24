package grad

import (
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Links tells for every node of a batch of graphs from which nodes it gets
// messages, see Tape.SetLinks.
type Links struct {
	// Count is the largest number of links of a node.
	Count int
	// From holds [samples, nodes, Count] numbers of nodes in the same sample, or -1
	// where a node has fewer links.
	From []int32
	// Values describe the links, Size values each: [samples, nodes, Count, Size]. Size
	// may be 0.
	Values []float32
	Size   int
}

// SetLinks tells the layers that follow how the steps of a batch
// [samples, nodes, values] are connected. nil means not at all.
func (t *Tape) SetLinks(links *Links) { t.links = links }

// Links returns the value of SetLinks since the last Reset.
func (t *Tape) Links() *Links { return t.links }

// part returns the links of the samples from lo to hi of n.
func (l *Links) part(lo, hi, n int) *Links {
	if l == nil || len(l.From)%n != 0 || len(l.Values)%n != 0 {
		return l
	}
	k, v := len(l.From)/n, len(l.Values)/n
	return &Links{Count: l.Count, From: l.From[lo*k : hi*k], Values: l.Values[lo*v : hi*v], Size: l.Size}
}

// Gathering is a way to put the messages of several nodes together.
type Gathering int

// The ways of Gather.
const (
	MeanOfLinks Gathering = iota
	SumOfLinks
	MaxOfLinks
)

// linked checks x [samples, nodes, values] and the links on the tape.
func (t *Tape) linked(op string, x *Var) (l *Links, ok bool) {
	if !t.ready(op, x) {
		return nil, false
	}
	l = t.links
	if l == nil {
		t.fail(op, ErrValue, "the links are not known, see SetLinks")
		return nil, false
	}
	if len(x.shape) != 3 || l.Count < 1 || l.Size < 0 || len(l.From) != x.shape[0]*x.shape[1]*l.Count || len(l.Values) != len(l.From)*l.Size ||
		slices.ContainsFunc(l.From, func(j int32) bool { return int(j) >= x.shape[1] }) {
		t.fail(op, ErrShape, "%d links with %d values for %v", len(l.From), len(l.Values), x.shape)
		return nil, false
	}
	return l, true
}

// Gather puts together for every node the values of the nodes that are linked to it.
// x is [samples, nodes, values]. A node without links gets zeros. If gate
// [values, Links.Size] is not nil, the values that come over a link are multiplied by
// 1 + gate·(values of the link), so the kind of a link matters.
func (t *Tape) Gather(x, gate *Var, how Gathering) *Var {
	l, ok := t.linked("Gather", x)
	if !ok || gate != nil && !t.ready("Gather", gate) {
		return t.failed()
	}
	values := x.shape[2]
	inputs := []*Var{x}
	if gate != nil {
		if l.Size == 0 || !slices.Equal(gate.shape, []int{values, l.Size}) {
			return t.fail("Gather", ErrShape, "gate %v for %d values and links with %d", gate.shape, values, l.Size)
		}
		inputs = append(inputs, gate)
	}
	y := t.result(x.shape, inputs...)
	t.work += int64(len(l.From)) * int64(values) * int64(1+l.Size)
	var chosen []int32 // by the maximum: the link of every result, or -1
	if how == MaxOfLinks && y.grad != nil {
		chosen = make([]int32, len(y.data))
		for i := range chosen {
			chosen[i] = -1
		}
	}
	message := t.buffer(values)
	perSample := x.shape[1]
	source := func(k int) int { // the first value of the node at the other end of link k
		return (k/l.Count/perSample*perSample + int(l.From[k])) * values
	}
	// factors computes 1 + gate·(values of link k).
	factors := func(dst []float32, k int) {
		about := part(l.Values, k, l.Size)
		for v := range dst {
			f := float32(1)
			for e, w := range part(gate.data, v, l.Size) {
				f += w * about[e]
			}
			dst[v] = f
		}
	}
	count := func(node int) (n int) {
		for _, j := range l.From[node*l.Count : (node+1)*l.Count] {
			if j >= 0 {
				n++
			}
		}
		return n
	}
	for node := range len(x.data) / values {
		out, first := part(y.data, node, values), true
		scale := float32(1)
		if how == MeanOfLinks {
			scale = 1 / float32(max(count(node), 1))
		}
		for k := node * l.Count; k < (node+1)*l.Count; k++ {
			if l.From[k] < 0 {
				continue
			}
			in := x.data[source(k):][:values]
			if gate != nil {
				factors(message, k)
				for v, f := range message {
					message[v] = f * in[v]
				}
				in = message
			}
			if how != MaxOfLinks {
				kernels.Axpy(scale, in, out)
				continue
			}
			for v, m := range in {
				if first || m > out[v] {
					out[v] = m
					if chosen != nil {
						chosen[node*values+v] = int32(k)
					}
				}
			}
			first = false
		}
	}
	t.release(message)
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		factor := t.buffer(values)
		for i := range factor {
			factor[i] = 1
		}
		// back passes the gradient g of value v of the message over link k on.
		back := func(k, v int, g float32) {
			at := source(k) + v
			if x.grad != nil {
				x.grad[at] += g * factor[v]
			}
			if gate != nil && gate.grad != nil {
				kernels.Axpy(g*x.data[at], part(l.Values, k, l.Size), part(gate.grad, v, l.Size))
			}
		}
		for node := range len(x.data) / values {
			gy := part(y.grad, node, values)
			scale := float32(1)
			if how == MeanOfLinks {
				scale = 1 / float32(max(count(node), 1))
			}
			for k := node * l.Count; k < (node+1)*l.Count; k++ {
				if l.From[k] < 0 {
					continue
				}
				if gate == nil && how != MaxOfLinks {
					kernels.Axpy(scale, gy, x.grad[source(k):][:values])
					continue
				}
				if gate != nil {
					factors(factor, k)
				}
				for v, g := range gy {
					if how != MaxOfLinks || chosen[node*values+v] == int32(k) {
						back(k, v, g*scale)
					}
				}
			}
		}
		t.release(factor)
	})
}

// LinkAttention lets every node look at itself and at the nodes that are linked to
// it, and returns the mean of the values v, weighted by how well the keys k fit the
// queries q, all [samples, nodes, size]. The heads work independently with size/heads
// values each. bias is added to the scores of the links: [samples, nodes,
// links·heads], or nil.
func (t *Tape) LinkAttention(q, k, v, bias *Var, heads int) *Var {
	l, ok := t.linked("LinkAttention", q)
	if !ok || !t.ready("LinkAttention", k, v) || bias != nil && !t.ready("LinkAttention", bias) {
		return t.failed()
	}
	if !slices.Equal(q.shape, k.shape) || !slices.Equal(q.shape, v.shape) {
		return t.fail("LinkAttention", ErrShape, "queries %v, keys %v, values %v", q.shape, k.shape, v.shape)
	}
	size := q.shape[2]
	if heads < 1 || size%heads != 0 {
		return t.fail("LinkAttention", ErrValue, "%d values cannot be divided among %d heads", size, heads)
	}
	inputs := []*Var{q, k, v}
	if bias != nil {
		if len(bias.data) != len(l.From)*heads {
			return t.fail("LinkAttention", ErrShape, "bias %v for %d links and %d heads", bias.shape, l.Count, heads)
		}
		inputs = append(inputs, bias)
	}
	y := t.result(q.shape, inputs...)
	t.work += 2 * int64(len(l.From)+len(q.data)/size) * int64(size)
	d, perSample, nodes := size/heads, q.shape[1], len(q.data)/size
	scale := float32(1 / math.Sqrt(float64(d)))
	wide := l.Count + 1 // the node itself, then its links
	weights := t.buffer(nodes * heads * wide)
	// other returns the node at place c, or -1.
	other := func(node, c int) int {
		if c == 0 {
			return node
		}
		if j := l.From[node*l.Count+c-1]; j >= 0 {
			return node/perSample*perSample + int(j)
		}
		return -1
	}
	for node := range nodes {
		for h := range heads {
			row := part(weights, node*heads+h, wide)
			query := part(q.data, node*heads+h, d)
			top := float32(math.Inf(-1))
			for c := range row {
				j := other(node, c)
				if j < 0 {
					continue
				}
				s := dot(query, part(k.data, j*heads+h, d)) * scale
				if c > 0 && bias != nil {
					s += bias.data[(node*l.Count+c-1)*heads+h]
				}
				row[c], top = s, max(top, s)
			}
			var sum float32
			for c := range row {
				if other(node, c) >= 0 {
					row[c] = float32(math.Exp(float64(row[c] - top)))
					sum += row[c]
				}
			}
			out := part(y.data, node*heads+h, d)
			for c := range row {
				if j := other(node, c); j >= 0 {
					row[c] /= sum
					kernels.Axpy(row[c], part(v.data, j*heads+h, d), out)
				}
			}
		}
	}
	if y.grad == nil {
		t.release(weights)
		return y
	}
	return t.record(y, func() {
		scores := t.buffer(wide)
		for node := range nodes {
			for h := range heads {
				row, gy := part(weights, node*heads+h, wide), part(y.grad, node*heads+h, d)
				var mean float32
				for c, w := range row {
					if j := other(node, c); j >= 0 {
						scores[c] = dot(gy, part(v.data, j*heads+h, d))
						mean += w * scores[c]
						if v.grad != nil {
							kernels.Axpy(w, gy, part(v.grad, j*heads+h, d))
						}
					}
				}
				for c, w := range row {
					j := other(node, c)
					if j < 0 {
						continue
					}
					g := w * (scores[c] - mean)
					if q.grad != nil {
						kernels.Axpy(g*scale, part(k.data, j*heads+h, d), part(q.grad, node*heads+h, d))
					}
					if k.grad != nil {
						kernels.Axpy(g*scale, part(q.data, node*heads+h, d), part(k.grad, j*heads+h, d))
					}
					if c > 0 && bias != nil && bias.grad != nil {
						bias.grad[(node*l.Count+c-1)*heads+h] += g
					}
				}
			}
		}
		t.release(scores)
		t.release(weights)
	})
}

func dot(a, b []float32) (s float32) {
	for i, v := range a {
		s += v * b[i]
	}
	return s
}
