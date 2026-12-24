package nn

import (
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// chain returns the graph 1-2-3 and a missing node, with one value per link.
func chain(t *testing.T) *tensor.Tensor {
	t.Helper()
	x, err := tensor.FromSlice([]float32{
		1, 5, 2, 0, 0.5, 0,
		2, 6, 1, 3, 0.5, 1,
		3, 7, 2, 0, 1, 0,
		0, 0, -1, 0, 0, 0,
	}, 4, 6)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func TestLinked(t *testing.T) {
	in := []int{4, 6}
	for name, c := range map[string]struct {
		layers []Layer
		want   []int
		params int
	}{
		"mean":      {[]Layer{Message(3)}, []int{4, 3}, 3*5 + 3 + 2},
		"sum":       {[]Layer{Message(3, SumLinks()), MeanTokens()}, []int{3}, 3*5 + 3 + 2},
		"max":       {[]Layer{Message(3, MaxLinks())}, []int{4, 3}, 3*5 + 3 + 2},
		"attention": {[]Layer{Dense(4), Residual(LinkAttention(2)), Steps(0, 1)}, []int{1, 4}, 12 + 4*20 + 4},
		"recompute": {[]Layer{Recompute(Message(3), Tanh()), MeanTokens()}, []int{3}, 3*5 + 3 + 2},
	} {
		n := mustNew(t, in, Linked(2, 1, c.layers...))
		if !slices.Equal(n.Output(), c.want) || n.NumParams() != c.params {
			t.Errorf("%s: %v with %d parameters, want %v with %d", name, n.Output(), n.NumParams(), c.want, c.params)
		}
		want, err := n.Predict(chain(t))
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		arch, err := n.Architecture()
		if err != nil {
			t.Fatal(err)
		}
		i := 0
		m, err := Restore(arch, func(string, []int) ([]float32, error) { i++; return n.Params()[i-1].Value.Data(), nil })
		if err != nil {
			t.Fatal(name, err)
		}
		if got, err := m.Predict(chain(t)); err != nil || !slices.Equal(got, want) {
			t.Errorf("%s: another result after saving (%v)", name, err)
		}
	}
	// Without values of the links, and what a node hears from others.
	n := mustNew(t, []int{4, 4}, Linked(2, 0, Message(1, SumLinks())))
	copy(n.Params()[0].Value.Data(), []float32{0, 0, 1, 10})
	x, err := tensor.FromSlice([]float32{1, 5, 2, 0, 2, 6, 1, 3, 3, 7, 2, 0, 0, 0, -1, 0}, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := n.Predict(x); err != nil || !slices.Equal(got, []float32{62, 124, 62, 0}) {
		t.Errorf("got %v, %v", got, err)
	}
	x.Data()[2] = 5
	if _, err := n.Predict(x); err == nil || !strings.Contains(err.Error(), "does not exist") {
		t.Errorf("got %v", err)
	}
	// The mean of the values of the links.
	links := &grad.Links{Count: 2, From: []int32{0, 0, -1, 0}, Values: []float32{1, 3, 9, 4}, Size: 1}
	for how, want := range map[grad.Gathering][]float32{grad.MeanOfLinks: {2, 4}, grad.SumOfLinks: {4, 4}, grad.MaxOfLinks: {3, 4}} {
		if got, err := aboutLinks(links, []int{1, 2}, how); err != nil || !slices.Equal(got.Data(), want) {
			t.Errorf("way %d: got %v, want %v", how, got.Data(), want)
		}
	}
	if _, err := aboutLinks(links, []int{0, 2}, 0); err == nil {
		t.Error("no samples")
	}
}

func TestLinkedErrors(t *testing.T) {
	m, a := Message(4), LinkAttention(2)
	for want, c := range map[string]struct {
		in []int
		l  Layer
	}{
		"invalid number of links": {[]int{4, 6}, Linked(0, 0, Message(3))},
		"needs [nodes":            {[]int{4, 4}, Linked(2, 1, Message(3))},
		"needs [nodes, ":          {[]int{4}, Linked(2, 1, Message(3))},
		"only works inside":       {[]int{4, 6}, Message(3)},
		"only works inside L":     {[]int{4, 6}, LinkAttention(3)},
		"invalid size":            {[]int{4, 6}, Linked(2, 1, Message(0))},
		"among 3 heads":           {[]int{4, 6}, Linked(2, 1, LinkAttention(3))},
		"built":                   {[]int{4, 6}, Linked(2, 0, m, m)},
		"already":                 {[]int{4, 6}, Linked(2, 0, a, a)},
	} {
		_, err := New(Config{Input: c.in, Layers: []Layer{c.l}})
		if err == nil || !strings.Contains(err.Error(), want) && want != "built" && want != "already" {
			t.Errorf("got %v, want %q", err, want)
		}
	}
	tape := grad.NewTape()
	broken := tape.Fail(ErrBuilt)
	for _, l := range []Layer{Linked(1, 1), Message(1), LinkAttention(1)} {
		if n, ok := l.(*linkAttention); ok {
			n.query, n.key, n.value, n.output = &dense{}, &dense{}, &dense{}, &dense{}
			continue
		}
		if l.Forward(tape, broken) == nil {
			t.Error("a failed tape returns nil")
		}
	}
}
