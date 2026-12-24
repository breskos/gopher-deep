package grad

import (
	"errors"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

// twoGraphs has 2 samples of 3 nodes with up to 2 links of 2 values.
func twoGraphs() *Links {
	l := &Links{Count: 2, From: []int32{1, 2, 0, -1, -1, -1, 2, -1, 0, 2, -1, 1}, Size: 2}
	for i := range 24 {
		l.Values = append(l.Values, float32(i%5)/2-1)
	}
	return l
}

func TestLinks(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	for _, how := range []Gathering{MeanOfLinks, SumOfLinks, MaxOfLinks} {
		checkOp(t, "Gather", func(tp *Tape, v []*Var) *Var { tp.SetLinks(twoGraphs()); return tp.Gather(v[0], nil, how) }, p(2, 3, 4))
		checkOp(t, "Gather with gate", func(tp *Tape, v []*Var) *Var { tp.SetLinks(twoGraphs()); return tp.Gather(v[0], v[1], how) }, p(2, 3, 4), p(4, 2))
	}
	checkOp(t, "LinkAttention", func(tp *Tape, v []*Var) *Var {
		tp.SetLinks(twoGraphs())
		return tp.LinkAttention(v[0], v[1], v[2], v[3], 2)
	}, p(2, 3, 4), p(2, 3, 4), p(2, 3, 4), p(2, 3, 4))
	checkOp(t, "LinkAttention without bias", func(tp *Tape, v []*Var) *Var {
		tp.SetLinks(twoGraphs())
		return tp.LinkAttention(v[0], v[0], v[0], nil, 1)
	}, p(2, 3, 4))

	x, _ := tensor.FromSlice([]float32{1, 2, 3, 10, 20, 30}, 2, 3, 1)
	for how, want := range map[Gathering][]float32{
		MeanOfLinks: {2.5, 1, 0, 30, 20, 20}, SumOfLinks: {5, 1, 0, 30, 40, 20}, MaxOfLinks: {3, 1, 0, 30, 30, 20},
	} {
		tape := NewTape()
		tape.SetLinks(twoGraphs())
		if y := tape.Gather(tape.Const(x), nil, how); !slices.Equal(y.Data(), want) {
			t.Errorf("way %d: got %v, want %v", how, y.Data(), want)
		}
		if tape.Reset(); tape.Links() != nil {
			t.Error("Reset keeps the links")
		}
	}
}

// Split and Recompute hand the links on.
func TestLinksOfParts(t *testing.T) {
	x, _ := tensor.New(2, 3, 4)
	for i := range x.Data() {
		x.Data()[i] = float32(i%7) - 3
	}
	run := func(f func(t *Tape, x *Var) *Var) []float32 {
		tape := NewTape(Workers(2))
		in := tape.Const(x)
		tape.Track(in)
		tape.SetLinks(twoGraphs())
		y := f(tape, in)
		if err := tape.Backward(tape.Mean(tape.Mul(y, y))); err != nil {
			t.Fatal(err)
		}
		return slices.Concat(y.Data(), in.Grad())
	}
	gather := func(t *Tape, x *Var) *Var { return t.Gather(x, nil, SumOfLinks) }
	want := run(gather)
	if got := run(func(t *Tape, x *Var) *Var { return t.Split(2, x, gather) }); !slices.Equal(got, want) {
		t.Errorf("in parts: got %v, want %v", got, want)
	}
	if got := run(func(t *Tape, x *Var) *Var { return t.Recompute(x, gather) }); !slices.Equal(got, want) {
		t.Errorf("computed twice: got %v, want %v", got, want)
	}
}

func TestLinkErrors(t *testing.T) {
	x, _ := tensor.New(2, 3, 4)
	small, _ := tensor.New(2, 3)
	wrong := twoGraphs()
	wrong.From[0] = 3
	for name, c := range map[string]struct {
		links *Links
		op    func(tp *Tape) *Var
	}{
		"no links":  {nil, func(tp *Tape) *Var { return tp.Gather(tp.Const(x), nil, 0) }},
		"node":      {wrong, func(tp *Tape) *Var { return tp.Gather(tp.Const(x), nil, 0) }},
		"shape":     {twoGraphs(), func(tp *Tape) *Var { return tp.Gather(tp.Const(small), nil, 0) }},
		"gate":      {twoGraphs(), func(tp *Tape) *Var { return tp.Gather(tp.Const(x), tp.Const(small), 0) }},
		"heads":     {twoGraphs(), func(tp *Tape) *Var { v := tp.Const(x); return tp.LinkAttention(v, v, v, nil, 3) }},
		"keys":      {twoGraphs(), func(tp *Tape) *Var { v := tp.Const(x); return tp.LinkAttention(v, tp.Const(small), v, nil, 2) }},
		"bias":      {twoGraphs(), func(tp *Tape) *Var { v := tp.Const(x); return tp.LinkAttention(v, v, v, v, 1) }},
		"attention": {nil, func(tp *Tape) *Var { v := tp.Const(x); return tp.LinkAttention(v, v, v, nil, 2) }},
	} {
		tape := NewTape()
		tape.SetLinks(c.links)
		if y := c.op(tape); y == nil || !errors.Is(tape.Err(), ErrShape) && !errors.Is(tape.Err(), ErrValue) {
			t.Errorf("%s: got %v", name, tape.Err())
		}
	}
}
