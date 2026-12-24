package nn

import (
	"errors"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

type conditional struct {
	x, on   Input
	body    *sequential
	about   *sequential
	size    int // of x
	defined bool
}

// Conditional is the first layer of a network whose work depends on a few extra
// values, for example an image generator that is told what to draw. Like Inputs,
// it takes one row: the values of x and those of on, one after another, as
// data.Join creates it.
//
// The layers of on turn the extra values into one row; without layers, they are
// used as they are. All Modulate layers inside
// the layers of x read it, however deep they are. The result is that of the layers
// of x.
func Conditional(x, on Input) Layer {
	c := &conditional{x: x, on: on, body: &sequential{layers: slices.Clone(x.Layers)}, about: &sequential{layers: slices.Clone(on.Layers)}}
	if len(on.Layers) == 0 {
		c.about.layers = []Layer{Flatten()}
	}
	return c
}

func (c *conditional) Build(b *Builder, in []int) ([]int, error) {
	if c.defined {
		return nil, ErrBuilt
	}
	c.defined = true
	size, err := tensor.Size(c.x.Shape)
	if err != nil || len(c.x.Shape) == 0 {
		return nil, fmt.Errorf("invalid shape %v", c.x.Shape)
	}
	extra, err := tensor.Size(c.on.Shape)
	if err != nil || len(c.on.Shape) == 0 {
		return nil, fmt.Errorf("the condition has the invalid shape %v", c.on.Shape)
	}
	if len(in) != 1 || in[0] != size+extra {
		return nil, fmt.Errorf("need one row of %d values and %d of the condition, got %v", size, extra, in)
	}
	c.size = size
	about, err := b.Build("on", c.about, c.on.Shape)
	if err != nil {
		return nil, fmt.Errorf("condition: %w", err)
	}
	if len(about) != 1 {
		return nil, fmt.Errorf("the layers of the condition return %v, not one row; add Flatten", about)
	}
	outer := b.condition
	b.condition = about[0]
	defer func() { b.condition = outer }()
	return b.Build("body", c.body, c.x.Shape)
}

func (c *conditional) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if t.Err() != nil {
		return x
	}
	n := max(x.Dim(0), 1)
	on := c.about.Forward(t, t.Reshape(t.Slice(x, 1, c.size, x.Dim(1)), append([]int{n}, c.on.Shape...)...))
	outer := t.Condition()
	t.SetCondition(on)
	y := c.body.Forward(t, t.Reshape(t.Slice(x, 1, 0, c.size), append([]int{n}, c.x.Shape...)...))
	t.SetCondition(outer)
	return y
}

func (c *conditional) spec() spec {
	s := spec{Type: "conditional"}
	for _, p := range []Input{c.x, c.on} {
		s.Layers = append(s.Layers, spec{Type: "input", Shape: p.Shape, Layers: specsOf(p.Layers)})
	}
	return s
}

type modulate struct{ weight, bias *grad.Param }

// Modulate returns a layer that stretches and shifts every channel of an image, or
// every value of a step, depending on the extra values of Conditional. It starts
// without any effect and works best directly after GroupNorm or LayerNorm.
func Modulate() Layer { return &modulate{} }

func (m *modulate) Build(b *Builder, in []int) ([]int, error) {
	if m.weight != nil {
		return nil, ErrBuilt
	}
	if b.condition == 0 {
		return nil, errors.New("Modulate only works inside Conditional")
	}
	values := in[len(in)-1]
	if len(in) == 3 {
		values = in[0]
	}
	m.weight, m.bias = b.Constant("weight", 0, 2*values, b.condition), b.Constant("bias", 0, 2*values)
	return in, nil
}

func (m *modulate) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if t.Err() != nil {
		return x
	}
	if t.Condition() == nil {
		return t.Fail(errors.New("nn: Modulate only works inside Conditional"))
	}
	both := t.Linear(t.Condition(), t.Param(m.weight), t.Param(m.bias))
	if t.Err() != nil {
		return both
	}
	n := both.Dim(1) / 2
	return t.Modulate(x, t.Slice(both, 1, 0, n), t.Slice(both, 1, n, 2*n))
}
func (m *modulate) spec() spec { return spec{Type: "modulate"} }
