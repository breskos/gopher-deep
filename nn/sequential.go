package nn

import (
	"errors"
	"fmt"
	"slices"
	"strconv"

	"github.com/breskos/gopher-deep/grad"
)

type sequential struct {
	layers []Layer
	shapes [][]int // output shape of every layer
	counts []int   // trained values of every layer
	// implied marks layers that another one has added; they are not part of its
	// architecture.
	implied bool
}

// Sequential returns a block of layers that run one after another. Use it to
// treat several layers as one, for example inside a block of your own.
func Sequential(layers ...Layer) Layer { return &sequential{layers: slices.Clone(layers)} }

func (s *sequential) Build(b *Builder, in []int) ([]int, error) {
	if s.shapes != nil {
		return nil, ErrBuilt
	}
	if len(s.layers) == 0 {
		return nil, errors.New("no layers")
	}
	for i, l := range s.layers {
		if l == nil {
			return nil, fmt.Errorf("layer %d is nil", i)
		}
		first := len(b.params)
		out, err := b.Build(strconv.Itoa(i), l, in)
		if err != nil {
			return nil, fmt.Errorf("layer %d (%s): input %v: %w", i, layerName(l), in, err)
		}
		s.shapes = append(s.shapes, out)
		s.counts = append(s.counts, count(b.params[first:]))
		if i > 0 {
			b.join(s, s.layers[i-1], l, in)
		}
		in = out
	}
	return in, nil
}

func (s *sequential) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	for _, l := range s.layers {
		x = l.Forward(t, x)
	}
	return x
}

func (s *sequential) spec() spec { return spec{Type: "sequential", Layers: specsOf(s.layers)} }
