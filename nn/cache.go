package nn

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

// frozenLayers returns the number of layers at the start of the network whose
// results stay the same during training: all their parameters are frozen and
// they contain neither dropout nor custom layers. The last layer never counts.
func (n *Network) frozenLayers() int {
	specs := specsOf(n.body.layers)
	k := n.fixedLayers(specs)
	if k > 0 && slices.ContainsFunc(specs[k:], readsPadding) {
		if i := slices.IndexFunc(specs[:k], marksPadding); i >= 0 {
			return i // the cache would lose the padding
		}
	}
	return k
}

func (n *Network) fixedLayers(specs []spec) int {
	for i, s := range specs {
		trained := slices.ContainsFunc(n.params, func(p *grad.Param) bool {
			return !p.Frozen && within(p.Name, strconv.Itoa(i))
		})
		if trained || !fixed([]spec{s}) || i == len(specs)-1 {
			return i
		}
	}
	return 0
}

// marksPadding reports whether a layer tells later ones about the padding.
func marksPadding(s spec) bool {
	return s.Type == "embedding" && s.Padding || slices.ContainsFunc(s.Layers, marksPadding)
}

// readsPadding reports whether a layer needs to know the padding. Custom layers
// may.
func readsPadding(s spec) bool {
	return s.Type == "" || s.Type == "meantokens" || s.Type == "attention" && s.Padding || slices.ContainsFunc(s.Layers, readsPadding)
}

// fixed reports whether layers with frozen parameters always return the same
// result for the same input.
func fixed(specs []spec) bool {
	return !slices.ContainsFunc(specs, func(s spec) bool {
		return s.Type == "" || s.Type == "dropout" && s.Rate > 0 || !fixed(s.Layers)
	})
}

// from returns a network of the layers from the given one on. It shares the
// parameters with n.
func (n *Network) from(first int) *Network {
	input := n.body.shapes[first-1]
	rest := &Network{
		input: input, output: n.output, batchOfOne: append([]int{1}, input...), labels: n.labels,
		body: &sequential{layers: n.body.layers[first:]}, params: n.params,
	}
	// The same number of parts gives the same result as without the cache.
	n.parts(1, false)
	rest.costOnce.Do(func() { rest.cost = n.cost })
	return rest
}

// cached holds the results of the frozen layers with the targets.
type cached struct {
	x       *tensor.Tensor
	size    int
	classes [][]int
	y       [][]float32
	yShape  []int
}

// cacheLayers runs the first layers of a network for all samples of a set.
func cacheLayers(ctx context.Context, n *Network, layers int, set data.Dataset, workers int) (data.Dataset, error) {
	shape := append([]int{set.Len()}, n.body.shapes[layers-1]...)
	x, err := tensor.New(shape...)
	if err != nil {
		return nil, fmt.Errorf("nn: results of the frozen layers: %w", err)
	}
	c := &cached{x: x, size: x.Len() / set.Len()}
	// Every goroutine computes whole samples, which is faster than dividing
	// single operations.
	tapes := make([]*grad.Tape, max(workers, 1))
	for i := range tapes {
		tapes[i] = grad.NewTape(grad.NoGrad())
	}
	body := &sequential{layers: n.body.layers[:layers]}
	chunk := 4 * len(tapes)
	for start := 0; start < set.Len(); start += chunk {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		indices := make([]int, min(chunk, set.Len()-start))
		for i := range indices {
			indices[i] = start + i
		}
		b, err := set.Batch(indices)
		if err != nil {
			return nil, err
		}
		if err := n.checkBatch(b.X); err != nil {
			return nil, err
		}
		errs := make([]error, len(indices))
		kernels.Workers(len(tapes)).Each(len(indices), func(worker, i int) {
			row, err := b.X.Row(i)
			if err != nil {
				errs[i] = err
				return
			}
			t := tapes[worker]
			t.Reset()
			y := body.Forward(t, t.Reshape(t.Const(row), n.batchOfOne...))
			if errs[i] = t.Err(); errs[i] == nil {
				copy(x.Data()[(start+i)*c.size:(start+i+1)*c.size], y.Data())
			}
		})
		if err := errors.Join(errs...); err != nil {
			return nil, err
		}
		c.addTargets(b, len(indices))
	}
	return c, nil
}

func (c *cached) addTargets(b data.Batch, n int) {
	if b.Classes != nil {
		k := len(b.Classes) / n
		for i := range n {
			c.classes = append(c.classes, slices.Clone(b.Classes[i*k:(i+1)*k]))
		}
	}
	if b.Y != nil {
		c.yShape = b.Y.Shape()[1:]
		k := b.Y.Len() / n
		for i := range n {
			c.y = append(c.y, slices.Clone(b.Y.Data()[i*k:(i+1)*k]))
		}
	}
}

func (c *cached) Len() int { return c.x.Dim(0) }

func (c *cached) Batch(indices []int) (data.Batch, error) {
	shape := c.x.Shape()
	shape[0] = len(indices)
	x, err := tensor.New(shape...)
	if err != nil {
		return data.Batch{}, err
	}
	b := data.Batch{X: x}
	var y []float32
	for k, i := range indices {
		copy(x.Data()[k*c.size:(k+1)*c.size], c.x.Data()[i*c.size:])
		if c.classes != nil {
			b.Classes = append(b.Classes, c.classes[i]...)
		}
		if c.y != nil {
			y = append(y, c.y[i]...)
		}
	}
	if c.y != nil {
		b.Y, err = tensor.FromSlice(y, append([]int{len(indices)}, c.yShape...)...)
	}
	return b, err
}
