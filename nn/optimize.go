package nn

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrInt8 is returned for the training of a network with rounded weights.
var ErrInt8 = errors.New("nn: a network with Int8 is for predictions only; train the original")

// OptimizeOption changes what Optimize does.
type OptimizeOption func(*optimizer)

type optimizer struct {
	small bool
	keep  []string
}

// Int8 computes dense layers and convolutions of images with whole numbers of 8 bits
// instead of float32, which is about twice as fast. The weights of every output are
// rounded to 255 steps, the inputs of every image or row to 128. No data is needed to
// prepare that. The predictions change a little: compare the accuracy with Evaluate.
//
// keep names layers that stay as they are, for example a last layer that must be exact;
// names work as in Freeze. On processors without suitable instructions, all layers stay
// as they are, because whole numbers would be slower there.
func Int8(keep ...string) OptimizeOption {
	return func(o *optimizer) { o.small, o.keep = true, keep }
}

// Optimize returns a copy of the network that predicts faster. The original stays as it is.
//
// Without options, only the work gets less: a BatchNorm that follows directly on Conv or
// Dense becomes part of its weights. The predictions are the same up to rounding, and the
// copy is an ordinary network that can be saved, exported and trained. With Int8, layers
// also compute with small whole numbers. Files do not contain that: call Optimize again
// after loading.
//
//	fast, err := net.Optimize(nn.Int8())
func (n *Network) Optimize(opts ...OptimizeOption) (*Network, error) {
	var o optimizer
	for _, opt := range opts {
		opt(&o)
	}
	for _, k := range o.keep {
		if !slices.ContainsFunc(n.params, func(p *grad.Param) bool { return within(p.Name, k) }) {
			return nil, fmt.Errorf("nn: no layer %q", k)
		}
	}
	m, err := n.copyOf(n.body.layers, n.input, func(name string) string { return name })
	if err != nil {
		return nil, err
	}
	keep := map[*grad.Param]bool{}
	for _, p := range m.params {
		keep[p] = slices.ContainsFunc(o.keep, func(k string) bool { return within(p.Name, k) })
	}
	m.merge()
	// Layers have disappeared, which changes the names of the others but not the order of
	// the parameters.
	fresh, err := layersFrom(specsOf(m.body.layers), 0)
	if err != nil {
		return nil, err
	}
	next := 0
	f, err := build(Config{Input: n.input, Layers: fresh, Labels: n.labels}, &Builder{source: func(string, []int) ([]float32, error) {
		next++
		return m.params[next-1].Value.Data(), nil
	}})
	if err != nil {
		return nil, err
	}
	f.temperature = n.temperature
	if o.small && kernels.Int8Fast() {
		skip := map[*grad.Param]bool{}
		for i, p := range f.params {
			skip[p] = keep[m.params[i]]
		}
		return f, f.shrink(skip)
	}
	return f, nil
}

// shrink rounds the weights of all layers that gain from it.
func (n *Network) shrink(skip map[*grad.Param]bool) (err error) {
	n.fixed = true
	round := func(p *grad.Param) *grad.Int8Weights {
		if skip[p] || p.Value.Len() < 8*p.Value.Dim(0) || p.Value.Len() < 256 || err != nil {
			return nil
		}
		var w *grad.Int8Weights
		w, err = grad.NewInt8Weights(p)
		return w
	}
	for _, d := range n.dense {
		d.layer.small = round(d.layer.weight)
	}
	for _, c := range n.convs {
		if c.groups <= 1 && c.dilation <= 1 && c.weight.Value.Dims() != 5 {
			c.small = round(c.weight)
		}
	}
	return err
}

// join remembers that norm directly follows before in s, if both can become one layer.
// shape is the output shape.
func (b *Builder) join(s *sequential, before, norm Layer, shape []int) {
	n, ok := norm.(*batchNorm)
	if !ok || s.implied {
		return
	}
	// Dense layers put the values that belong together in the last dimension.
	last := n.steps || len(shape) == 1
	switch l := before.(type) {
	case *conv:
		if !n.steps {
			b.joins = append(b.joins, pairing{in: s, norm: n, conv: l})
		}
	case *conv1d:
		if last {
			b.joins = append(b.joins, pairing{in: s, norm: n, conv: &l.conv})
		}
	case *dense:
		if last {
			b.joins = append(b.joins, pairing{in: s, norm: n, dense: l})
		}
	}
}

// merge makes normalizations part of the layers before them.
func (n *Network) merge() {
	for _, j := range n.joins {
		var weight, bias *grad.Param
		if j.dense != nil {
			weight, bias = j.dense.weight, j.dense.bias
		} else {
			weight, bias = j.conv.weight, j.conv.bias
		}
		if bias == nil {
			zeros, err := tensor.New(weight.Value.Dim(0))
			if err != nil {
				continue // cannot happen: there are weights for every output
			}
			bias = grad.NewParam("", zeros)
			j.conv.bias, j.conv.noBias = bias, false
			n.params = slices.Insert(n.params, slices.Index(n.params, weight)+1, bias)
		}
		w, b := weight.Value.Data(), bias.Value.Data()
		size := len(w) / len(b)
		gain, shift, mean, variance := j.norm.gain.Value.Data(), j.norm.shift.Value.Data(), j.norm.mean.Value.Data(), j.norm.variance.Value.Data()
		for o := range b {
			f := float64(gain[o]) / math.Sqrt(float64(variance[o])+kernels.NormEps)
			for i := range size {
				w[o*size+i] = float32(float64(w[o*size+i]) * f)
			}
			b[o] = float32((float64(b[o])-float64(mean[o]))*f + float64(shift[o]))
		}
		at := slices.IndexFunc(j.in.layers, func(l Layer) bool { return l == Layer(j.norm) })
		j.in.layers = slices.Delete(j.in.layers, at, at+1)
		n.params = slices.DeleteFunc(n.params, func(p *grad.Param) bool {
			return p == j.norm.gain || p == j.norm.shift || p == j.norm.mean || p == j.norm.variance
		})
	}
}
