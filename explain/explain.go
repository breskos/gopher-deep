// Package explain shows why a network decides as it does: which pixels, words
// or columns mattered, what attention looks at, and how the network arranges the
// samples internally.
//
//	heat, err := explain.IntegratedGradients(net, x, nil, class, 50)
//	img, err := explain.Overlay(x, heat) // an image.Image
//
// Explanations show what a network reacts to, not what is true in the world.
// They are most useful to find mistakes: a network that recognizes wolves by the
// snow around them.
package explain

import (
	"errors"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func check(n *nn.Network, x *tensor.Tensor, output int) error {
	if n == nil || x == nil {
		return errors.New("explain: a network and a sample are needed, not nil")
	}
	if !slices.Equal(x.Shape(), n.Input()) {
		return fmt.Errorf("%w: got %v, the network expects %v", nn.ErrShape, x, n.Input())
	}
	if size, _ := tensor.Size(n.Output()); output < 0 || output >= size {
		return fmt.Errorf("explain: no output %d of %d", output, size)
	}
	return nil
}

// batch puts one sample on a tape.
func batch(t *grad.Tape, x *tensor.Tensor) *grad.Var {
	return t.Reshape(t.Const(x), append([]int{1}, x.Shape()...)...)
}

// readsTokens reports whether the first layer looks up token numbers, which have
// no gradient.
func readsTokens(n *nn.Network) bool {
	l := n.Layers()
	return len(l) > 0 && l[0].Type == "embedding"
}

// gradients computes the gradient of one output for one sample. factor scales
// the way from the baseline to the sample. It returns the values between which
// the way was taken, and the gradient, both with the sample's shape or, for
// tokens, [steps, size].
func gradients(t *grad.Tape, n *nn.Network, x, baseline *tensor.Tensor, output int, factor float32) (values, gradient []float32, err error) {
	t.Reset()
	tokens := readsTokens(n)
	in := batch(t, x)
	if !tokens {
		between := x.Clone()
		for i, v := range between.Data() {
			b := float32(0)
			if baseline != nil {
				b = baseline.Data()[i]
			}
			between.Data()[i] = b + factor*(v-b)
		}
		in = batch(t, between)
		t.Track(in)
	}
	y := n.Trace(t, in, func(layer int, v *grad.Var) {
		if layer == 0 && tokens {
			values = slices.Clone(v.Data())
			for i := range v.Data() {
				v.Data()[i] *= factor
			}
			t.Track(v)
			in = v
		}
	})
	if err := t.Backward(t.Slice(t.Reshape(y, -1), 0, output, output+1)); err != nil {
		return nil, nil, err
	}
	return values, in.Grad(), nil
}

// sums adds up rows, so that every token gets one value.
func sums(v []float32, rows int, f func(v float32) float32) []float32 {
	out := make([]float32, rows)
	size := len(v) / rows
	for i, x := range v {
		out[i/size] += f(x)
	}
	return out
}

// Saliency returns how strongly an output reacts to a small change of every
// input value, the size of the gradient. It is fast, but noisy; see
// IntegratedGradients. output is the number of the output, for example of a
// class. The result has the shape of x; for texts, it has one value per token.
func Saliency(n *nn.Network, x *tensor.Tensor, output int) (*tensor.Tensor, error) {
	if err := check(n, x, output); err != nil {
		return nil, err
	}
	_, g, err := gradients(grad.NewTape(grad.FixedParams()), n, x, nil, output, 1)
	if err != nil {
		return nil, err
	}
	return tensor.FromSlice(sums(g, x.Len(), func(v float32) float32 { return max(v, -v) }), x.Shape()...)
}

// IntegratedGradients returns how much every input value contributes to an
// output, compared with a baseline that contains no information, such as a black
// image. Positive values speak for the output, negative ones against it.
// Together they are the difference between the outputs for x and the baseline;
// more steps make this more exact. 50 steps are usual.
//
// A nil baseline stands for zeros. For texts, the baseline must be nil, and the
// result has one value per token.
func IntegratedGradients(n *nn.Network, x, baseline *tensor.Tensor, output, steps int) (*tensor.Tensor, error) {
	if err := check(n, x, output); err != nil {
		return nil, err
	}
	tokens := readsTokens(n)
	if steps < 1 {
		return nil, fmt.Errorf("explain: at least one step is needed, got %d", steps)
	}
	if baseline != nil && (tokens || !slices.Equal(baseline.Shape(), x.Shape())) {
		return nil, fmt.Errorf("explain: the baseline %v does not fit", baseline)
	}
	t := grad.NewTape(grad.FixedParams())
	var total []float32
	var values []float32
	for k := range steps {
		v, g, err := gradients(t, n, x, baseline, output, (float32(k)+0.5)/float32(steps))
		if err != nil {
			return nil, err
		}
		if total == nil {
			total, values = make([]float32, len(g)), v
		}
		for i, d := range g {
			total[i] += d / float32(steps)
		}
	}
	for i := range total {
		switch {
		case tokens:
			total[i] *= values[i]
		case baseline != nil:
			total[i] *= x.Data()[i] - baseline.Data()[i]
		default:
			total[i] *= x.Data()[i]
		}
	}
	return tensor.FromSlice(sums(total, x.Len(), func(v float32) float32 { return v }), x.Shape()...)
}

// GradCAM returns which regions of an image speak for an output, as a map
// [height, width] of the size of the image with values from 0 to 1. It looks at
// the result of a convolutional layer, by its name in nn.Network.Layers; an empty
// name selects the last one, which knows most about the content. The map is
// coarse, but steadier than Saliency. It leaves out what speaks against the
// output, so it says little about a class that is recognized by something missing.
func GradCAM(n *nn.Network, x *tensor.Tensor, output int, layer string) (*tensor.Tensor, error) {
	if err := check(n, x, output); err != nil {
		return nil, err
	}
	if x.Dims() != 3 {
		return nil, fmt.Errorf("explain: GradCAM needs an image, got %v", x)
	}
	at := -1
	for i, l := range n.Layers() {
		if len(l.Output) == 3 && (layer == "" || layer == l.Name) {
			at = i
		}
	}
	if at < 0 {
		return nil, fmt.Errorf("explain: no layer %q whose result is an image", layer)
	}
	t := grad.NewTape(grad.FixedParams())
	var features *grad.Var
	y := n.Trace(t, batch(t, x), func(i int, v *grad.Var) {
		if i == at {
			t.Track(v)
			features = v
		}
	})
	if err := t.Backward(t.Slice(t.Reshape(y, -1), 0, output, output+1)); err != nil {
		return nil, err
	}
	c, h, w := features.Dim(1), features.Dim(2), features.Dim(3)
	small := make([]float32, h*w)
	for k := range c {
		var weight float32
		for _, g := range features.Grad()[k*h*w : (k+1)*h*w] {
			weight += g / float32(h*w)
		}
		for i, v := range features.Data()[k*h*w : (k+1)*h*w] {
			small[i] += weight * v
		}
	}
	top := max(slices.Max(small), 0)
	for i, v := range small {
		small[i] = 0
		if v > 0 {
			small[i] = v / top
		}
	}
	return enlarge(small, h, w, x.Dim(1), x.Dim(2))
}

// enlarge scales a map to a new size, mixing neighbors.
func enlarge(v []float32, h, w, height, width int) (*tensor.Tensor, error) {
	out, err := tensor.New(height, width)
	if err != nil {
		return nil, err
	}
	place := func(i, from, to int) (int, int, float32) {
		p := min(max((float64(i)+0.5)*float64(from)/float64(to)-0.5, 0), float64(from-1))
		k := int(p)
		return k, min(k+1, from-1), float32(p - float64(k))
	}
	for r := range height {
		r0, r1, fr := place(r, h, height)
		for c := range width {
			c0, c1, fc := place(c, w, width)
			top := v[r0*w+c0]*(1-fc) + v[r0*w+c1]*fc
			bottom := v[r1*w+c0]*(1-fc) + v[r1*w+c1]*fc
			out.Data()[r*width+c] = top*(1-fr) + bottom*fr
		}
	}
	return out, nil
}

// Occlusion covers one part of a sample after the other with the value fill and
// returns how much the output falls. It needs no gradients and is easy to
// understand, but slow for large images. For images [channels, height, width],
// the parts are squares of size pixels and the result is a map [height, width].
// For sequences [steps, values], they are groups of size steps, and the result
// has one value per step. For rows and texts, they are groups of values or
// tokens; use the padding token as fill for texts.
func Occlusion(n *nn.Network, x *tensor.Tensor, output, size int, fill float32) (*tensor.Tensor, error) {
	if err := check(n, x, output); err != nil {
		return nil, err
	}
	if size < 1 {
		return nil, fmt.Errorf("explain: the parts need at least size 1, got %d", size)
	}
	// Treat everything as an image [outer, height, width, inner].
	outer, h, w, inner, shape := 1, 1, x.Dim(0), 1, []int{x.Dim(0)}
	switch x.Dims() {
	case 1:
	case 2:
		inner = x.Dim(1)
	case 3:
		outer, h, w = x.Dim(0), x.Dim(1), x.Dim(2)
		shape = []int{h, w}
	default:
		return nil, fmt.Errorf("explain: Occlusion cannot cover parts of %v", x)
	}
	p := n.NewPredictor()
	y, err := p.Predict(x)
	if err != nil {
		return nil, err
	}
	full := y[output]
	out, err := tensor.New(shape...)
	if err != nil {
		return nil, err
	}
	covered := x.Clone()
	for top := 0; top < h; top += size {
		for left := 0; left < w; left += size {
			copy(covered.Data(), x.Data())
			each := func(f func(i int)) {
				for r := top; r < min(top+size, h); r++ {
					for c := left; c < min(left+size, w); c++ {
						f(r*w + c)
					}
				}
			}
			each(func(i int) {
				for o := range outer {
					for k := range inner {
						covered.Data()[(o*h*w+i)*inner+k] = fill
					}
				}
			})
			y, err := p.Predict(covered)
			if err != nil {
				return nil, err
			}
			each(func(i int) { out.Data()[i] = full - y[output] })
		}
	}
	return out, nil
}

// Attention returns the weights of all Attention layers for one sample, in the
// order of the computation. Each has the shape [heads, steps, steps]; row i tells
// how much step i looked at every other step. The rows add up to 1.
//
// The weights show where information was taken from, not how important it was for
// the result.
func Attention(n *nn.Network, x *tensor.Tensor) ([]*tensor.Tensor, error) {
	if err := check(n, x, 0); err != nil {
		return nil, err
	}
	var out []*tensor.Tensor
	var failed error
	t := grad.NewTape(grad.NoGrad(), grad.WatchAttention(func(w grad.AttentionWeights) {
		one, err := w.Weights.Row(0)
		failed = errors.Join(failed, err)
		out = append(out, one)
	}))
	n.Forward(t, batch(t, x))
	if err := errors.Join(t.Err(), failed); err != nil {
		return nil, err
	}
	if len(out) == 0 {
		return nil, errors.New("explain: the network has no Attention layers")
	}
	return out, nil
}
