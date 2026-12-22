package nn

import (
	"fmt"

	"github.com/breskos/gopher-deep/grad"
)

// ConvOption changes the defaults of Conv and Conv1D.
type ConvOption func(*conv)

// Stride moves the filters by n pixels instead of one, which divides width and
// height of the result by n.
func Stride(n int) ConvOption { return func(c *conv) { c.stride = n } }

// Padding sets the width of the border of zeros around the image. By default
// it is (size-1)/2, so that filters of odd size keep width and height.
func Padding(n int) ConvOption { return func(c *conv) { c.pad = n } }

// NoBias leaves out the bias, which is redundant before BatchNorm.
func NoBias() ConvOption { return func(c *conv) { c.noBias = true } }

type conv struct {
	filters, size, stride, pad int
	noBias                     bool
	weight, bias               *grad.Param
}

// Conv returns a 2D convolution: filters of size×size pixels slide over an
// image of shape [channels, height, width] and find the same pattern
// everywhere. The result has the shape [filters, height, width].
func Conv(filters, size int, opts ...ConvOption) Layer {
	c := &conv{filters: filters, size: size, stride: 1, pad: (size - 1) / 2}
	for _, o := range opts {
		o(c)
	}
	return c
}

// check validates the options.
func (c *conv) check() error {
	if c.filters < 1 || c.size < 1 || c.stride < 1 || c.pad < 0 {
		return fmt.Errorf("invalid convolution: %d filters, size %d, stride %d, padding %d", c.filters, c.size, c.stride, c.pad)
	}
	if c.pad >= c.size {
		return fmt.Errorf("padding %d must be smaller than the filter size %d", c.pad, c.size)
	}
	return nil
}

func (c *conv) Build(b *Builder, in []int) ([]int, error) {
	if c.weight != nil {
		return nil, ErrBuilt
	}
	if len(in) != 3 {
		return nil, errImage(in)
	}
	if err := c.check(); err != nil {
		return nil, err
	}
	h, w := in[1]+2*c.pad-c.size, in[2]+2*c.pad-c.size
	if h < 0 || w < 0 {
		return nil, fmt.Errorf("filters of size %d are larger than the image", c.size)
	}
	area := c.size * c.size
	c.weight = b.Weights("weight", in[0]*area, c.filters*area, c.filters, in[0], c.size, c.size)
	if !c.noBias {
		c.bias = b.Constant("bias", 0, c.filters)
	}
	return []int{c.filters, h/c.stride + 1, w/c.stride + 1}, nil
}

func (c *conv) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	var bias *grad.Var
	if c.bias != nil {
		bias = t.Param(c.bias)
	}
	return t.Conv2D(x, t.Param(c.weight), bias, c.stride, c.pad)
}

func (c *conv) spec() spec {
	return spec{Type: "conv", Size: c.filters, Kernel: c.size, Stride: c.stride, Pad: c.pad, NoBias: c.noBias}
}

func errImage(in []int) error {
	return fmt.Errorf("needs images of shape [channels, height, width], got %v", in)
}

type pool struct {
	size int
	max  bool
}

// MaxPool returns a layer that keeps the largest of every size×size values,
// which divides width and height by size.
func MaxPool(size int) Layer { return pool{size, true} }

// AvgPool returns a layer that computes the mean of every size×size values,
// which divides width and height by size.
func AvgPool(size int) Layer { return pool{size, false} }

func (p pool) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 3 {
		return nil, errImage(in)
	}
	if p.size < 1 || min(in[1], in[2]) < p.size {
		return nil, fmt.Errorf("invalid window size %d", p.size)
	}
	return []int{in[0], in[1] / p.size, in[2] / p.size}, nil
}

func (p pool) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if p.max {
		return t.MaxPool2D(x, p.size)
	}
	return t.AvgPool2D(x, p.size)
}

func (p pool) spec() spec {
	if p.max {
		return spec{Type: "maxpool", Size: p.size}
	}
	return spec{Type: "avgpool", Size: p.size}
}

type globalAvgPool struct{}

// GlobalAvgPool returns a layer that reduces every channel of an image to its
// mean. It replaces Flatten at the end of deep networks and needs far fewer
// parameters in the following Dense layer.
func GlobalAvgPool() Layer { return globalAvgPool{} }

func (globalAvgPool) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 3 {
		return nil, errImage(in)
	}
	return in[:1], nil
}
func (globalAvgPool) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return t.MeanLast(x, 2) }
func (globalAvgPool) spec() spec                                  { return spec{Type: "globalavgpool"} }

type batchNorm struct{ gain, shift, mean, variance *grad.Param }

// BatchNorm returns a layer that normalizes every channel of an image, or
// every value of a row, to mean 0 and deviation 1 over the batch. It makes
// deep networks train faster and with higher learning rates. Put it between
// Conv or Dense and the activation, and use mini-batches of at least 8.
//
// Predictions use running averages from training, so the result for one sample
// does not depend on others.
func BatchNorm() Layer { return &batchNorm{} }

func (n *batchNorm) Build(b *Builder, in []int) ([]int, error) {
	if n.gain != nil {
		return nil, ErrBuilt
	}
	n.gain, n.shift = b.Constant("gain", 1, in[0]), b.Constant("shift", 0, in[0])
	n.mean, n.variance = b.Buffer("mean", 0, in[0]), b.Buffer("variance", 1, in[0])
	return in, nil
}

func (n *batchNorm) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.BatchNorm(x, t.Param(n.gain), t.Param(n.shift), n.mean, n.variance, 0.1)
}
func (n *batchNorm) spec() spec { return spec{Type: "batchnorm"} }

type residual struct {
	body     *sequential
	shortcut Layer // nil if the shapes match
}

// Residual returns a block that adds its input to the output of the layers:
// y = x + layers(x). This keeps very deep networks trainable. If the layers
// change the shape, the input goes through a convolution of size 1 or a dense
// layer first.
func Residual(layers ...Layer) Layer {
	return &residual{body: &sequential{layers: append([]Layer(nil), layers...)}}
}

func (r *residual) Build(b *Builder, in []int) ([]int, error) {
	out, err := b.Build("body", r.body, in)
	if err != nil {
		return nil, err
	}
	if len(in) != len(out) {
		return nil, fmt.Errorf("the layers turn %v into %v, which cannot be added", in, out)
	}
	same := true
	for i := range in {
		same = same && in[i] == out[i]
	}
	if same {
		return out, nil
	}
	if len(in) == 3 {
		stride := (in[1] + out[1] - 1) / out[1]
		r.shortcut = Sequential(Conv(out[0], 1, Stride(stride), NoBias()), BatchNorm())
	} else {
		r.shortcut = Dense(out[len(out)-1])
	}
	short, err := b.Build("shortcut", r.shortcut, in)
	if err != nil {
		return nil, err
	}
	for i := range short {
		if short[i] != out[i] {
			return nil, fmt.Errorf("the layers turn %v into %v, the shortcut into %v", in, out, short)
		}
	}
	return out, nil
}

func (r *residual) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	y := r.body.Forward(t, x)
	if r.shortcut != nil {
		x = r.shortcut.Forward(t, x)
	}
	return t.Add(y, x)
}
func (r *residual) spec() spec { return spec{Type: "residual", Layers: specsOf(r.body.layers)} }
