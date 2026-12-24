package nn

import (
	"errors"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/grad"
)

// ConvOption changes the defaults of Conv, Conv1D, MaxPool and AvgPool.
type ConvOption func(*conv)

// Stride moves the filters or windows by n pixels, which divides width and
// height of the result by n. The default is one for filters and the size of the
// window for MaxPool.
func Stride(n int) ConvOption { return func(c *conv) { c.stride = n } }

// Padding sets the width of the border around the image. The default for
// filters is (size-1)/2, so that those of odd size keep width and height, and
// zero for pooling.
func Padding(n int) ConvOption { return func(c *conv) { c.pad, c.padSet = n, true } }

// NoBias leaves out the bias, which is redundant before BatchNorm.
func NoBias() ConvOption { return func(c *conv) { c.noBias = true } }

// Groups divides the channels and filters of Conv into n groups. Every filter
// sees only the channels of its group, which saves weights and time. With as
// many groups as channels, it is called a depthwise convolution.
func Groups(n int) ConvOption { return func(c *conv) { c.groups = n } }

// Dilation leaves gaps in the filters of Conv1D: they look at every n-th step.
// With the same number of weights, they cover n times as much time.
func Dilation(n int) ConvOption { return func(c *conv) { c.dilation = n } }

// PastOnly lets the filters of Conv1D look only at the current and earlier
// steps. Forecasts need it, and a Stepper can compute such a network value by
// value.
func PastOnly() ConvOption { return func(c *conv) { c.past = true } }

type conv struct {
	filters, size, stride, pad int
	groups                     int // 0 or 1 for a usual convolution
	noBias                     bool
	dilation                   int // 0 or 1 for filters without gaps
	past, padSet               bool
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
	if c.groups < 0 || c.groups > 1 && c.filters%c.groups != 0 {
		return fmt.Errorf("%d filters cannot be divided into %d groups", c.filters, c.groups)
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
	if c.dilation != 0 || c.past {
		return nil, errors.New("Dilation and PastOnly are options for Conv1D")
	}
	if c.pad >= c.size {
		return nil, fmt.Errorf("padding %d must be smaller than the filter size %d", c.pad, c.size)
	}
	h, w := in[1]+2*c.pad-c.size, in[2]+2*c.pad-c.size
	if h < 0 || w < 0 {
		return nil, fmt.Errorf("filters of size %d are larger than the image", c.size)
	}
	area, groups := c.size*c.size, max(c.groups, 1)
	if in[0]%groups != 0 {
		return nil, fmt.Errorf("%d channels cannot be divided into %d groups", in[0], groups)
	}
	c.weight = b.Weights("weight", in[0]/groups*area, c.filters/groups*area, c.filters, in[0]/groups, c.size, c.size)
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
	return t.GroupedConv2D(x, t.Param(c.weight), bias, c.stride, c.pad, max(c.groups, 1))
}

func (c *conv) spec() spec {
	s := spec{Type: "conv", Size: c.filters, Kernel: c.size, Stride: c.stride, Pad: c.pad, NoBias: c.noBias}
	if c.groups > 1 {
		s.Groups = c.groups
	}
	return s
}

func errImage(in []int) error {
	return fmt.Errorf("needs images of shape [channels, height, width], got %v", in)
}

type pool struct {
	size, stride, pad int
	max               bool
	wrong             bool // an option that pooling does not have, reported by Build
}

// MaxPool returns a layer that keeps the largest of every size×size values,
// which divides width and height by size. With Stride, the windows can overlap;
// Padding adds a border that is never chosen.
func MaxPool(size int, opts ...ConvOption) Layer {
	c := conv{stride: size}
	for _, o := range opts {
		o(&c)
	}
	return pool{size, c.stride, c.pad, true, c.noBias || c.groups != 0 || c.dilation != 0 || c.past}
}

// AvgPool returns a layer that computes the mean of every size×size values,
// which divides width and height by size. It takes the options of MaxPool;
// Padding adds a border of zeros.
func AvgPool(size int, opts ...ConvOption) Layer {
	p := MaxPool(size, opts...).(pool)
	p.max = false
	return p
}

func (p pool) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 3 {
		return nil, errImage(in)
	}
	if p.wrong {
		return nil, errors.New("pooling has only the options Stride and Padding")
	}
	if p.size < 1 || p.stride < 1 || p.pad < 0 || p.pad > p.size/2 || min(in[1], in[2])+2*p.pad < p.size {
		return nil, fmt.Errorf("invalid window size %d with stride %d and padding %d", p.size, p.stride, p.pad)
	}
	return []int{in[0], (in[1]+2*p.pad-p.size)/p.stride + 1, (in[2]+2*p.pad-p.size)/p.stride + 1}, nil
}

func (p pool) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if p.max {
		return t.MaxPool2D(x, p.size, p.stride, p.pad)
	}
	return t.AvgPool2D(x, p.size, p.stride, p.pad)
}

func (p pool) spec() spec {
	s := spec{Type: "avgpool", Size: p.size, Pad: p.pad}
	if p.max {
		s.Type = "maxpool"
	}
	if p.stride != p.size {
		s.Stride = p.stride
	}
	return s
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

type normalize struct{ mean, deviation []float32 }

// Normalize returns a layer that subtracts a fixed mean from every channel of
// an image and divides it by a fixed deviation. As the first layer, it makes
// sure that training and predictions prepare the images in the same way. It has
// one value per channel for each; for a row or a sequence [steps, values], one
// per value. data.Moments computes them from the training data.
func Normalize(mean, deviation []float32) Layer {
	return normalize{slices.Clone(mean), slices.Clone(deviation)}
}

func (n normalize) Build(_ *Builder, in []int) ([]int, error) {
	c := in[0]
	if len(in) == 2 {
		c = in[1]
	}
	if len(n.mean) != c || len(n.deviation) != c {
		return nil, fmt.Errorf("%d mean values and %d deviations for %d channels", len(n.mean), len(n.deviation), c)
	}
	for _, d := range n.deviation {
		if !(d > 0) || !finite(float64(d)) {
			return nil, fmt.Errorf("deviations must be positive, got %v", d)
		}
	}
	for _, m := range n.mean {
		if !finite(float64(m)) {
			return nil, fmt.Errorf("invalid mean %v", m)
		}
	}
	return in, nil
}

func (n normalize) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if x.Dims() == 3 { // a sequence
		return t.Reshape(t.Normalize(t.Reshape(x, -1, len(n.mean)), n.mean, n.deviation), x.Shape()...)
	}
	return t.Normalize(x, n.mean, n.deviation)
}
func (n normalize) spec() spec { return spec{Type: "normalize", Mean: n.mean, Deviation: n.deviation} }

type batchNorm struct {
	gain, shift, mean, variance *grad.Param
	steps                       bool
}

// BatchNormOption changes the defaults of BatchNorm.
type BatchNormOption func(*batchNorm)

// OverSteps makes BatchNorm normalize every value of sequences [steps, values]
// over all steps and samples. Without it, every step is normalized on its own.
func OverSteps() BatchNormOption { return func(n *batchNorm) { n.steps = true } }

// BatchNorm returns a layer that normalizes every channel of an image, or
// every value of a row, to mean 0 and deviation 1 over the batch. It makes
// deep networks train faster and with higher learning rates. Put it between
// Conv or Dense and the activation, and use mini-batches of at least 8.
//
// Predictions use running averages from training, so the result for one sample
// does not depend on others. For sequences, use the option OverSteps.
func BatchNorm(opts ...BatchNormOption) Layer {
	n := &batchNorm{}
	for _, o := range opts {
		o(n)
	}
	return n
}

func (n *batchNorm) Build(b *Builder, in []int) ([]int, error) {
	if n.gain != nil {
		return nil, ErrBuilt
	}
	size := in[0]
	if n.steps {
		size = in[len(in)-1]
	}
	n.gain, n.shift = b.Constant("gain", 1, size), b.Constant("shift", 0, size)
	n.mean, n.variance = b.Buffer("mean", 0, size), b.Buffer("variance", 1, size)
	return in, nil
}

func (n *batchNorm) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if n.steps && x.Dims() > 2 {
		rows := t.BatchNorm(t.Reshape(x, -1, x.Dim(-1)), t.Param(n.gain), t.Param(n.shift), n.mean, n.variance, 0.1)
		return t.Reshape(rows, x.Shape()...)
	}
	return t.BatchNorm(x, t.Param(n.gain), t.Param(n.shift), n.mean, n.variance, 0.1)
}
func (n *batchNorm) spec() spec { return spec{Type: "batchnorm", OverSteps: n.steps} }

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
