package nn

import (
	"errors"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

type groupNorm struct {
	groups      int
	gain, shift *grad.Param
}

// GroupNorm returns a layer that normalizes the channels of an image, or the
// values of a row, in groups to mean 0 and deviation 1 for every sample on its
// own. Use it instead of BatchNorm if mini-batches are smaller than 8. 8 groups
// are a good start; the number of channels must be a multiple of it.
func GroupNorm(groups int) Layer { return &groupNorm{groups: groups} }

func (n *groupNorm) Build(b *Builder, in []int) ([]int, error) {
	if n.gain != nil {
		return nil, ErrBuilt
	}
	if n.groups < 1 || in[0]%n.groups != 0 {
		return nil, fmt.Errorf("%d channels cannot be divided into %d groups", in[0], n.groups)
	}
	n.gain, n.shift = b.Constant("gain", 1, in[0]), b.Constant("shift", 0, in[0])
	return in, nil
}

func (n *groupNorm) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.GroupNorm(x, t.Param(n.gain), t.Param(n.shift), n.groups)
}
func (n *groupNorm) spec() spec { return spec{Type: "groupnorm", Groups: n.groups} }

type upsample struct{ factor int }

// Upsample returns a layer that repeats every pixel of an image factor times
// in both directions. Followed by Conv, it enlarges images without the
// checkerboard patterns that ConvTranspose can leave.
func Upsample(factor int) Layer { return upsample{factor} }

func (u upsample) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 3 && len(in) != 4 {
		return nil, errImage(in)
	}
	if u.factor < 1 || u.factor > 1<<16 {
		return nil, fmt.Errorf("invalid factor %d", u.factor)
	}
	out := []int{in[0]}
	for _, d := range in[1:] {
		out = append(out, d*u.factor)
	}
	_, err := tensor.Size(out)
	return out, err
}
func (u upsample) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if x.Dims() == 5 {
		return t.Upsample3D(x, u.factor)
	}
	return t.Upsample2D(x, u.factor)
}
func (u upsample) spec() spec { return spec{Type: "upsample", Size: u.factor} }

type convTranspose struct{ conv }

// ConvTranspose returns the reverse of Conv in terms of shapes: with a stride
// of 2, it doubles the width and height of an image. Autoencoders and networks
// that color or segment images need it. It takes the options Stride, Padding
// and NoBias. The default padding (size-stride)/2 makes the result exactly
// stride times as large if size-stride is even, for example with size 4 and
// stride 2.
func ConvTranspose(filters, size int, opts ...ConvOption) Layer {
	c := &convTranspose{conv{filters: filters, size: size, stride: 1, pad: -1}}
	for _, o := range opts {
		o(&c.conv)
	}
	if c.pad == -1 {
		c.pad = max(size-c.stride, 0) / 2
	}
	return c
}

func (c *convTranspose) Build(b *Builder, in []int) ([]int, error) {
	if c.weight != nil {
		return nil, ErrBuilt
	}
	if err := c.shape(in); err != nil {
		return nil, err
	}
	if err := c.check(); err != nil {
		return nil, err
	}
	if c.groups != 0 {
		return nil, errors.New("ConvTranspose has no Groups")
	}
	if c.size > 1<<16 || c.stride > 1<<16 {
		return nil, fmt.Errorf("invalid size %d or stride %d", c.size, c.stride)
	}
	out := []int{c.filters}
	for i := range in[1:] {
		size, stride, pad := c.along(in, i)
		n := (in[1+i]-1)*stride + size - 2*pad
		if n < 1 {
			return nil, fmt.Errorf("padding %d leaves nothing of the image", c.pad)
		}
		out = append(out, n)
	}
	window, area := c.window(in)
	c.weight = b.Weights("weight", in[0]*area, c.filters*area, append([]int{in[0], c.filters}, window...)...)
	if !c.noBias {
		c.bias = b.Constant("bias", 0, c.filters)
	}
	_, err := tensor.Size(out)
	return out, err
}

func (c *convTranspose) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	var bias *grad.Var
	if c.bias != nil {
		bias = t.Param(c.bias)
	}
	if x.Dims() == 5 {
		stride, pad := c.deep()
		return t.ConvTranspose3D(x, t.Param(c.weight), bias, stride, pad)
	}
	return t.ConvTranspose2D(x, t.Param(c.weight), bias, c.stride, c.pad)
}

func (c *convTranspose) spec() spec {
	s := c.conv.spec()
	s.Type = "convtranspose"
	return s
}

type reshape struct{ shape []int }

// Reshape returns a layer that gives every sample a new shape with the same
// number of values, for example from the row of a Dense layer to an image.
func Reshape(shape ...int) Layer { return reshape{slices.Clone(shape)} }

func (r reshape) Build(_ *Builder, in []int) ([]int, error) {
	have, _ := tensor.Size(in)
	if n, err := tensor.Size(r.shape); err != nil || len(r.shape) == 0 || n != have {
		return nil, fmt.Errorf("%v does not have as many values as %v", r.shape, in)
	}
	return r.shape, nil
}

func (r reshape) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Reshape(x, append([]int{max(x.Dim(0), 1)}, r.shape...)...)
}
func (r reshape) spec() spec { return spec{Type: "reshape", Shape: r.shape} }

type channelsLast struct{}

// ChannelsLast returns a layer that turns an image [channels, height, width]
// into [height, width, channels]. It ends networks that assign a class to every
// pixel, because the losses expect the class scores in the last dimension.
func ChannelsLast() Layer { return channelsLast{} }

func (channelsLast) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 3 && len(in) != 4 {
		return nil, errImage(in)
	}
	return append(in[1:len(in):len(in)], in[0]), nil
}

func (channelsLast) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if t.Err() != nil {
		return x
	}
	in := x.Shape()
	out := append(append([]int{in[0]}, in[2:]...), in[1])
	return t.Reshape(t.Transpose(t.Reshape(x, in[0], in[1], -1), 1, 2), out...)
}
func (channelsLast) spec() spec { return spec{Type: "channelslast"} }

// join works out the shape of several results put side by side: the channels of
// images, otherwise the last dimension.
func join(shapes [][]int) (out []int, dim int, err error) {
	out = slices.Clone(shapes[0])
	if len(out) < 3 {
		dim = len(out) - 1
	}
	for _, s := range shapes[1:] {
		if len(s) != len(out) || !slices.Equal(s[:dim], out[:dim]) || !slices.Equal(s[dim+1:], out[dim+1:]) {
			return nil, 0, fmt.Errorf("results of shape %v and %v do not fit side by side", shapes[0], s)
		}
		out[dim] += s[dim]
	}
	return out, dim, nil
}

type parallel struct {
	branches []Layer
	dim      int
}

// Parallel returns a block whose layers all get the same input. Their results
// are put side by side: the channels of images, otherwise the values of the
// last dimension. Use Sequential for branches of several layers.
func Parallel(branches ...Layer) Layer { return &parallel{branches: slices.Clone(branches)} }

func (p *parallel) Build(b *Builder, in []int) ([]int, error) {
	if len(p.branches) == 0 {
		return nil, errors.New("no layers")
	}
	shapes := make([][]int, len(p.branches))
	for i, l := range p.branches {
		if l == nil {
			return nil, fmt.Errorf("branch %d is nil", i)
		}
		var err error
		if shapes[i], err = b.Build(fmt.Sprint(i), l, in); err != nil {
			return nil, fmt.Errorf("branch %d (%s): %w", i, layerName(l), err)
		}
	}
	out, dim, err := join(shapes)
	p.dim = dim + 1
	return out, err
}

func (p *parallel) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	out := make([]*grad.Var, len(p.branches))
	for i, l := range p.branches {
		out[i] = l.Forward(t, x)
	}
	return t.Concat(p.dim, out...)
}
func (p *parallel) spec() spec { return spec{Type: "parallel", Layers: specsOf(p.branches)} }

type skip struct {
	body *sequential
	dim  int
}

// Skip returns a block that puts its input and the output of the layers side by
// side, like Parallel. Unlike Residual, it keeps both. U-shaped networks use it
// to carry details around the layers that shrink and enlarge an image.
func Skip(layers ...Layer) Layer { return &skip{body: &sequential{layers: slices.Clone(layers)}} }

func (s *skip) Build(b *Builder, in []int) ([]int, error) {
	inner, err := b.Build("body", s.body, in)
	if err != nil {
		return nil, err
	}
	out, dim, err := join([][]int{in, inner})
	s.dim = dim + 1
	return out, err
}

func (s *skip) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Concat(s.dim, x, s.body.Forward(t, x))
}
func (s *skip) spec() spec { return spec{Type: "skip", Layers: specsOf(s.body.layers)} }

// Input is one of several inputs of a network, see Inputs.
type Input struct {
	// Shape is the shape of this input for one sample.
	Shape []int
	// Layers process this input alone and must end with one row of values. Without
	// layers, the values are used as they are.
	Layers []Layer
}

type inputs struct {
	inputs []Input
	bodies []Layer
	sizes  []int
}

// Inputs is the first layer of a network with several inputs, for example an
// image and a few numbers. A sample is one row with the values of all inputs one
// after another, as data.Join creates it. Every input goes through its own
// layers, and the results are put side by side for the layers that follow.
func Inputs(in ...Input) Layer { return &inputs{inputs: slices.Clone(in)} }

func (l *inputs) Build(b *Builder, in []int) ([]int, error) {
	out, err := l.build(b, in)
	width := 0
	for _, n := range out {
		width += n
	}
	return []int{width}, err
}

// build returns the number of values of every input after its layers.
func (l *inputs) build(b *Builder, in []int) (widths []int, err error) {
	if l.sizes != nil {
		return nil, ErrBuilt
	}
	if len(l.inputs) == 0 {
		return nil, errors.New("no inputs")
	}
	total := 0
	for i, p := range l.inputs {
		n, err := tensor.Size(p.Shape)
		if err != nil || len(p.Shape) == 0 {
			return nil, fmt.Errorf("input %d has the invalid shape %v", i, p.Shape)
		}
		body := Layer(Flatten())
		if len(p.Layers) > 0 {
			body = Sequential(p.Layers...)
		}
		out, err := b.Build(fmt.Sprint(i), body, p.Shape)
		if err != nil {
			return nil, fmt.Errorf("input %d: %w", i, err)
		}
		if len(out) != 1 {
			return nil, fmt.Errorf("input %d: the layers return %v, not one row; add Flatten", i, out)
		}
		l.bodies, l.sizes = append(l.bodies, body), append(l.sizes, n)
		total, widths = total+n, append(widths, out[0])
	}
	if len(in) != 1 || in[0] != total {
		return nil, fmt.Errorf("the inputs need one row of %d values, got %v", total, in)
	}
	return widths, nil
}

func (l *inputs) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	out := make([]*grad.Var, len(l.bodies))
	at := 0
	for i, body := range l.bodies {
		part := t.Slice(x, 1, at, at+l.sizes[i])
		at += l.sizes[i]
		out[i] = body.Forward(t, t.Reshape(part, append([]int{max(x.Dim(0), 1)}, l.inputs[i].Shape...)...))
	}
	return t.Concat(1, out...)
}

func (l *inputs) spec() spec {
	s := spec{Type: "inputs"}
	for _, p := range l.inputs {
		s.Layers = append(s.Layers, spec{Type: "input", Shape: p.Shape, Layers: specsOf(p.Layers)})
	}
	return s
}

type pixelSteps struct{}

// PixelSteps returns a layer that turns an image [channels, height, width] into
// a sequence [height·width, channels], row by row. After a convolution that
// divides the image into patches, attention can compare all of them, see
// models.VisionTransformer.
func PixelSteps() Layer { return pixelSteps{} }

func (pixelSteps) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 3 && len(in) != 4 {
		return nil, errImage(in)
	}
	steps, err := tensor.Size(in[1:])
	return []int{steps, in[0]}, err
}

func (pixelSteps) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Transpose(t.Reshape(x, max(x.Dim(0), 1), x.Dim(1), -1), 1, 2)
}
func (pixelSteps) spec() spec { return spec{Type: "pixelsteps"} }
