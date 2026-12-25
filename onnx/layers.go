package onnx

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
)

// layer is a layer in the JSON of nn.Network.Architecture.
type layer struct {
	Type      string    `json:"type"`
	Size      int       `json:"size"`
	Heads     int       `json:"heads"`
	Causal    bool      `json:"causal"`
	OverSteps bool      `json:"over_steps"`
	Rate      float64   `json:"rate"`
	Kernel    int       `json:"kernel"`
	Stride    int       `json:"stride"`
	Pad       int       `json:"pad"`
	Mean      []float32 `json:"mean"`
	Deviation []float32 `json:"deviation"`
	Layers    []layer   `json:"layers"`

	Groups        int     `json:"groups"`
	Bidirectional bool    `json:"bidirectional"`
	Padding       bool    `json:"padding"`
	Rotary        bool    `json:"rotary"`
	From          int     `json:"from"`
	To            int     `json:"to"`
	Shape         []int   `json:"shape"`
	Dilation      int     `json:"dilation"`
	Flat          bool    `json:"flat"`
	Epsilon       float64 `json:"epsilon"`
	Nodes         []struct {
		Op   string    `json:"op"`
		In   []int     `json:"in"`
		Dims []int     `json:"dims"`
		Args []float64 `json:"args"`
	} `json:"nodes"`
}

// graph collects operators and constants.
type graph struct {
	params    map[string]values
	nodes     []message
	constants []message
	count     int
	// visible is the name of a value [batch, steps] with 0 for padding and 1
	// for other steps, or empty. visibleSteps is its number of steps.
	visible      string
	visibleSteps int
	// condition is the row that Modulate reads.
	condition string
}

// result is a value in the graph. shape has no batch dimension.
type result struct {
	name   string
	shape  []int
	tokens bool // of type int64
}

func (g *graph) name(op string) string {
	g.count++
	return op + "_" + strconv.Itoa(g.count)
}

// add adds an operator and returns the name of its result.
func (g *graph) add(op string, in []string, attributes ...attribute) string {
	name := g.name(op)
	g.node(op, in, name, attributes...)
	return name
}

func (g *graph) scalar(v float64) string {
	return g.floats(g.name("number"), values{nil, []float32{float32(v)}})
}

func (g *graph) constant(shape []int, data []float32) string {
	return g.floats(g.name("constant"), values{shape, data})
}

func (g *graph) param(path, name string) (string, values, error) {
	v, ok := g.params[path+name]
	if !ok {
		return "", v, fmt.Errorf("no parameter %q", path+name)
	}
	return path + name, v, nil
}

// use stores a parameter unchanged under its own name.
func (g *graph) use(path, name string, shape ...int) (string, error) {
	full, v, err := g.param(path, name)
	if err != nil {
		return "", err
	}
	if shape != nil {
		v.shape = shape
	}
	return g.floats(full, v), nil
}

// reshape gives every sample a new shape.
func (g *graph) reshape(x string, shape ...int) string {
	return g.add("Reshape", []string{x, g.ints(append([]int{-1}, shape...)...)})
}

// slice cuts out a part of a dimension; the batch is dimension 0.
func (g *graph) slice(x string, dim, from, to int) string {
	return g.add("Slice", []string{x, g.ints(from), g.ints(to), g.ints(dim)})
}

func (g *graph) transpose(x string, order ...int) string {
	return g.add("Transpose", []string{x}, attribute{"perm", order})
}

func (g *graph) concat(dim int, x ...string) string {
	return g.add("Concat", x, attribute{"axis", dim})
}

func (g *graph) sequential(layers []layer, path string, x result) (result, error) {
	for i, l := range layers {
		var err error
		if x, err = g.layer(l, path+strconv.Itoa(i)+".", x); err != nil {
			return x, fmt.Errorf("layer %d (%s): %w", i, l.Type, err)
		}
	}
	return x, nil
}

func product(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// layer adds one layer. path is the start of the names of its parameters.
func (g *graph) layer(l layer, path string, x result) (result, error) {
	in := x.shape
	keep := func(name string) (result, error) { return result{name: name, shape: in}, nil }
	give := func(name string, shape ...int) (result, error) { return result{name: name, shape: shape}, nil }
	if x.tokens && l.Type != "embedding" {
		return x, errors.New("tokens need an Embedding")
	}
	switch l.Type {
	case "dense":
		y, err := g.dense(path, x.name)
		if err != nil {
			return x, err
		}
		return give(y, append(slices.Clone(in[:len(in)-1]), l.Size)...)
	case "relu":
		return keep(g.add("Relu", []string{x.name}))
	case "sigmoid":
		return keep(g.add("Sigmoid", []string{x.name}))
	case "tanh":
		return keep(g.add("Tanh", []string{x.name}))
	case "silu":
		return keep(g.add("Mul", []string{x.name, g.add("Sigmoid", []string{x.name})}))
	case "softplus":
		return keep(g.add("Softplus", []string{x.name}))
	case "mish":
		return keep(g.add("Mul", []string{x.name, g.add("Tanh", []string{g.add("Softplus", []string{x.name})})}))
	case "hardswish":
		return keep(g.add("Mul", []string{x.name, g.add("HardSigmoid", []string{x.name}, attribute{"alpha", float32(1.0 / 6)}, attribute{"beta", float32(0.5)})}))
	case "prelu":
		_, v, err := g.param(path, "slope")
		if err != nil {
			return x, err
		}
		if len(in) > 2 { // one for every channel
			v.shape = append(slices.Clone(v.shape), slices.Repeat([]int{1}, len(in)-1)...)
		}
		return keep(g.add("PRelu", []string{x.name, g.constant(v.shape, v.data)}))
	case "leakyrelu":
		return keep(g.add("LeakyRelu", []string{x.name}, attribute{"alpha", float32(l.Rate)}))
	case "relu6":
		return keep(g.add("Clip", []string{x.name, g.scalar(0), g.scalar(6)}))
	case "gelu":
		erf := g.add("Erf", []string{g.add("Mul", []string{x.name, g.scalar(math.Sqrt2 / 2)})})
		half := g.add("Mul", []string{x.name, g.scalar(0.5)})
		return keep(g.add("Mul", []string{half, g.add("Add", []string{erf, g.scalar(1)})}))
	case "dropout":
		return x, nil // does nothing in predictions
	case "flatten":
		return give(g.reshape(x.name, product(in)), product(in))
	case "reshape":
		return give(g.reshape(x.name, l.Shape...), l.Shape...)
	case "channelslast":
		if len(in) == 4 {
			return give(g.transpose(x.name, 0, 2, 3, 4, 1), in[1], in[2], in[3], in[0])
		}
		return give(g.transpose(x.name, 0, 2, 3, 1), in[1], in[2], in[0])
	case "pixelsteps":
		n := product(in[1:])
		return give(g.transpose(g.reshape(x.name, in[0], n), 0, 2, 1), n, in[0])
	case "conv", "convtranspose":
		return g.conv(l, path, x)
	case "conv1d":
		return g.conv1d(l, path, x)
	case "maxpool", "avgpool":
		stride := l.Stride
		if stride == 0 {
			stride = l.Size
		}
		op, settings := "MaxPool", window(in, l, l.Size, stride)
		if l.Type == "avgpool" {
			op, settings = "AveragePool", append(settings, attribute{"count_include_pad", 1})
		}
		return give(g.add(op, []string{x.name}, settings...), slid(in, l, l.Size, stride, in[0])...)
	case "globalavgpool":
		return give(g.reshape(g.add("GlobalAveragePool", []string{x.name}), in[0]), in[0])
	case "upsample":
		scales, shape := []float32{1, 1}, []int{in[0]}
		for _, n := range in[1:] {
			scales, shape = append(scales, float32(l.Size)), append(shape, n*l.Size)
		}
		return give(g.add("Resize", []string{x.name, "", g.constant([]int{len(scales)}, scales)},
			attribute{"mode", "nearest"}, attribute{"nearest_mode", "floor"}, attribute{"coordinate_transformation_mode", "asymmetric"}),
			shape...)
	case "normalize":
		shape := []int{len(l.Mean)}
		if len(in) >= 3 {
			shape = append(shape, slices.Repeat([]int{1}, len(in)-1)...)
		}
		return keep(g.add("Div", []string{g.add("Sub", []string{x.name, g.constant(shape, l.Mean)}), g.constant(shape, l.Deviation)}))
	case "batchnorm", "layernorm", "groupnorm":
		y, err := g.norm(l, path, x)
		if err != nil {
			return x, err
		}
		return keep(y)
	case "rmsnorm":
		_, v, err := g.param(path, "gain")
		if err != nil {
			return x, err
		}
		last := []attribute{{"axes", []int{-1}}, {"keepdims", 1}}
		square := g.add("ReduceMean", []string{g.add("Mul", []string{x.name, x.name})}, last...)
		y := g.add("Div", []string{x.name, g.add("Sqrt", []string{g.add("Add", []string{square, g.scalar(1e-6)})})})
		return keep(g.add("Mul", []string{y, g.floats(path+"gain", v)}))
	case "unitlength":
		square := g.add("ReduceSum", []string{g.add("Mul", []string{x.name, x.name}), g.ints(-1)}, attribute{"keepdims", 1})
		return keep(g.add("Div", []string{x.name, g.add("Sqrt", []string{g.add("Add", []string{square, g.scalar(1e-12)})})}))
	case "dot":
		product := g.add("Mul", []string{g.slice(x.name, 1, 0, 1), g.slice(x.name, 1, 1, 2)})
		return give(g.reshape(g.add("ReduceSum", []string{product, g.ints(-1)}, attribute{"keepdims", 0}), 1), 1)
	case "swiglu":
		gate, err := g.product(path+"gate.", x.name)
		if err != nil {
			return x, err
		}
		value, err := g.product(path+"value.", x.name)
		if err != nil {
			return x, err
		}
		inner := g.add("Mul", []string{g.add("Mul", []string{gate, g.add("Sigmoid", []string{gate})}), value})
		y, err := g.product(path+"output.", inner)
		if err != nil {
			return x, err
		}
		return keep(y)
	case "embedding":
		return g.embedding(l, path, x)
	case "positions":
		table, err := g.use(path, "weight")
		if err != nil {
			return x, err
		}
		return keep(g.add("Add", []string{x.name, table}))
	case "gru", "lstm":
		return g.recurrent(l, path, x)
	case "laststep":
		return give(g.reshape(g.slice(x.name, 1, in[0]-1, in[0]), in[1]), in[1])
	case "meansteps":
		return give(g.add("ReduceMean", []string{x.name}, attribute{"axes", []int{1}}, attribute{"keepdims", 0}), in[1])
	case "maxsteps":
		return give(g.add("ReduceMax", []string{x.name}, attribute{"axes", []int{1}}, attribute{"keepdims", 0}), in[1])
	case "meantokens":
		if g.visible == "" || g.visibleSteps != in[0] {
			return x, errors.New("the padding is not known")
		}
		mask := g.reshape(g.visible, 1, in[0])
		sum := g.reshape(g.add("MatMul", []string{mask, x.name}), in[1])
		count := g.add("ReduceSum", []string{g.visible, g.ints(1)}, attribute{"keepdims", 1})
		return give(g.add("Div", []string{sum, g.add("Max", []string{count, g.scalar(1)})}), in[1])
	case "steps":
		to := l.To
		if to == 0 {
			to = in[0]
		}
		if g.visible != "" && g.visibleSteps == in[0] {
			g.visible, g.visibleSteps = g.slice(g.visible, 1, l.From, to), to-l.From
		}
		return give(g.slice(x.name, 1, l.From, to), to-l.From, in[1])
	case "part":
		return g.part(l, path, x)
	case "attention":
		y, err := g.attention(l, path, x.name, x.name, in[0], in[0], in[1], g.visible)
		if err != nil {
			return x, err
		}
		return keep(y)
	case "crossattention":
		source, rest := g.slice(x.name, 1, 0, l.To), g.slice(x.name, 1, l.To, in[0])
		visible := g.visible
		if visible != "" {
			visible = g.slice(visible, 1, 0, l.To)
		}
		y, err := g.attention(l, path, rest, source, in[0]-l.To, l.To, in[1], visible)
		if err != nil {
			return x, err
		}
		return keep(g.concat(1, g.add("Mul", []string{source, g.scalar(0)}), y))
	case "sequential":
		return g.sequential(l.Layers, path, x)
	case "recompute":
		return g.sequential(l.Layers, path+"body.", x)
	case "residual":
		return g.residual(l, path, x)
	case "skip":
		y, err := g.sequential(l.Layers, path+"body.", x)
		if err != nil {
			return x, err
		}
		return g.join(x, y)
	case "parallel":
		var all []result
		for i, b := range l.Layers {
			y, err := g.layer(b, path+strconv.Itoa(i)+".", x)
			if err != nil {
				return x, err
			}
			all = append(all, y)
		}
		return g.join(all...)
	case "variational":
		// Without the random part, the code is the mean.
		n := in[0] / 2
		mean, spread := g.slice(x.name, 1, 0, n), g.slice(x.name, 1, n, 2*n)
		return give(g.concat(1, mean, mean, g.add("Clip", []string{spread, g.scalar(-20), g.scalar(10)})), 3*n)
	case "conditional":
		if len(l.Layers) != 2 {
			return x, errors.New("needs two inputs")
		}
		body, on := l.Layers[0], l.Layers[1]
		n := product(body.Shape)
		about, err := g.sequential(on.Layers, path+"on.", result{name: g.reshape(g.slice(x.name, 1, n, in[0]), on.Shape...), shape: on.Shape})
		if err != nil {
			return x, err
		}
		if len(on.Layers) == 0 {
			about.name = g.reshape(about.name, product(on.Shape))
		}
		outer := g.condition
		g.condition = about.name
		y, err := g.sequential(body.Layers, path+"body.", result{name: g.reshape(g.slice(x.name, 1, 0, n), body.Shape...), shape: body.Shape})
		g.condition = outer
		return y, err
	case "modulate":
		both, err := g.dense(path, g.condition)
		if err != nil {
			return x, err
		}
		n, shape := in[len(in)-1], []int{1, in[len(in)-1]}
		if len(in) >= 3 {
			n, shape = in[0], append([]int{in[0]}, slices.Repeat([]int{1}, len(in)-1)...)
		} else if len(in) == 1 {
			shape = in
		}
		factor := g.add("Add", []string{g.reshape(g.slice(both, 1, 0, n), shape...), g.scalar(1)})
		return keep(g.add("Add", []string{g.add("Mul", []string{x.name, factor}), g.reshape(g.slice(both, 1, n, 2*n), shape...)}))
	case "inputs":
		var all []result
		at := 0
		for i, p := range l.Layers {
			n := product(p.Shape)
			y := result{name: g.reshape(g.slice(x.name, 1, at, at+n), p.Shape...), shape: p.Shape}
			at += n
			if len(p.Layers) > 0 && p.Layers[0].Type == "embedding" {
				y.name, y.tokens = g.add("Cast", []string{y.name}, attribute{"to", typeInt}), true
			}
			y, err := g.sequential(p.Layers, path+strconv.Itoa(i)+".", y)
			if err != nil {
				return x, err
			}
			all = append(all, y)
		}
		return g.join(all...)
	}
	if l.Type == "graph" {
		return g.block(l, path, x)
	}
	return x, errors.New("this layer cannot be exported")
}

// join puts results side by side: channels of images, otherwise the last
// dimension.
func (g *graph) join(all ...result) (result, error) {
	shape := slices.Clone(all[0].shape)
	dim := len(shape) - 1
	if len(shape) >= 3 {
		dim = 0
	}
	names := []string{all[0].name}
	for _, v := range all[1:] {
		shape[dim] += v.shape[dim]
		names = append(names, v.name)
	}
	return result{name: g.concat(dim+1, names...), shape: shape}, nil
}

// dense returns x·wᵀ + b.
func (g *graph) dense(path, x string) (string, error) {
	name, w, err := g.param(path, "weight")
	if err != nil {
		return "", err
	}
	bias, err := g.use(path, "bias")
	if err != nil {
		return "", err
	}
	weight := g.floats(name, turned(w))
	return g.add("Add", []string{g.add("MatMul", []string{x, weight}), bias}), nil
}

// product multiplies with the weights of a dense layer without bias.
func (g *graph) product(path, x string) (string, error) {
	name, w, err := g.param(path, "weight")
	if err != nil {
		return "", err
	}
	return g.add("MatMul", []string{x, g.floats(name, turned(w))}), nil
}

// turned returns a transposed matrix.
func turned(w values) values {
	rows, cols := w.shape[0], w.shape[1]
	out := make([]float32, len(w.data))
	for i, v := range w.data {
		out[i%cols*rows+i/cols] = v
	}
	return values{[]int{cols, rows}, out}
}

// window describes windows over images, or over volumes for inputs [c, d, h, w].
func window(in []int, l layer, size, stride int) []attribute {
	n := len(in) - 1
	sizes, strides, pads := slices.Repeat([]int{size}, n), slices.Repeat([]int{stride}, n), slices.Repeat([]int{l.Pad}, 2*n)
	if l.Flat {
		sizes[0], strides[0], pads[0], pads[n] = 1, 1, 0, 0
	}
	return []attribute{{"kernel_shape", sizes}, {"strides", strides}, {"pads", pads}}
}

// slid returns the shape after such windows have moved over the input.
func slid(in []int, l layer, size, stride, channels int) []int {
	out := []int{channels}
	for i, n := range in[1:] {
		switch {
		case l.Flat && i == 0:
			out = append(out, n)
		case l.Type == "convtranspose":
			out = append(out, (n-1)*stride+size-2*l.Pad)
		default:
			out = append(out, (n+2*l.Pad-size)/stride+1)
		}
	}
	return out
}

func (g *graph) conv(l layer, path string, x result) (result, error) {
	weight, err := g.use(path, "weight")
	if err != nil {
		return x, err
	}
	in := []string{x.name, weight}
	if bias, ok := g.params[path+"bias"]; ok {
		in = append(in, g.floats(path+"bias", bias))
	}
	reach := l.Kernel
	if l.Dilation > 1 {
		reach = (l.Kernel-1)*l.Dilation + 1
	}
	settings, shape := window(x.shape, l, l.Kernel, l.Stride), slid(x.shape, l, reach, l.Stride, l.Size)
	if l.Dilation > 1 {
		settings = append(settings, attribute{"dilations", slices.Repeat([]int{l.Dilation}, len(x.shape)-1)})
	}
	if l.Type == "convtranspose" {
		return result{name: g.add("ConvTranspose", in, settings...), shape: shape}, nil
	}
	settings = append(settings, attribute{"group", max(l.Groups, 1)})
	return result{name: g.add("Conv", in, settings...), shape: shape}, nil
}

// conv1d turns the sequence, because ONNX expects the values before the steps.
func (g *graph) conv1d(l layer, path string, x result) (result, error) {
	name, w, err := g.param(path, "weight") // [filters, kernel·values]
	if err != nil {
		return x, err
	}
	n := x.shape[1]
	data := make([]float32, len(w.data))
	for i, v := range w.data {
		f, k, c := i/(l.Kernel*n), i/n%l.Kernel, i%n
		data[(f*n+c)*l.Kernel+k] = v
	}
	in := []string{g.transpose(x.name, 0, 2, 1), g.floats(name, values{[]int{l.Size, n, l.Kernel}, data})}
	if bias, ok := g.params[path+"bias"]; ok {
		in = append(in, g.floats(path+"bias", bias))
	}
	spacing := max(l.Dilation, 1)
	reach, before, after := (l.Kernel-1)*spacing, l.Pad, l.Pad
	if l.Causal {
		before, after = reach, 0
	}
	y := g.add("Conv", in, attribute{"kernel_shape", []int{l.Kernel}}, attribute{"strides", []int{l.Stride}},
		attribute{"dilations", []int{spacing}}, attribute{"pads", []int{before, after}})
	return result{name: g.transpose(y, 0, 2, 1), shape: []int{(x.shape[0]+before+after-reach-1)/l.Stride + 1, l.Size}}, nil
}

const epsilon = 1e-5 // of all normalizations

func (g *graph) norm(l layer, path string, x result) (string, error) {
	if l.Type == "batchnorm" {
		in := []string{x.name}
		swap := l.OverSteps && len(x.shape) == 2 // the values stand behind the steps
		if swap {
			in[0] = g.transpose(x.name, 0, 2, 1)
		}
		for _, name := range []string{"gain", "shift", "mean", "variance"} {
			p, err := g.use(path, name)
			if err != nil {
				return "", err
			}
			in = append(in, p)
		}
		y := g.add("BatchNormalization", in, attribute{"epsilon", float32(epsilon)})
		if swap {
			y = g.transpose(y, 0, 2, 1)
		}
		return y, nil
	}
	_, v, err := g.param(path, "gain")
	if err != nil {
		return "", err
	}
	shape := slices.Clone(v.shape)
	y := x.name
	if l.Type == "groupnorm" {
		for range len(x.shape) - 1 {
			shape = append(shape, 1)
		}
		ones, zeros := make([]float32, l.Groups), make([]float32, l.Groups)
		for i := range ones {
			ones[i] = 1
		}
		y = g.reshape(y, l.Groups, product(x.shape)/l.Groups)
		y = g.add("InstanceNormalization", []string{y, g.constant([]int{l.Groups}, ones), g.constant([]int{l.Groups}, zeros)}, attribute{"epsilon", float32(epsilon)})
		y = g.reshape(y, x.shape...)
	} else {
		last := []attribute{{"axes", []int{-1}}, {"keepdims", 1}}
		d := g.add("Sub", []string{y, g.add("ReduceMean", []string{y}, last...)})
		variance := g.add("ReduceMean", []string{g.add("Mul", []string{d, d})}, last...)
		y = g.add("Div", []string{d, g.add("Sqrt", []string{g.add("Add", []string{variance, g.scalar(cmp.Or(l.Epsilon, epsilon))})})})
	}
	gain := g.floats(path+"gain", values{shape, v.data})
	shift, err := g.use(path, "shift", shape...)
	if err != nil {
		return "", err
	}
	return g.add("Add", []string{g.add("Mul", []string{y, gain}), shift}), nil
}

func (g *graph) embedding(l layer, path string, x result) (result, error) {
	table, err := g.use(path, "weight")
	if err != nil {
		return x, err
	}
	if !x.tokens {
		x.name = g.add("Cast", []string{x.name}, attribute{"to", typeInt})
	}
	if l.Padding && len(x.shape) == 1 {
		same := g.add("Equal", []string{x.name, g.ints(l.Pad)})
		g.visible, g.visibleSteps = g.add("Cast", []string{g.add("Not", []string{same})}, attribute{"to", typeFloat}), x.shape[0]
	}
	return result{name: g.add("Gather", []string{table, x.name}, attribute{"axis", 0}), shape: append(slices.Clone(x.shape), l.Size)}, nil
}

// recurrent sorts the gates into the order of ONNX.
func (g *graph) recurrent(l layer, path string, x result) (result, error) {
	op, order := "GRU", []int{1, 0, 2} // update, reset, new value
	settings := []attribute{{"hidden_size", l.Size}, {"linear_before_reset", 1}}
	if l.Type == "lstm" {
		op, order = "LSTM", []int{0, 3, 1, 2} // input, output, forget, new value
		settings = settings[:1]
	}
	paths, direction := []string{path}, "forward"
	if l.Bidirectional {
		paths, direction = append(paths, path+"back."), "bidirectional"
	}
	h, n := l.Size, x.shape[1]
	var wx, wh, bias []float32
	for _, p := range paths {
		for _, part := range []struct {
			name  string
			width int
			dst   *[]float32
		}{{"input_weight", n, &wx}, {"state_weight", h, &wh}, {"input_bias", 1, &bias}, {"state_bias", 1, &bias}} {
			_, v, err := g.param(p, part.name)
			if err != nil {
				return x, err
			}
			for _, gate := range order {
				*part.dst = append(*part.dst, v.data[gate*h*part.width:(gate+1)*h*part.width]...)
			}
		}
	}
	d, gates := len(paths), len(order)
	y := g.add(op, []string{
		g.transpose(x.name, 1, 0, 2),
		g.floats(path+"input_weight", values{[]int{d, gates * h, n}, wx}),
		g.floats(path+"state_weight", values{[]int{d, gates * h, h}, wh}),
		g.floats(path+"bias", values{[]int{d, 2 * gates * h}, bias}),
	}, append(settings, attribute{"direction", direction})...)
	// [steps, directions, batch, h] becomes [batch, steps, directions·h].
	return result{name: g.reshape(g.transpose(y, 2, 0, 1, 3), x.shape[0], d*h), shape: []int{x.shape[0], d * h}}, nil
}

func (g *graph) residual(l layer, path string, x result) (result, error) {
	y, err := g.sequential(l.Layers, path+"body.", x)
	if err != nil {
		return x, err
	}
	if !slices.Equal(x.shape, y.shape) {
		if last := len(x.shape) - 1; last >= 2 {
			stride := (x.shape[last] + y.shape[last] - 1) / y.shape[last]
			flat := last == 3 && x.shape[1] == y.shape[1]
			x, err = g.sequential([]layer{{Type: "conv", Size: y.shape[0], Kernel: 1, Stride: stride, Flat: flat}, {Type: "batchnorm"}}, path+"shortcut.", x)
		} else {
			x.name, err = g.dense(path+"shortcut.", x.name)
		}
		if err != nil {
			return x, err
		}
	}
	return result{name: g.add("Add", []string{y.name, x.name}), shape: y.shape}, nil
}

// part applies layers to some steps only.
func (g *graph) part(l layer, path string, x result) (result, error) {
	steps, to := x.shape[0], l.To
	if to == 0 {
		to = steps
	}
	outer, outerSteps := g.visible, g.visibleSteps
	if outer != "" && outerSteps == steps {
		g.visible, g.visibleSteps = g.slice(outer, 1, l.From, to), to-l.From
	}
	y, err := g.sequential(l.Layers, path+"body.", result{name: g.slice(x.name, 1, l.From, to), shape: []int{to - l.From, x.shape[1]}})
	if err != nil {
		return x, err
	}
	g.visible, g.visibleSteps = outer, outerSteps
	var all []string
	if l.From > 0 {
		all = append(all, g.slice(x.name, 1, 0, l.From))
	}
	all = append(all, y.name)
	if to < steps {
		all = append(all, g.slice(x.name, 1, to, steps))
	}
	if len(all) == 1 {
		return y, nil
	}
	return result{name: g.concat(1, all...), shape: x.shape}, nil
}

// attention lets the steps of x look at those of source.
func (g *graph) attention(l layer, path, x, source string, steps, keys, size int, visible string) (string, error) {
	d := size / l.Heads
	project := func(name, from string, n int) (string, error) {
		y, err := g.dense(path+name+".", from)
		if err != nil {
			return "", err
		}
		y = g.transpose(g.reshape(y, n, l.Heads, d), 0, 2, 1, 3) // [batch, heads, steps, d]
		if l.Rotary && name != "value" {
			y = g.rotary(y, n, d)
		}
		return y, nil
	}
	q, err := project("query", x, steps)
	if err != nil {
		return "", err
	}
	k, err := project("key", source, keys)
	if err != nil {
		return "", err
	}
	v, err := project("value", source, keys)
	if err != nil {
		return "", err
	}
	scores := g.add("MatMul", []string{q, g.transpose(k, 0, 1, 3, 2)})
	scores = g.add("Mul", []string{scores, g.scalar(1 / math.Sqrt(float64(d)))})
	mask := "" // 1 for keys that can be seen, 0 for others
	if l.Causal {
		m := make([]float32, steps*keys)
		for i := range steps {
			for j := 0; j <= min(i, keys-1); j++ {
				m[i*keys+j] = 1
			}
		}
		mask = g.constant([]int{1, 1, steps, keys}, m)
	}
	if l.Padding {
		if visible == "" {
			return "", errors.New("the padding is not known")
		}
		seen := g.reshape(visible, 1, 1, keys)
		if mask != "" {
			seen = g.add("Mul", []string{seen, mask})
		}
		mask = seen
	}
	if mask != "" {
		hidden := g.add("Sub", []string{g.scalar(1), mask})
		scores = g.add("Sub", []string{scores, g.add("Mul", []string{hidden, g.scalar(1e30)})})
	}
	weights := g.add("Softmax", []string{scores}, attribute{"axis", -1})
	if mask != "" {
		weights = g.add("Mul", []string{weights, mask}) // if there is nothing to see
	}
	y := g.transpose(g.add("MatMul", []string{weights, v}), 0, 2, 1, 3)
	return g.dense(path+"output.", g.reshape(y, steps, size))
}

// rotary turns pairs of values by angles that grow with the step.
func (g *graph) rotary(x string, steps, d int) string {
	cos, sin := make([]float32, steps*d), make([]float32, steps*d)
	swap := make([]int, d)
	for p := 0; p < d; p += 2 {
		swap[p], swap[p+1] = p+1, p
		for i := range steps {
			s, c := math.Sincos(float64(i) * math.Pow(10000, -float64(p)/float64(d)))
			cos[i*d+p], cos[i*d+p+1] = float32(c), float32(c)
			sin[i*d+p], sin[i*d+p+1] = float32(-s), float32(s)
		}
	}
	shape := []int{steps, d}
	a := g.add("Mul", []string{x, g.constant(shape, cos)})
	swapped := g.add("Gather", []string{x, g.ints(swap...)}, attribute{"axis", 3})
	return g.add("Add", []string{a, g.add("Mul", []string{swapped, g.constant(shape, sin)})})
}
