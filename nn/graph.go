package nn

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// Node is one step of a Graph.
type Node struct {
	// Op is the operation, see Graph.
	Op string
	// In are the numbers of the values that the operation gets: 0 is the input of
	// the graph, 1 the result of the first node and so on.
	In []int
	// Layer is the layer of the operation "layer".
	Layer Layer
	// Dims are whole numbers that belong to the operation, such as a shape.
	Dims []int
	// Args are other numbers that belong to the operation.
	Args []float64
	// Values are the start values of a "parameter" or the values of a "constant".
	// Saved networks keep them like all other parameters.
	Values []float32
}

type graph struct {
	nodes  []Node
	values []graphValue // number 0 is the input
	params []*grad.Param
}

// graphValue is what is known about a value before the network runs.
type graphValue struct {
	shape  []int // without the samples
	sample bool  // every sample has its own; otherwise all share it
}

// Graph returns a block whose steps can use the results of any earlier step. It
// is meant for architectures that Residual, Skip and Parallel cannot describe,
// and package onnx creates it for networks from other programs. The result of
// the last node is the output.
//
//	nn.Graph(
//		nn.Node{Op: "layer", In: []int{0}, Layer: nn.Dense(8)},   // 1
//		nn.Node{Op: "sigmoid", In: []int{1}},                     // 2
//		nn.Node{Op: "layer", In: []int{0}, Layer: nn.Dense(8)},   // 3
//		nn.Node{Op: "multiply", In: []int{2, 3}},                 // 4
//	)
//
// Shapes and dimensions never count the samples: dimension 0 of an image are its
// channels, and -1 is the last dimension.
//
//	layer                                      one input, through Layer
//	parameter, constant                        no input, shape Dims, start values Values
//	add, subtract, multiply, divide            two inputs, repeated to a common shape as in NumPy
//	maximum, minimum, equal, less              the same; equal and less give 1 or 0
//	matmul                                     two inputs, the matrix product of the last two dimensions
//	relu, sigmoid, tanh, gelu, silu,
//	softplus, mish, hardswish,
//	exp, log, sqrt, abs, erf                   one input, applied to every value
//	softmax, logsoftmax                        one input, over the last dimension
//	topk                                       one input, the Dims[0] largest values of the last dimension;
//	                                           with Args 1 their positions instead, as numbers
//	quantize                                   one input, rounded as 8 bits do; Args are scale, zero, low, high, see grad.Tape.Quantize
//	scale, power                               one input, Args is the factor or exponent
//	clamp                                      one input, Args is the smallest and largest value
//	reshape, expand                            one input, Dims is the new shape
//	permute                                    one input, Dims is the new order of the dimensions
//	slice                                      one input, Dims is dimension, first and end (excluded)
//	select                                     one input, Dims is the dimension and the indices
//	concat                                     any inputs, Dims is the dimension
//	mean, sum, max                             one input, over the dimensions Dims; they stay with size 1 if Args is 1
//	lookup                                     a table [entries, size] and tokens: the rows of the tokens
func Graph(nodes ...Node) Layer { return &graph{nodes: slices.Clone(nodes)} }

// inputs of the operations; -1 allows any number above zero.
var graphOps = map[string]int{
	"layer": 1, "parameter": 0, "constant": 0, "concat": -1, "lookup": 2, "matmul": 2,
	"add": 2, "subtract": 2, "multiply": 2, "divide": 2, "maximum": 2, "minimum": 2, "equal": 2, "less": 2,
	"relu": 1, "sigmoid": 1, "tanh": 1, "gelu": 1, "silu": 1, "exp": 1, "log": 1, "sqrt": 1, "abs": 1, "erf": 1,
	"softplus": 1, "mish": 1, "hardswish": 1, "quantize": 1, "topk": 1, "softmax": 1, "logsoftmax": 1,
	"scale": 1, "power": 1, "clamp": 1, "reshape": 1, "expand": 1, "permute": 1, "slice": 1, "select": 1, "mean": 1, "sum": 1, "max": 1,
}

func (g *graph) Build(b *Builder, in []int) ([]int, error) {
	if g.values != nil {
		return nil, ErrBuilt
	}
	if len(g.nodes) == 0 {
		return nil, errors.New("no nodes")
	}
	g.values = []graphValue{{in, true}}
	g.params = make([]*grad.Param, len(g.nodes))
	for i := range g.nodes {
		v, err := g.build(b, i)
		if err == nil {
			_, err = tensor.Size(v.shape)
		}
		if err == nil && len(v.shape) == 0 {
			err = errors.New("nothing is left")
		}
		if err != nil {
			return nil, fmt.Errorf("node %d (%s): %w", i+1, g.nodes[i].Op, err)
		}
		g.values = append(g.values, v)
	}
	last := g.values[len(g.nodes)]
	if !last.sample {
		return nil, errors.New("the output does not depend on the input")
	}
	return last.shape, nil
}

// build checks node i and returns its result.
func (g *graph) build(b *Builder, i int) (graphValue, error) {
	n := &g.nodes[i]
	var none graphValue
	count, ok := graphOps[n.Op]
	if !ok {
		return none, errors.New("unknown operation")
	}
	if len(n.In) != count && (count >= 0 || len(n.In) == 0) {
		return none, fmt.Errorf("got %d inputs", len(n.In))
	}
	for _, from := range n.In {
		if from < 0 || from > i {
			return none, fmt.Errorf("value %d does not exist yet", from)
		}
	}
	for _, a := range n.Args {
		if !finite(a) {
			return none, fmt.Errorf("invalid number %v", a)
		}
	}
	args := map[string]int{"scale": 1, "power": 1, "clamp": 2, "quantize": 4}[n.Op] // zero for all others
	if reduces(n.Op) && len(n.Args) == 1 {
		args = 1
	}
	if n.Op == "topk" && len(n.Args) <= 1 {
		args = len(n.Args)
	}
	if len(n.Args) != args || (n.Layer != nil) != (n.Op == "layer") {
		return none, errors.New("wrong settings")
	}
	if count == 0 {
		return g.buildParam(b, i)
	}
	x := g.values[n.In[0]]
	shape := slices.Clone(x.shape)
	switch n.Op {
	case "layer":
		if !x.sample {
			return none, errors.New("a layer needs values that depend on the input")
		}
		out, err := b.Build(strconv.Itoa(i+1), n.Layer, shape)
		return graphValue{out, true}, err
	case "add", "subtract", "multiply", "divide", "maximum", "minimum", "equal", "less":
		y := g.values[n.In[1]]
		out, err := common(x.shape, y.shape)
		return graphValue{out, x.sample || y.sample}, err
	case "matmul":
		return matmul(x, g.values[n.In[1]])
	case "lookup":
		tokens := g.values[n.In[1]]
		if x.sample || len(shape) != 2 || !tokens.sample {
			return none, fmt.Errorf("needs a table and tokens, got %v and %v", shape, tokens.shape)
		}
		return graphValue{append(slices.Clone(tokens.shape), shape[1]), true}, nil
	case "clamp":
		if n.Args[0] > n.Args[1] {
			return none, fmt.Errorf("invalid limits %v", n.Args)
		}
	case "quantize":
		a := n.Args
		if !(a[0] > 0) || a[2] >= a[3] || a[1] != math.Trunc(a[1]) || a[2] != math.Trunc(a[2]) || a[3] != math.Trunc(a[3]) || max(math.Abs(a[2]), math.Abs(a[3])) > 1<<30 {
			return none, fmt.Errorf("invalid settings %v", a)
		}
	case "topk":
		last := len(shape) - 1
		if len(n.Dims) != 1 || n.Dims[0] < 1 || n.Dims[0] > shape[last] || len(n.Args) == 1 && n.Args[0] != 0 && n.Args[0] != 1 {
			return none, fmt.Errorf("%v values of %v", n.Dims, shape)
		}
		shape[last] = n.Dims[0]
	case "reshape":
		have, _ := tensor.Size(shape)
		if want, err := tensor.Size(n.Dims); err != nil || want != have {
			return none, fmt.Errorf("%v to %v", shape, n.Dims)
		}
		return graphValue{slices.Clone(n.Dims), x.sample}, nil
	case "expand":
		out, err := common(shape, n.Dims)
		if err == nil && !slices.Equal(out, n.Dims) {
			err = fmt.Errorf("%v to %v", shape, n.Dims)
		}
		return graphValue{out, x.sample}, err
	case "permute":
		order := slices.Clone(n.Dims)
		slices.Sort(order)
		if len(order) != len(shape) {
			return none, fmt.Errorf("order %v for %v", n.Dims, shape)
		}
		for k, d := range order {
			if d != k {
				return none, fmt.Errorf("order %v for %v", n.Dims, shape)
			}
		}
		for k, d := range n.Dims {
			shape[k] = x.shape[d]
		}
	case "slice":
		if len(n.Dims) != 3 {
			return none, errors.New("needs a dimension, the first and the end")
		}
		d, err := dimension(n.Dims[0], shape)
		if err != nil {
			return none, err
		}
		if n.Dims[1] < 0 || n.Dims[2] > shape[d] || n.Dims[1] >= n.Dims[2] {
			return none, fmt.Errorf("entries %d to %d of %v", n.Dims[1], n.Dims[2], shape)
		}
		shape[d] = n.Dims[2] - n.Dims[1]
	case "select":
		if len(n.Dims) < 2 {
			return none, errors.New("needs a dimension and indices")
		}
		d, err := dimension(n.Dims[0], shape)
		if err != nil {
			return none, err
		}
		if indices := n.Dims[1:]; slices.Min(indices) < 0 || slices.Max(indices) >= shape[d] {
			return none, fmt.Errorf("entries %v of %v", indices, shape)
		}
		shape[d] = len(n.Dims) - 1
	case "concat":
		return g.buildConcat(n)
	case "mean", "sum", "max":
		if !x.sample || len(n.Dims) == 0 {
			return none, errors.New("needs dimensions of a value that depends on the input")
		}
		for _, k := range n.Dims {
			d, err := dimension(k, shape)
			if err != nil {
				return none, err
			}
			if shape[d] == 0 {
				return none, fmt.Errorf("dimension %d occurs twice", k)
			}
			shape[d] = 0
		}
		if keeps(n) {
			for k := range shape {
				shape[k] = max(shape[k], 1)
			}
		} else if shape = slices.DeleteFunc(shape, func(d int) bool { return d == 0 }); len(shape) == 0 {
			shape = []int{1}
		}
	}
	return graphValue{shape, x.sample}, nil
}

func (g *graph) buildParam(b *Builder, i int) (graphValue, error) {
	n := &g.nodes[i]
	size, err := tensor.Size(n.Dims)
	if err != nil || len(n.Dims) == 0 {
		return graphValue{}, fmt.Errorf("invalid shape %v", n.Dims)
	}
	if n.Values != nil && len(n.Values) != size || n.Values == nil && n.Op == "constant" && b.source == nil {
		return graphValue{}, fmt.Errorf("%d values for the shape %v", len(n.Values), n.Dims)
	}
	name := strconv.Itoa(i+1) + "."
	if n.Op == "constant" {
		g.params[i] = b.Buffer(name+"constant", 0, n.Dims...)
	} else {
		last := n.Dims[len(n.Dims)-1]
		g.params[i] = b.Weights(name+"weight", last, size/last, n.Dims...)
	}
	if b.err == nil && b.source == nil && n.Values != nil {
		copy(g.params[i].Value.Data(), n.Values)
	}
	return graphValue{shape: slices.Clone(n.Dims)}, b.err
}

func (g *graph) buildConcat(n *Node) (graphValue, error) {
	if len(n.Dims) != 1 {
		return graphValue{}, errors.New("needs one dimension")
	}
	out := graphValue{shape: slices.Clone(g.values[n.In[0]].shape)}
	d, err := dimension(n.Dims[0], out.shape)
	if err != nil {
		return out, err
	}
	total := 0
	for _, from := range n.In {
		v := g.values[from]
		out.sample = out.sample || v.sample
		if len(v.shape) != len(out.shape) || !slices.Equal(v.shape[:d], out.shape[:d]) || !slices.Equal(v.shape[d+1:], out.shape[d+1:]) {
			return out, fmt.Errorf("%v and %v do not fit", g.values[n.In[0]].shape, v.shape)
		}
		total += v.shape[d]
	}
	out.shape[d] = total
	return out, nil
}

func reduces(op string) bool { return op == "mean" || op == "sum" || op == "max" }
func keeps(n *Node) bool     { return len(n.Args) == 1 && n.Args[0] == 1 }

func dimension(d int, shape []int) (int, error) {
	k := d
	if k < 0 {
		k += len(shape)
	}
	if k < 0 || k >= len(shape) {
		return 0, fmt.Errorf("%v has no dimension %d", shape, d)
	}
	return k, nil
}

// common returns the shape to which both can be repeated.
func common(a, b []int) ([]int, error) {
	if len(a) < len(b) {
		a, b = b, a
	}
	out, missing := slices.Clone(a), len(a)-len(b)
	for i, d := range b {
		switch at := &out[missing+i]; {
		case *at == 1:
			*at = d
		case d != 1 && d != *at:
			return nil, fmt.Errorf("%v and %v do not fit", a, b)
		}
	}
	return out, nil
}

func matmul(a, b graphValue) (graphValue, error) {
	x, y := a.shape, b.shape
	err := fmt.Errorf("matrices %v and %v do not fit", x, y)
	if len(x) == 1 && a.sample && !b.sample && len(y) == 2 && x[0] == y[0] { // a row
		return graphValue{[]int{y[1]}, true}, nil
	}
	if len(x) < 2 || len(y) < 2 || x[len(x)-1] != y[len(y)-2] {
		return graphValue{}, err
	}
	lead, e := common(x[:len(x)-2], y[:len(y)-2])
	if e != nil {
		return graphValue{}, err
	}
	return graphValue{append(lead, x[len(x)-2], y[len(y)-1]), a.sample || b.sample}, nil
}

func (g *graph) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	r := graphRun{t: t, g: g, samples: x.Dim(0), values: make([]*grad.Var, 1, len(g.nodes)+1)}
	r.values[0] = x
	for i := range g.nodes {
		if t.Err() != nil {
			return x
		}
		r.values = append(r.values, r.node(i))
	}
	return r.values[len(g.nodes)]
}

func (g *graph) spec() spec {
	s := spec{Type: "graph"}
	for _, n := range g.nodes {
		s.Nodes = append(s.Nodes, nodeSpec{n.Op, n.In, n.Dims, n.Args})
		if n.Layer != nil {
			s.Layers = append(s.Layers, specsOf([]Layer{n.Layer})...)
		}
	}
	return s
}

// nodeSpec is a Node in saved files. The layers of all nodes are in the list of
// the block, in their order.
type nodeSpec struct {
	Op   string    `json:"op"`
	In   []int     `json:"in,omitempty"`
	Dims []int     `json:"dims,omitempty"`
	Args []float64 `json:"args,omitempty"`
}

func graphFrom(nodes []nodeSpec, layers []Layer) (Layer, error) {
	g := &graph{}
	for _, n := range nodes {
		node := Node{Op: n.Op, In: n.In, Dims: n.Dims, Args: n.Args}
		if n.Op == "layer" {
			if len(layers) == 0 {
				return nil, errors.New("nn: a graph has too few layers")
			}
			node.Layer, layers = layers[0], layers[1:]
		}
		g.nodes = append(g.nodes, node)
	}
	if len(layers) > 0 {
		return nil, errors.New("nn: a graph has too many layers")
	}
	return g, nil
}

// graphRun is one pass through a graph.
type graphRun struct {
	t       *grad.Tape
	g       *graph
	samples int
	values  []*grad.Var
}

// full returns a shape with the samples as first dimension if there are any.
func (r *graphRun) full(sample bool, shape []int) []int {
	if sample {
		return append([]int{r.samples}, shape...)
	}
	return shape
}

// repeat brings value number k to a shape. sample tells whether the result
// needs the samples as first dimension.
func (r *graphRun) repeat(k int, sample bool, shape []int) *grad.Var {
	v, x := r.g.values[k], r.values[k]
	if v.sample == sample && slices.Equal(v.shape, shape) {
		return x
	}
	if v.sample { // the new dimensions belong between the samples and the others
		inner := slices.Repeat([]int{1}, len(shape)-len(v.shape))
		x = r.t.Reshape(x, r.full(true, append(inner, v.shape...))...)
	}
	return r.t.Expand(x, r.full(sample, shape)...)
}

func (r *graphRun) node(i int) *grad.Var {
	t, n, out := r.t, &r.g.nodes[i], r.g.values[i+1]
	if len(n.In) == 0 {
		return t.Param(r.g.params[i])
	}
	x, from := r.values[n.In[0]], r.g.values[n.In[0]]
	offset := 0 // of the dimensions
	if from.sample {
		offset = 1
	}
	dim := func(d int) int {
		if d < 0 {
			return d
		}
		return d + offset
	}
	switch n.Op {
	case "layer":
		return n.Layer.Forward(t, x)
	case "add", "subtract", "multiply", "divide", "maximum", "minimum", "equal", "less":
		return r.binary(n.Op, n.In[0], n.In[1], out)
	case "matmul":
		return r.matmul(n.In[0], n.In[1], out)
	case "lookup":
		return t.Embedding(x, r.values[n.In[1]])
	case "relu":
		return t.ReLU(x)
	case "sigmoid":
		return t.Sigmoid(x)
	case "tanh":
		return t.Tanh(x)
	case "gelu":
		return t.GELU(x)
	case "silu":
		return t.SiLU(x)
	case "softplus":
		return t.Softplus(x)
	case "mish":
		return t.Mish(x)
	case "hardswish":
		return t.HardSwish(x)
	case "exp":
		return t.Exp(x)
	case "log":
		return t.Log(x)
	case "sqrt":
		return t.Sqrt(x)
	case "abs":
		return t.Abs(x)
	case "erf":
		return t.Erf(x)
	case "softmax":
		return t.Softmax(x)
	case "quantize":
		a := n.Args
		return t.Quantize(x, a[0], int(a[1]), int(a[2]), int(a[3]))
	case "topk":
		values, positions := t.TopK(x, n.Dims[0])
		if len(n.Args) == 0 || n.Args[0] == 0 || t.Err() != nil {
			return values
		}
		p := make([]float32, len(positions))
		for i, v := range positions {
			p[i] = float32(v)
		}
		pt, err := tensor.FromSlice(p, values.Shape()...)
		if err != nil {
			return t.Fail(err)
		}
		return t.Const(pt)
	case "logsoftmax":
		return t.LogSoftmax(x)
	case "scale":
		return t.Scale(x, n.Args[0])
	case "power":
		return t.Pow(x, n.Args[0])
	case "clamp":
		return t.Clamp(x, n.Args[0], n.Args[1])
	case "reshape":
		return t.Reshape(x, r.full(out.sample, out.shape)...)
	case "expand":
		return r.repeat(n.In[0], out.sample, out.shape)
	case "permute":
		order := make([]int, 0, len(n.Dims)+1)
		if from.sample {
			order = append(order, 0)
		}
		for _, d := range n.Dims {
			order = append(order, d+offset)
		}
		return t.Permute(x, order...)
	case "slice":
		return t.Slice(x, dim(n.Dims[0]), n.Dims[1], n.Dims[2])
	case "select":
		return t.Select(x, dim(n.Dims[0]), n.Dims[1:]...)
	case "concat":
		all := make([]*grad.Var, len(n.In))
		for k, in := range n.In {
			all[k] = r.repeat(in, out.sample, r.g.values[in].shape)
		}
		d := n.Dims[0]
		if d >= 0 && out.sample {
			d++
		}
		return t.Concat(d, all...)
	}
	return r.reduce(n, x, from, out) // mean, sum, max
}

// binary computes an operation with two inputs. The tape repeats only the
// second one, and only if the shapes end in the same way.
func (r *graphRun) binary(op string, a, b int, out graphValue) *grad.Var {
	t := r.t
	complete := func(k int) bool {
		v := r.g.values[k]
		return v.sample == out.sample && slices.Equal(v.shape, out.shape)
	}
	swapped := !complete(a) && complete(b) && op != "divide" && op != "less"
	if swapped {
		a, b = b, a
	}
	x := r.repeat(a, out.sample, out.shape)
	y, v := r.values[b], r.g.values[b]
	size, _ := tensor.Size(v.shape)
	ends := len(v.shape) <= len(out.shape) && slices.Equal(v.shape, out.shape[len(out.shape)-len(v.shape):])
	if !complete(b) && (v.sample || size != 1 && !ends) {
		y = r.repeat(b, out.sample, out.shape)
	}
	switch op {
	case "add":
		return t.Add(x, y)
	case "subtract":
		if swapped {
			return t.Scale(t.Sub(x, y), -1)
		}
		return t.Sub(x, y)
	case "multiply":
		return t.Mul(x, y)
	case "divide":
		return t.Div(x, y)
	case "maximum": // x if it is larger, otherwise y
		return t.Add(x, t.ReLU(t.Scale(t.Sub(x, y), -1)))
	case "minimum":
		return t.Sub(x, t.ReLU(t.Sub(x, y)))
	}
	return r.compare(x, y, op == "less")
}

func (r *graphRun) compare(x, y *grad.Var, less bool) *grad.Var {
	if r.t.Err() != nil {
		return x
	}
	z, err := tensor.New(x.Shape()...)
	if err != nil {
		return r.t.Fail(err)
	}
	b := y.Data()
	for i, v := range x.Data() {
		if w := b[i%len(b)]; less && v < w || !less && v == w {
			z.Data()[i] = 1
		}
	}
	return r.t.Const(z)
}

func (r *graphRun) matmul(a, b int, out graphValue) *grad.Var {
	x, y := r.g.values[a], r.g.values[b]
	if !y.sample && len(y.shape) == 2 && (x.sample || !out.sample) {
		return r.t.MatMul(r.values[a], r.values[b]) // one matrix for all
	}
	lead := out.shape[:len(out.shape)-2]
	grow := func(k int, s []int) *grad.Var {
		return r.repeat(k, out.sample, append(slices.Clone(lead), s[len(s)-2:]...))
	}
	return r.t.MatMul(grow(a, x.shape), grow(b, y.shape))
}

// reduce moves the dimensions to the end and computes them together.
func (r *graphRun) reduce(n *Node, x *grad.Var, from, out graphValue) *grad.Var {
	t := r.t
	order, count := []int{0}, 1
	var gone []int
	for _, k := range n.Dims {
		d, _ := dimension(k, from.shape) // checked by Build
		gone = append(gone, d)
		count *= from.shape[d]
	}
	for d := range from.shape {
		if !slices.Contains(gone, d) {
			order = append(order, d+1)
		}
	}
	for _, d := range gone {
		order = append(order, d+1)
	}
	x = t.Permute(x, order...)
	if n.Op == "max" {
		x = t.MaxLast(x, len(gone))
	} else {
		x = t.MeanLast(x, len(gone))
	}
	if n.Op == "sum" {
		x = t.Scale(x, float64(count))
	}
	return t.Reshape(x, r.full(true, out.shape)...)
}
