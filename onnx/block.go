package onnx

import (
	"fmt"
	"slices"
	"strconv"
)

// operators for the nodes of nn.Graph that have one with the same meaning.
var operators = map[string]string{
	"add": "Add", "subtract": "Sub", "multiply": "Mul", "divide": "Div", "maximum": "Max", "minimum": "Min", "matmul": "MatMul",
	"relu": "Relu", "sigmoid": "Sigmoid", "tanh": "Tanh", "exp": "Exp", "log": "Log", "sqrt": "Sqrt", "abs": "Abs", "erf": "Erf",
	"mean": "ReduceMean", "max": "ReduceMax", "sum": "ReduceSum",
}

// node is a value of a graph: a result with or without samples.
type node struct {
	result
	fixed bool // the same for all samples, so its shape in the file is complete
}

// block writes the nodes of nn.Graph.
func (g *graph) block(l layer, path string, x result) (result, error) {
	values := []node{{result: x}}
	layers := l.Layers
	for i, n := range l.Nodes {
		in := make([]node, len(n.In))
		names := make([]string, len(n.In))
		fixed := true
		rank := 0
		for k, from := range n.In {
			in[k] = values[from]
			names[k] = in[k].name
			fixed = fixed && in[k].fixed
			rank = max(rank, len(in[k].shape))
		}
		// line gives values with fewer dimensions the missing ones after the
		// samples, because ONNX compares from the last dimension on.
		line := func() {
			for k, v := range in {
				if !v.fixed && len(v.shape) < rank {
					names[k] = g.reshape(v.name, slices.Concat(slices.Repeat([]int{1}, rank-len(v.shape)), v.shape)...)
				}
			}
		}
		out := node{fixed: fixed}
		offset := 1 // of the dimensions
		if fixed {
			offset = 0
		}
		dim := func(d int) int {
			if d < 0 {
				return d + len(in[0].shape) + offset
			}
			return d + offset
		}
		shape := []int(nil)
		if len(in) > 0 {
			shape = slices.Clone(in[0].shape)
		}
		number := path + strconv.Itoa(i+1) + "."
		switch n.Op {
		case "layer":
			y, err := g.layer(layers[0], number, in[0].result)
			if err != nil {
				return x, fmt.Errorf("node %d (%s): %w", i+1, layers[0].Type, err)
			}
			layers = layers[1:]
			out.result = y
		case "parameter", "constant":
			name := "weight"
			if n.Op == "constant" {
				name = n.Op
			}
			y, err := g.use(number, name)
			if err != nil {
				return x, err
			}
			out.result, out.fixed = result{name: y, shape: n.Dims}, true
		case "add", "subtract", "multiply", "divide", "maximum", "minimum", "equal", "less":
			if !fixed {
				line()
			}
			s, err := common(in[0].shape, in[1].shape)
			if err != nil {
				return x, err
			}
			switch op := operators[n.Op]; n.Op {
			case "equal", "less":
				op = map[string]string{"equal": "Equal", "less": "Less"}[n.Op]
				out.name = g.add("Cast", []string{g.add(op, names)}, attribute{"to", typeFloat})
			default:
				out.name = g.add(op, names)
			}
			out.shape = s
		case "matmul":
			a, b := in[0].shape, in[1].shape
			if len(a) == 1 { // rows
				out.result = result{name: g.add("MatMul", names), shape: []int{b[1]}}
				break
			}
			if !in[1].fixed || len(b) > 2 {
				line()
			}
			s, err := common(a[:len(a)-2], b[:len(b)-2])
			if err != nil {
				return x, err
			}
			out.result = result{name: g.add("MatMul", names), shape: append(s, a[len(a)-2], b[len(b)-1])}
		case "lookup":
			index := g.add("Cast", names[1:], attribute{"to", typeInt})
			out.result = result{name: g.add("Gather", []string{names[0], index}, attribute{"axis", 0}), shape: append(slices.Clone(in[1].shape), shape[1])}
		case "relu", "sigmoid", "tanh", "exp", "log", "sqrt", "abs", "erf":
			out.result = result{name: g.add(operators[n.Op], names), shape: shape}
		case "gelu", "silu", "softplus", "mish", "hardswish":
			y, err := g.layer(layer{Type: n.Op}, "", in[0].result)
			if err != nil {
				return x, err
			}
			out.result = y
		case "softmax":
			out.result = result{name: g.add("Softmax", names, attribute{"axis", -1}), shape: shape}
		case "quantize":
			out.result = result{name: g.quantize(names[0], n.Args), shape: shape}
		case "topk":
			shape[len(shape)-1] = n.Dims[0]
			values, positions := g.twice("TopK", []string{names[0], g.ints(n.Dims[0])}, attribute{"axis", -1})
			if len(n.Args) == 1 && n.Args[0] == 1 {
				values = g.add("Cast", []string{positions}, attribute{"to", typeFloat})
			}
			out.result = result{name: values, shape: shape}
		case "logsoftmax":
			out.result = result{name: g.add("LogSoftmax", names, attribute{"axis", -1}), shape: shape}
		case "scale":
			out.result = result{name: g.add("Mul", append(names, g.scalar(n.Args[0]))), shape: shape}
		case "power":
			out.result = result{name: g.add("Pow", append(names, g.scalar(n.Args[0]))), shape: shape}
		case "clamp":
			out.result = result{name: g.add("Clip", append(names, g.scalar(n.Args[0]), g.scalar(n.Args[1]))), shape: shape}
		case "reshape":
			to := n.Dims
			if !fixed {
				to = append([]int{-1}, to...)
			}
			out.result = result{name: g.add("Reshape", []string{names[0], g.ints(to...)}), shape: n.Dims}
		case "expand":
			rank = len(n.Dims)
			to := n.Dims
			if !fixed {
				line()
				to = append([]int{1}, to...)
			}
			out.result = result{name: g.add("Expand", []string{names[0], g.ints(to...)}), shape: n.Dims}
		case "permute":
			var order []int
			if !fixed {
				order = append(order, 0)
			}
			for k, d := range n.Dims {
				order = append(order, d+offset)
				shape[k] = in[0].shape[d]
			}
			out.result = result{name: g.transpose(names[0], order...), shape: shape}
		case "slice":
			d := dim(n.Dims[0])
			shape[d-offset] = n.Dims[2] - n.Dims[1]
			out.result = result{name: g.slice(names[0], d, n.Dims[1], n.Dims[2]), shape: shape}
		case "select":
			d := dim(n.Dims[0])
			shape[d-offset] = len(n.Dims) - 1
			out.result = result{name: g.add("Gather", []string{names[0], g.ints(n.Dims[1:]...)}, attribute{"axis", d}), shape: shape}
		case "concat":
			d := dim(n.Dims[0])
			shape[d-offset] = 0
			samples := ""
			for k, v := range in {
				shape[d-offset] += v.shape[d-offset]
				if v.fixed && !fixed { // once for every sample
					if samples == "" {
						samples = g.samples(in)
					}
					to := g.concat(0, samples, g.ints(v.shape...))
					names[k] = g.add("Expand", []string{v.name, to})
				}
			}
			out.result = result{name: g.concat(d, names...), shape: shape}
		case "mean", "sum", "max":
			keep := len(n.Args) == 1 && n.Args[0] == 1
			var dims, left []int
			for _, k := range n.Dims {
				dims = append(dims, dim(k))
			}
			for k, d := range shape {
				switch {
				case !slices.Contains(dims, k+1):
					left = append(left, d)
				case keep:
					left = append(left, 1)
				}
			}
			settings := []attribute{{"keepdims", 0}}
			if keep {
				settings[0].value = 1
			}
			if n.Op == "sum" {
				names = append(names, g.ints(dims...))
			} else {
				settings = append(settings, attribute{"axes", dims})
			}
			y := g.add(operators[n.Op], names, settings...)
			if len(left) == 0 {
				left = []int{1}
				y = g.reshape(y, 1)
			}
			out.result = result{name: y, shape: left}
		default:
			return x, fmt.Errorf("the operation %q cannot be exported", n.Op)
		}
		values = append(values, out)
	}
	return values[len(values)-1].result, nil
}

// samples returns the number of samples as a shape.
func (g *graph) samples(in []node) string {
	for _, v := range in {
		if !v.fixed {
			return g.slice(g.add("Shape", []string{v.name}), 0, 0, 1)
		}
	}
	return ""
}
