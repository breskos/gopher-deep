package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"testing"
)

// This file runs ONNX models as the operators are specified, slowly and without
// any code of the library. It knows only what the export uses.

type field struct {
	number int
	varint uint64
	data   []byte
}

func fields(t *testing.T, b []byte) []field {
	t.Helper()
	var out []field
	for len(b) > 0 {
		tag, n := binary.Uvarint(b)
		b = b[n:]
		f := field{number: int(tag >> 3)}
		switch tag & 7 {
		case 0:
			f.varint, n = binary.Uvarint(b)
			b = b[n:]
		case 2:
			size, n := binary.Uvarint(b)
			f.data, b = b[n:n+int(size)], b[n+int(size):]
		case 5:
			f.varint, b = uint64(binary.LittleEndian.Uint32(b)), b[4:]
		default:
			t.Fatalf("wire type %d", tag&7)
		}
		out = append(out, f)
	}
	return out
}

// array holds all types as float64.
type slowArray struct {
	shape []int
	v     []float64
	kind  int // of constants with whole numbers of 8 or 16 bits
}

type slowOperator struct {
	op          string
	in, out     []string
	ints        map[string][]int
	floatValues map[string]float64
	text        map[string]string
}

type model struct {
	nodes    []slowOperator
	values   map[string]slowArray
	in, out  string
	metadata map[string]string
}

func decode(t *testing.T, b []byte) model {
	t.Helper()
	m := model{values: map[string]slowArray{}, metadata: map[string]string{}}
	for _, f := range fields(t, b) {
		switch f.number {
		case 14:
			e := fields(t, f.data)
			m.metadata[string(e[0].data)] = string(e[1].data)
		case 7:
			for _, f := range fields(t, f.data) {
				switch f.number {
				case 1:
					m.nodes = append(m.nodes, decodeNode(t, f.data))
				case 5:
					name, a := decodeTensor(t, f.data)
					if _, ok := m.values[name]; ok {
						t.Fatalf("constant %q exists twice", name)
					}
					m.values[name] = a
				case 11:
					m.in = string(fields(t, f.data)[0].data)
				case 12:
					m.out = string(fields(t, f.data)[0].data)
				}
			}
		}
	}
	return m
}

func decodeTensor(t *testing.T, b []byte) (name string, a slowArray) {
	kind := 0
	var raw []byte
	for _, f := range fields(t, b) {
		switch f.number {
		case 1:
			a.shape = append(a.shape, int(f.varint))
		case 2:
			kind = int(f.varint)
		case 8:
			name = string(f.data)
		case 9:
			raw = f.data
		}
	}
	a.kind = kind
	switch kind {
	case typeFloat:
		for ; len(raw) > 0; raw = raw[4:] {
			a.v = append(a.v, float64(math.Float32frombits(binary.LittleEndian.Uint32(raw))))
		}
	case kindUint8:
		for _, b := range raw {
			a.v = append(a.v, float64(b))
		}
	case kindInt8:
		for _, b := range raw {
			a.v = append(a.v, float64(int8(b)))
		}
	case kindUint16, kindInt16:
		for ; len(raw) > 0; raw = raw[2:] {
			v := float64(binary.LittleEndian.Uint16(raw))
			if kind == kindInt16 {
				v = float64(int16(binary.LittleEndian.Uint16(raw)))
			}
			a.v = append(a.v, v)
		}
	default:
		for ; len(raw) > 0; raw = raw[8:] {
			a.v = append(a.v, float64(int64(binary.LittleEndian.Uint64(raw))))
		}
	}
	if len(a.v) != product(a.shape) {
		t.Fatalf("constant %q: %d values for %v", name, len(a.v), a.shape)
	}
	return name, a
}

func decodeNode(t *testing.T, b []byte) slowOperator {
	o := slowOperator{ints: map[string][]int{}, floatValues: map[string]float64{}, text: map[string]string{}}
	for _, f := range fields(t, b) {
		switch f.number {
		case 1:
			o.in = append(o.in, string(f.data))
		case 2:
			o.out = append(o.out, string(f.data))
		case 4:
			o.op = string(f.data)
		case 5:
			name := ""
			for _, f := range fields(t, f.data) {
				switch f.number {
				case 1:
					name = string(f.data)
				case 2:
					o.floatValues[name] = float64(math.Float32frombits(uint32(f.varint)))
				case 3, 8:
					o.ints[name] = append(o.ints[name], int(int64(f.varint)))
				case 4:
					o.text[name] = string(f.data)
				}
			}
		}
	}
	return o
}

// each calls f with every index of a shape.
func each(shape []int, f func(at []int)) {
	at := make([]int, len(shape))
	for range product(shape) {
		f(at)
		for d := len(at) - 1; d >= 0; d-- {
			if at[d]++; at[d] < shape[d] {
				break
			}
			at[d] = 0
		}
	}
}

// get returns a value; smaller shapes are repeated as ONNX prescribes.
func (a slowArray) get(at []int) float64 {
	i := 0
	for d, n := range a.shape {
		k := at[len(at)-len(a.shape)+d]
		if n == 1 {
			k = 0
		}
		i = i*n + k
	}
	return a.v[i]
}

func build(shape []int, f func(at []int) float64) slowArray {
	a := slowArray{shape: slices.Clone(shape)}
	each(shape, func(at []int) { a.v = append(a.v, f(at)) })
	return a
}

func broadcast(a, b []int) []int {
	if len(a) < len(b) {
		a, b = b, a
	}
	out := slices.Clone(a)
	for d := range b {
		k := len(a) - len(b) + d
		out[k] = max(out[k], b[d])
	}
	return out
}

func (m model) run(t *testing.T, x slowArray) slowArray {
	t.Helper()
	m.values[m.in] = x
	for _, n := range m.nodes {
		in := make([]slowArray, len(n.in))
		for i, name := range n.in {
			v, ok := m.values[name]
			if !ok && name != "" {
				t.Fatalf("%s uses the unknown value %q", n.op, name)
			}
			in[i] = v
		}
		if _, ok := m.values[n.out[0]]; ok {
			t.Fatalf("%q is computed twice", n.out[0])
		}
		if n.op == "TopK" {
			m.values[n.out[0]], m.values[n.out[1]] = topK(in[0], int(in[1].v[0]))
			continue
		}
		m.values[n.out[0]] = compute(t, n, in)
	}
	return m.values[m.out]
}

func one(n slowOperator, name string, otherwise int) int {
	if v, ok := n.ints[name]; ok {
		return v[0]
	}
	return otherwise
}

func compute(t *testing.T, n slowOperator, in []slowArray) slowArray {
	x := in[0]
	each1 := func(f func(v float64) float64) slowArray {
		return build(x.shape, func(at []int) float64 { return f(x.get(at)) })
	}
	each2 := func(f func(a, b float64) float64) slowArray {
		return build(broadcast(x.shape, in[1].shape), func(at []int) float64 { return f(x.get(at), in[1].get(at)) })
	}
	sigmoid := func(v float64) float64 { return 1 / (1 + math.Exp(-v)) }
	truth := func(b bool) float64 {
		if b {
			return 1
		}
		return 0
	}
	switch n.op {
	case "Identity":
		return x
	case "Cast":
		if n.ints["to"][0] == typeInt {
			return each1(math.Trunc)
		}
		return x
	case "Relu":
		return each1(func(v float64) float64 { return max(v, 0) })
	case "Round":
		return each1(math.RoundToEven)
	case "QuantizeLinear":
		// The range follows from the zero, which tells the type.
		z, low, high := in[2].v[0], 0.0, 255.0
		switch in[2].kind {
		case kindInt8:
			low, high = -128, 127
		case kindUint16:
			high = 65535
		case kindInt16:
			low, high = -32768, 32767
		}
		return each1(func(v float64) float64 { return min(max(math.RoundToEven(v/in[1].v[0])+z, low), high) })
	case "DequantizeLinear":
		return each1(func(v float64) float64 { return (v - in[2].v[0]) * in[1].v[0] })
	case "Sigmoid":
		return each1(sigmoid)
	case "Tanh":
		return each1(math.Tanh)
	case "Erf":
		return each1(math.Erf)
	case "Sqrt":
		return each1(math.Sqrt)
	case "Not":
		return each1(func(v float64) float64 { return 1 - v })
	case "LeakyRelu":
		return each1(func(v float64) float64 {
			if v < 0 {
				return v * n.floatValues["alpha"]
			}
			return v
		})
	case "Softplus":
		return each1(func(v float64) float64 { return math.Log1p(math.Exp(v)) })
	case "HardSigmoid":
		return each1(func(v float64) float64 { return min(max(v*n.floatValues["alpha"]+n.floatValues["beta"], 0), 1) })
	case "PRelu":
		return each2(func(v, slope float64) float64 {
			if v < 0 {
				return v * slope
			}
			return v
		})
	case "Clip":
		return each1(func(v float64) float64 { return min(max(v, in[1].v[0]), in[2].v[0]) })
	case "Add":
		return each2(func(a, b float64) float64 { return a + b })
	case "Sub":
		return each2(func(a, b float64) float64 { return a - b })
	case "Mul":
		return each2(func(a, b float64) float64 { return a * b })
	case "Div":
		return each2(func(a, b float64) float64 { return a / b })
	case "Max":
		return each2(math.Max)
	case "Equal":
		return each2(func(a, b float64) float64 { return truth(a == b) })
	case "MatMul":
		inner := x.shape[len(x.shape)-1]
		shape := append(slices.Clone(x.shape[:len(x.shape)-1]), in[1].shape[len(in[1].shape)-1])
		return build(shape, func(at []int) (s float64) {
			a, b := slices.Clone(at), slices.Clone(at)
			for k := range inner {
				a[len(a)-1], b[len(b)-2] = k, k
				s += x.get(a) * in[1].get(b)
			}
			return s
		})
	case "Reshape":
		shape, known := make([]int, len(in[1].v)), 1
		for i, v := range in[1].v {
			if shape[i] = int(v); shape[i] > 0 {
				known *= shape[i]
			}
		}
		for i := range shape {
			if shape[i] < 0 {
				shape[i] = len(x.v) / known
			}
		}
		if product(shape) != len(x.v) {
			t.Fatalf("Reshape of %v to %v", x.shape, shape)
		}
		return slowArray{shape: shape, v: x.v}
	case "Transpose":
		order := n.ints["perm"]
		shape := make([]int, len(order))
		for i, d := range order {
			shape[i] = x.shape[d]
		}
		return build(shape, func(at []int) float64 {
			from := make([]int, len(at))
			for i, d := range order {
				from[d] = at[i]
			}
			return x.get(from)
		})
	case "Concat":
		axis, shape := n.ints["axis"][0], slices.Clone(x.shape)
		for _, a := range in[1:] {
			shape[axis] += a.shape[axis]
		}
		return build(shape, func(at []int) float64 {
			at = slices.Clone(at)
			i := 0
			for ; at[axis] >= in[i].shape[axis]; i++ {
				at[axis] -= in[i].shape[axis]
			}
			return in[i].get(at)
		})
	case "Slice":
		from, to, axis := int(in[1].v[0]), int(in[2].v[0]), int(in[3].v[0])
		shape := slices.Clone(x.shape)
		shape[axis] = to - from
		return build(shape, func(at []int) float64 {
			at = slices.Clone(at)
			at[axis] += from
			return x.get(at)
		})
	case "Gather":
		axis := n.ints["axis"][0]
		shape := slices.Concat(x.shape[:axis], in[1].shape, x.shape[axis+1:])
		k := len(in[1].shape)
		return build(shape, func(at []int) float64 {
			return x.get(slices.Concat(at[:axis], []int{int(in[1].get(at[axis : axis+k]))}, at[axis+k:]))
		})
	case "ReduceMean", "ReduceMax", "ReduceSum":
		axis := 0
		if n.op == "ReduceSum" {
			axis = int(in[1].v[0])
		} else {
			axis = n.ints["axes"][0]
		}
		if axis < 0 {
			axis += len(x.shape)
		}
		size, shape := x.shape[axis], slices.Clone(x.shape)
		shape[axis] = 1
		y := build(shape, func(at []int) float64 {
			at = slices.Clone(at)
			sum, top := 0.0, math.Inf(-1)
			for k := range size {
				at[axis] = k
				sum, top = sum+x.get(at), max(top, x.get(at))
			}
			switch n.op {
			case "ReduceMax":
				return top
			case "ReduceMean":
				return sum / float64(size)
			}
			return sum
		})
		if one(n, "keepdims", 1) == 0 {
			y.shape = slices.Delete(y.shape, axis, axis+1)
		}
		return y
	case "Softmax":
		size, y := x.shape[len(x.shape)-1], slowArray{shape: x.shape, v: slices.Clone(x.v)}
		for o := 0; o < len(y.v); o += size {
			row, top, sum := y.v[o:o+size], slices.Max(y.v[o:o+size]), 0.0
			for i := range row {
				row[i] = math.Exp(row[i] - top)
				sum += row[i]
			}
			for i := range row {
				row[i] /= sum
			}
		}
		return y
	case "BatchNormalization":
		return build(x.shape, func(at []int) float64 {
			c := at[1]
			return (x.get(at)-in[3].v[c])/math.Sqrt(in[4].v[c]+n.floatValues["epsilon"])*in[1].v[c] + in[2].v[c]
		})
	case "InstanceNormalization":
		size, y := product(x.shape[2:]), slowArray{shape: x.shape, v: slices.Clone(x.v)}
		for o := 0; o < len(y.v); o += size {
			var mean, variance float64
			for _, v := range y.v[o : o+size] {
				mean += v / float64(size)
			}
			for _, v := range y.v[o : o+size] {
				variance += (v - mean) * (v - mean) / float64(size)
			}
			c := o / size % x.shape[1]
			for i := o; i < o+size; i++ {
				y.v[i] = (y.v[i]-mean)/math.Sqrt(variance+n.floatValues["epsilon"])*in[1].v[c] + in[2].v[c]
			}
		}
		return y
	case "GlobalAveragePool":
		shape := slices.Repeat([]int{1}, len(x.shape))
		copy(shape, x.shape[:2])
		size := product(x.shape[2:])
		return build(shape, func(at []int) (s float64) {
			for i := range size {
				s += x.v[(at[0]*x.shape[1]+at[1])*size+i] / float64(size)
			}
			return s
		})
	case "Resize":
		if n.text["mode"] != "nearest" || n.text["nearest_mode"] != "floor" || n.text["coordinate_transformation_mode"] != "asymmetric" {
			t.Fatalf("Resize with %v", n.text)
		}
		shape := slices.Clone(x.shape)
		for i, s := range in[2].v {
			shape[i] = int(float64(shape[i]) * s)
		}
		return build(shape, func(at []int) float64 {
			at = slices.Clone(at)
			for i, s := range in[2].v {
				at[i] = int(math.Floor(float64(at[i]) / s))
			}
			return x.get(at)
		})
	case "Conv", "MaxPool", "AveragePool":
		return convolve(n, in)
	case "ConvTranspose":
		return convolveTransposed(n, in)
	case "GRU", "LSTM":
		return recur(t, n, in)
	}
	t.Fatalf("unknown slowOperator %s", n.op)
	return slowArray{}
}

// convolve handles any number of dimensions.
func convolve(n slowOperator, in []slowArray) slowArray {
	x, kernel, strides, pads := in[0], n.ints["kernel_shape"], n.ints["strides"], n.ints["pads"]
	shape, gaps := slices.Clone(x.shape), n.ints["dilations"]
	if gaps == nil {
		gaps = slices.Repeat([]int{1}, len(kernel))
	}
	if n.op == "Conv" {
		shape[1] = in[1].shape[0]
	}
	for d := range kernel {
		shape[d+2] = (x.shape[d+2]+pads[d]+pads[d+len(kernel)]-(kernel[d]-1)*gaps[d]-1)/strides[d] + 1
	}
	groups := one(n, "group", 1)
	return build(shape, func(at []int) float64 {
		sum, top := 0.0, math.Inf(-1)
		from := slices.Clone(at)
		channels, first := 1, at[1]
		if n.op == "Conv" {
			channels = x.shape[1] / groups
			first = at[1] / (shape[1] / groups) * channels
		}
		for c := range channels {
			from[1] = first + c
			each(kernel, func(k []int) {
				for d := range k {
					from[d+2] = at[d+2]*strides[d] - pads[d] + k[d]*gaps[d]
					if from[d+2] < 0 || from[d+2] >= x.shape[d+2] {
						return
					}
				}
				v := x.get(from)
				top = max(top, v)
				if n.op == "Conv" {
					v *= in[1].get(append([]int{at[1], c}, k...))
				}
				sum += v
			})
		}
		switch n.op {
		case "MaxPool":
			return top
		case "AveragePool": // with count_include_pad
			return sum / float64(product(kernel))
		}
		if len(in) > 2 {
			sum += in[2].v[at[1]]
		}
		return sum
	})
}

func convolveTransposed(n slowOperator, in []slowArray) slowArray {
	x, w, strides, pads := in[0], in[1], n.ints["strides"], n.ints["pads"]
	shape := []int{x.shape[0], w.shape[1]}
	for d := range strides {
		shape = append(shape, (x.shape[d+2]-1)*strides[d]+w.shape[d+2]-2*pads[d])
	}
	y := build(shape, func(at []int) float64 {
		if len(in) > 2 {
			return in[2].v[at[1]]
		}
		return 0
	})
	each(x.shape, func(at []int) {
		each(w.shape[1:], func(k []int) {
			to := at[0]*shape[1] + k[0]
			for d := range strides {
				p := at[d+2]*strides[d] - pads[d] + k[d+1]
				if p < 0 || p >= shape[d+2] {
					return
				}
				to = to*shape[d+2] + p
			}
			y.v[to] += x.get(at) * w.get(append([]int{at[1]}, k...))
		})
	})
	return y
}

func recur(t *testing.T, n slowOperator, in []slowArray) slowArray {
	x, w, r, b := in[0], in[1], in[2], in[3]
	h := n.ints["hidden_size"][0]
	directions := map[string]int{"forward": 1, "bidirectional": 2}[n.text["direction"]]
	if directions != w.shape[0] {
		t.Fatalf("%v directions for weights %v", n.text, w.shape)
	}
	if n.op == "GRU" && one(n, "linear_before_reset", 0) != 1 {
		t.Fatal("GRU without linear_before_reset")
	}
	gates := w.shape[1] / h
	sigmoid := func(v float64) float64 { return 1 / (1 + math.Exp(-v)) }
	y := slowArray{shape: []int{x.shape[0], directions, x.shape[1], h}}
	y.v = make([]float64, product(y.shape))
	for d := range directions {
		for batch := range x.shape[1] {
			state, cell := make([]float64, h), make([]float64, h)
			for s := range x.shape[0] {
				if d == 1 {
					s = x.shape[0] - 1 - s
				}
				gx, gh := make([]float64, gates*h), make([]float64, gates*h)
				for i := range gx {
					gx[i], gh[i] = b.get([]int{d, i}), b.get([]int{d, gates*h + i})
					for k := range w.shape[2] {
						gx[i] += w.get([]int{d, i, k}) * x.get([]int{s, batch, k})
					}
					for k := range h {
						gh[i] += r.get([]int{d, i, k}) * state[k]
					}
				}
				next := make([]float64, h)
				for k := range h {
					sum := func(gate int) float64 { return gx[gate*h+k] + gh[gate*h+k] }
					if n.op == "GRU" { // z, r, h
						z, reset := sigmoid(sum(0)), sigmoid(sum(1))
						next[k] = (1-z)*math.Tanh(gx[2*h+k]+reset*gh[2*h+k]) + z*state[k]
					} else { // i, o, f, c
						cell[k] = sigmoid(sum(2))*cell[k] + sigmoid(sum(0))*math.Tanh(sum(3))
						next[k] = sigmoid(sum(1)) * math.Tanh(cell[k])
					}
				}
				state = next
				copy(y.v[((s*directions+d)*x.shape[1]+batch)*h:], state)
			}
		}
	}
	return y
}

func (a slowArray) String() string { return fmt.Sprint(a.shape) }

// topK returns the k largest values of the last dimension and their positions.
func topK(x slowArray, k int) (values, positions slowArray) {
	n := x.shape[len(x.shape)-1]
	shape := slices.Clone(x.shape)
	shape[len(shape)-1] = k
	values, positions = slowArray{shape: shape}, slowArray{shape: shape}
	for row := range len(x.v) / n {
		v := x.v[row*n : row*n+n]
		order := make([]int, n)
		for i := range order {
			order[i] = i
		}
		slices.SortStableFunc(order, func(a, b int) int {
			if v[a] > v[b] {
				return -1
			}
			if v[a] < v[b] {
				return 1
			}
			return 0
		})
		for _, p := range order[:k] {
			values.v, positions.v = append(values.v, v[p]), append(positions.v, float64(p))
		}
	}
	return values, positions
}
