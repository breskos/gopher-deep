package onnx

import (
	"fmt"
	"math"
	"slices"
)

// grid tells that the values stand for the whole numbers of a file with 8 bits:
// the number is value/scale + zero.
type grid struct {
	scale, zero float64
	low, high   int
	// dynamic is not zero if the scale comes from the values themselves
	// (DynamicQuantizeLinear). The values are those before rounding then.
	dynamic int
}

// limits returns the range of whole numbers of a type.
func limits(kind int) (low, high int, ok bool) {
	switch kind {
	case kindUint8:
		return 0, 255, true
	case kindInt8:
		return -128, 127, true
	case kindUint16:
		return 0, 65535, true
	case kindInt16:
		return -32768, 32767, true
	}
	return 0, 0, false
}

// quantizing lists the operators that may get values with 8 bits.
var quantizing = []string{"DequantizeLinear", "QLinearConv", "QLinearMatMul", "MatMulInteger", "ConvInteger", "MaxPool"}

// single returns the only value of a constant.
func single(v value, what string) (float64, error) {
	a, err := known(v, what)
	if err != nil {
		return 0, err
	}
	if a.len() != 1 {
		return 0, unsupported("%s for every channel of values that depend on the input", what)
	}
	return a.at(0), nil
}

// zeroOf returns the zero of QuantizeLinear and similar ones, and the type of the
// numbers.
func zeroOf(o operator, z, scale value) (*array, int, error) {
	kind := o.int("output_dtype", kindUint8)
	s, err := known(scale, "the scale")
	if err != nil {
		return nil, 0, err
	}
	if z.absent {
		return newArray(true, s.shape), kind, nil
	}
	a, err := known(z, "the zero")
	if err != nil {
		return nil, 0, err
	}
	if a.len() != s.len() {
		return nil, 0, fmt.Errorf("%w: %d zeros for %d scales", ErrFormat, a.len(), s.len())
	}
	return a, a.kind, nil
}

// steps returns the distance between two values that share a scale, or zero if all
// values share one.
func steps(shape []int, scales, axis int) (int, error) {
	if scales == 1 {
		return 0, nil
	}
	if axis < 0 {
		axis += len(shape)
	}
	if axis < 0 || axis >= len(shape) || shape[axis] != scales {
		return 0, fmt.Errorf("%w: %d scales for %v", ErrFormat, scales, shape)
	}
	return strides(shape)[axis], nil
}

// quantize translates QuantizeLinear.
func (r *importer) quantize(o operator, in []value) (value, error) {
	x := in[0]
	zero, kind, err := zeroOf(o, optional(in, 2), in[1])
	if err != nil {
		return x, err
	}
	scale := in[1].known
	low, high, ok := limits(kind)
	if !ok || o.int("block_size", 0) != 0 {
		return x, unsupported("numbers of type %d", kind)
	}
	if !scale.all(func(v float64) bool { return v > 0 && !math.IsInf(v, 0) }) {
		return x, fmt.Errorf("%w: scales %v", ErrFormat, scale.float32s())
	}
	if x.known != nil {
		step, err := steps(x.known.shape, scale.len(), o.int("axis", 1))
		if err != nil {
			return x, err
		}
		y := newArray(true, x.known.shape)
		y.kind = kind
		for i := range y.ints {
			k := 0
			if step > 0 {
				k = i / step % scale.len()
			}
			q := math.RoundToEven(x.known.at(i)/scale.at(k)) + zero.at(k)
			y.ints[i] = int64(min(max(q, float64(low)), float64(high)))
		}
		return constant(y), nil
	}
	if scale.len() != 1 {
		return x, unsupported("a scale for every channel of values that depend on the input")
	}
	return r.round(x, scale.at(0), zero.at(0), low, high), nil
}

// round puts values on a grid.
func (r *importer) round(x value, scale, zero float64, low, high int) value {
	y := r.emit("quantize", x.inner, nil, []float64{scale, zero, float64(low), float64(high)}, x)
	y.grid = &grid{scale: scale, zero: zero, low: low, high: high}
	return y
}

// unround turns the values of a grid into those that the numbers minus zero stand
// for with a scale. A dynamic grid needs its own scale and zero.
func (r *importer) unround(x, scale, zero value) (value, error) {
	g := x.grid
	y := x
	y.grid = nil
	if g.dynamic != 0 {
		if scale.dyn != g.dynamic || scale.power != 1 || zero.dyn != g.dynamic || !zero.zero {
			return x, unsupported("values with 8 bits and another scale than their own")
		}
		return y, nil
	}
	s, err := single(scale, "the scale")
	if err != nil {
		return x, err
	}
	z := 0.0
	if !zero.absent {
		if z, err = single(zero, "the zero"); err != nil {
			return x, err
		}
	}
	if s == g.scale && z == g.zero {
		return y, nil
	}
	// (value/scale + zero - z)·s
	return r.shift(r.scale(y, s/g.scale), (g.zero-z)*s), nil
}

// dequantized returns (a - zero)·scale, with a scale for every entry of one
// dimension or one for all.
func dequantized(a, scale, zero *array, axis int) (*array, error) {
	step, err := steps(a.shape, scale.len(), axis)
	if err != nil {
		return nil, err
	}
	if zero.len() != scale.len() {
		return nil, fmt.Errorf("%w: %d zeros for %d scales", ErrFormat, zero.len(), scale.len())
	}
	y := newArray(false, a.shape)
	for i := range y.floats {
		k := 0
		if step > 0 {
			k = i / step % scale.len()
		}
		y.floats[i] = float32((a.at(i) - zero.at(k)) * scale.at(k))
	}
	y.trained = len(a.shape) > 1
	return y, nil
}

// real returns the values that numbers of 8 bits stand for: constants, or values
// on a grid.
func (r *importer) real(x, scale, zero value, axis int) (value, error) {
	if x.grid != nil {
		return r.unround(x, scale, zero)
	}
	a, err := known(x, "values with 8 bits without a scale")
	if err != nil {
		return x, err
	}
	s, err := known(scale, "the scale")
	if err != nil {
		return x, err
	}
	z := newArray(true, s.shape)
	if !zero.absent {
		if z, err = known(zero, "the zero"); err != nil {
			return x, err
		}
	}
	y, err := dequantized(a, s, z, axis)
	if err != nil {
		return x, err
	}
	return constant(y), nil
}

// qlinear translates QLinearConv and QLinearMatMul: the values with 8 bits are
// turned into others, computed with and rounded again.
func (r *importer) qlinear(o operator, in []value) (value, error) {
	weightAxis, op := 1, "MatMul" // the scales of a matrix belong to its columns
	if o.op == "QLinearConv" {
		weightAxis, op = 0, "Conv"
	}
	x, err := r.real(in[0], in[1], in[2], 1)
	if err != nil {
		return x, err
	}
	w, err := r.real(in[3], in[4], in[5], weightAxis)
	if err != nil {
		return x, err
	}
	inner := o
	inner.op = op
	var y value
	if op == "MatMul" {
		y, err = r.matmul(inner, x, w)
	} else {
		args := []value{x, w}
		if b := optional(in, 8); !b.absent {
			bias, err := known(b, "the bias")
			if err != nil {
				return x, err
			}
			xs, err := single(in[1], "the scale")
			if err != nil {
				return x, err
			}
			ws := in[4].known
			out := newArray(false, bias.shape)
			for i := range out.floats {
				out.floats[i] = float32(bias.at(i) * xs * ws.at(i%ws.len()))
			}
			out.trained = true
			args = append(args, constant(out))
		}
		y, err = r.conv(inner, args)
	}
	if err != nil {
		return y, err
	}
	zero, kind, err := zeroOf(o, optional(in, 7), in[6])
	if err != nil {
		return y, err
	}
	s, err := single(in[6], "the scale")
	if err != nil {
		return y, err
	}
	low, high, ok := limits(kind)
	if !ok || zero.len() != 1 {
		return y, unsupported("numbers of type %d", kind)
	}
	return r.round(y, s, zero.at(0), low, high), nil
}

// integers turns an input of MatMulInteger or ConvInteger into values that stand
// for the numbers minus zero.
func (r *importer) integers(x, zero value, axis int) (value, error) {
	g := x.grid
	switch {
	case g != nil && g.dynamic != 0:
		if zero.dyn != g.dynamic || !zero.zero {
			return x, unsupported("values with 8 bits and another zero than their own")
		}
		y := x
		y.grid, y.dyn, y.power = nil, g.dynamic, -1 // value/scale
		return y, nil
	case g != nil:
		z := 0.0
		if !zero.absent {
			var err error
			if z, err = single(zero, "the zero"); err != nil {
				return x, err
			}
		}
		y := x
		y.grid = nil
		return r.shift(r.scale(y, 1/g.scale), g.zero-z), nil
	}
	a, err := known(x, "values with 8 bits without a scale")
	if err != nil {
		return x, err
	}
	z := newArray(true, []int{1})
	if !zero.absent {
		if z, err = known(zero, "the zero"); err != nil {
			return x, err
		}
	}
	one := newArray(false, z.shape)
	for i := range one.floats {
		one.floats[i] = 1
	}
	y, err := dequantized(a, one, z, axis)
	if err != nil {
		return x, err
	}
	return constant(y), nil
}

// integer translates MatMulInteger and ConvInteger.
func (r *importer) integer(o operator, in []value) (value, error) {
	weightAxis, op := 1, "MatMul"
	if o.op == "ConvInteger" {
		weightAxis, op = 0, "Conv"
	}
	x, err := r.integers(in[0], optional(in, 2), 1)
	if err != nil {
		return x, err
	}
	w, err := r.integers(in[1], optional(in, 3), weightAxis)
	if err != nil {
		return x, err
	}
	if w.dyn != 0 {
		return x, unsupported("weights with a scale that the values decide")
	}
	inner := o
	inner.op = op
	plain := x
	plain.dyn, plain.power = 0, 0
	var y value
	if op == "MatMul" {
		y, err = r.matmul(inner, plain, w)
	} else {
		y, err = r.conv(inner, []value{plain, w})
	}
	y.dyn, y.power = x.dyn, x.power
	return y, err
}

// dynamic translates DynamicQuantizeLinear. Its scale and zero depend on the largest
// and smallest of all values, also of the other samples. Here the values are not
// rounded at all and keep the scale as a name, which the products that follow take
// out again. So the results are as exact as those of the network without 8 bits.
func (r *importer) dynamic(x value) ([]value, error) {
	if x.known != nil {
		return nil, unsupported("constant values")
	}
	id := r.current + 1
	y := x
	y.grid = &grid{scale: 1, low: 0, high: 255, dynamic: id}
	scale := constant(numbers(1).convert(false).reshape(nil))
	scale.dyn, scale.power = id, 1
	zero := constant(numbers(0).reshape(nil))
	zero.kind, zero.dyn, zero.zero = kindUint8, id, true
	return []value{y, scale, zero}, nil
}

// rescaled multiplies values of which some contain the scale of DynamicQuantizeLinear.
func (r *importer) rescaled(a, b value) (value, error) {
	id := a.dyn
	if id == 0 || b.dyn != 0 && b.dyn != id {
		id = b.dyn
	}
	if a.dyn != 0 && b.dyn != 0 && a.dyn != b.dyn {
		return a, unsupported("the scales of two values with 8 bits in one product")
	}
	power := a.power + b.power
	pa, pb := a, b
	pa.dyn, pa.power, pa.zero, pb.dyn, pb.power, pb.zero = 0, 0, false, 0, 0, false
	y, err := r.binary("multiply", pa, pb)
	if power != 0 {
		y.dyn, y.power = id, power
	}
	return y, err
}

// topK translates TopK.
func (r *importer) topK(o operator, in []value) ([]value, error) {
	x := in[0]
	ks, err := known(in[1], "the number")
	if err != nil {
		return nil, err
	}
	if ks.len() != 1 {
		return nil, fmt.Errorf("%w: %d numbers", ErrFormat, ks.len())
	}
	k, largest := int(ks.at(0)), o.int("largest", 1) != 0
	d, err := x.axis(o.int("axis", -1))
	if err != nil {
		return nil, err
	}
	if k < 1 || k > x.inner[d] {
		return nil, fmt.Errorf("%w: %d of %d values", ErrFormat, k, x.inner[d])
	}
	if x.known != nil {
		values, positions := topKnown(x.known, d, k, largest)
		return []value{constant(values), constant(positions)}, r.spend(values.len())
	}
	last := len(x.inner) - 1
	order := make([]int, len(x.inner))
	for i := range order {
		order[i] = i
	}
	order[d], order[last] = last, d // the same order turns it back
	v := r.permute(x, order)
	if !largest {
		v = r.scale(v, -1)
	}
	out := slices.Clone(v.inner)
	out[last] = k
	values := r.emit("topk", out, []int{k}, nil, v)
	positions := r.emit("topk", out, []int{k}, []float64{1}, v)
	if !largest {
		values = r.scale(values, -1)
	}
	values, positions = r.permute(values, order), r.permute(positions, order)
	positions.kind = kindInt64 // whole numbers already, not rounded fractions
	return []value{values, positions}, nil
}

// topKnown is TopK for constants.
func topKnown(x *array, d, k int, largest bool) (values, positions *array) {
	shape := slices.Clone(x.shape)
	n := shape[d]
	shape[d] = k
	values, positions = newArray(x.whole, shape), newArray(true, shape)
	inner := product(x.shape[d+1:])
	for o := range product(x.shape[:d]) {
		for i := range inner {
			at := func(m int) int { return (o*n+m)*inner + i }
			order := make([]int, n)
			for m := range order {
				order[m] = m
			}
			slices.SortStableFunc(order, func(a, b int) int {
				va, vb := x.at(at(a)), x.at(at(b))
				if !largest {
					va, vb = vb, va
				}
				switch {
				case va > vb:
					return -1
				case va < vb:
					return 1
				}
				return 0
			})
			for m, p := range order[:k] {
				to := (o*k+m)*inner + i
				values.set(to, x.at(at(p)))
				positions.ints[to] = int64(p)
			}
		}
	}
	return values, positions
}

// keeping lists operators that keep values on their grid: they only move or choose
// values.
var keeping = []string{"Identity", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "MaxPool", "Slice", "Concat"}

// carry translates operators with values with 8 bits or scales of
// DynamicQuantizeLinear, if they are among the inputs.
func (r *importer) carry(o operator, in []value) (out []value, ok bool, err error) {
	var g *grid
	dyn := false
	for _, v := range in {
		if v.grid != nil {
			if g != nil && *g != *v.grid {
				return nil, true, unsupported("values with 8 bits on different grids")
			}
			g = v.grid
		}
		dyn = dyn || v.dyn != 0
	}
	switch {
	case g == nil && !dyn:
		return nil, false, nil
	case g != nil && slices.Contains(quantizing, o.op) && o.op != "MaxPool":
		return nil, false, nil
	case g != nil && slices.Contains(keeping, o.op):
		plain := slices.Clone(in)
		for i := range plain {
			plain[i].grid = nil
		}
		y, err := r.single(o, plain)
		y.grid = g
		return []value{y}, true, err
	case g != nil:
		return nil, true, unsupported("computing with values of 8 bits in %s; only products may take them", o.op)
	}
	switch o.op {
	case "Mul":
		y, err := r.rescaled(in[0], in[1])
		return []value{y}, true, err
	case "Cast", "Identity":
		plain := in[0]
		plain.dyn, plain.power, plain.zero = 0, 0, false
		y, err := r.single(o, []value{plain})
		y.dyn, y.power, y.zero = in[0].dyn, in[0].power, in[0].zero
		return []value{y}, true, err
	}
	return nil, true, unsupported("computing with the scale of DynamicQuantizeLinear in %s", o.op)
}

// quantize writes the rounding of grad.Tape.Quantize: with QuantizeLinear and
// DequantizeLinear for the ranges of 8 and 16 bits, with Round otherwise.
func (g *graph) quantize(x string, a []float64) string {
	scale, zero, low, high := g.scalar(a[0]), a[1], int(a[2]), int(a[3])
	for _, kind := range []int{kindUint8, kindInt8} { // 16 bits need opset 21
		if l, h, _ := limits(kind); l == low && h == high {
			z := g.small(kind, int(zero))
			return g.add("DequantizeLinear", []string{g.add("QuantizeLinear", []string{x, scale, z}), scale, z})
		}
	}
	// (clip(round(x/scale) + zero, low, high) - zero)·scale
	q := g.add("Add", []string{g.add("Round", []string{g.add("Div", []string{x, scale})}), g.scalar(zero)})
	q = g.add("Clip", []string{q, g.scalar(float64(low)), g.scalar(float64(high))})
	return g.add("Mul", []string{g.add("Sub", []string{q, g.scalar(zero)}), scale})
}
