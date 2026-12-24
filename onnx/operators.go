package onnx

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/nn"
)

func unsupported(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrUnsupported, fmt.Sprintf(format, args...))
}

// names of operators that apply a function to every value.
var functions = map[string]string{
	"Relu": "relu", "Sigmoid": "sigmoid", "Tanh": "tanh", "Exp": "exp", "Log": "log", "Sqrt": "sqrt", "Abs": "abs", "Erf": "erf",
	"Floor": "floor", "Ceil": "ceil", "Round": "round", "Sin": "sin", "Cos": "cos", "Sign": "sign",
}

// names of operators with two values.
var pairs = map[string]string{
	"Add": "add", "Sub": "subtract", "Mul": "multiply", "Div": "divide", "Pow": "power", "Max": "maximum", "Min": "minimum", "Sum": "add",
	"Equal": "equal", "Less": "less", "And": "multiply", "Or": "maximum",
}

// moves are operators that do not compute with the values.
var moves = []string{"Identity", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "Slice", "Split", "Concat", "Expand", "Gather", "Equal", "Shape", "Size", "Cast",
	"Tile", "DepthToSpace", "SpaceToDepth"}

// operator translates one operator.
func (r *importer) operator(o operator) ([]value, error) {
	in := make([]value, len(o.in))
	for i, name := range o.in {
		if name == "" {
			in[i].absent = true
			continue
		}
		v, ok := r.values[name]
		if !ok {
			return nil, fmt.Errorf("%w: the value %q does not exist", ErrFormat, name)
		}
		if v.whole && !slices.Contains(moves, o.op) {
			return nil, unsupported("computing with fractions that were rounded")
		}
		in[i] = v
	}
	for name, a := range o.settings {
		if a.graph {
			return nil, unsupported("operators inside of others (%s)", name)
		}
	}
	least := map[string]int{"Constant": 0, "Range": 3, "Where": 3, "Conv": 2, "ConvTranspose": 2, "Gemm": 2, "MatMul": 2, "Gather": 2, "Expand": 2,
		"BatchNormalization": 5, "InstanceNormalization": 3, "GroupNormalization": 3, "LayerNormalization": 2, "GRU": 3, "LSTM": 3,
		"Sub": 2, "Div": 2, "Pow": 2, "Equal": 2, "Less": 2, "Greater": 2, "LessOrEqual": 2, "GreaterOrEqual": 2, "And": 2, "Or": 2,
		"Xor": 2, "PRelu": 2, "CumSum": 2, "Tile": 2, "OneHot": 3, "DequantizeLinear": 2, "RMSNormalization": 2,
		"QuantizeLinear": 2, "QLinearMatMul": 8, "QLinearConv": 8, "MatMulInteger": 2, "ConvInteger": 2, "TopK": 2}
	count, ok := least[o.op]
	if !ok {
		count = 1
	}
	if len(in) < count || slices.ContainsFunc(in[:count], func(v value) bool { return v.absent }) {
		return nil, fmt.Errorf("%w: got %d inputs", ErrFormat, len(in))
	}
	if carried, ok, err := r.carry(o, in); ok {
		return carried, err
	}
	switch o.op {
	case "Split":
		return r.split(o, in)
	case "TopK":
		return r.topK(o, in)
	case "DynamicQuantizeLinear":
		return r.dynamic(in[0])
	}
	if o.op == "GRU" || o.op == "LSTM" {
		return r.recurrent(o, in)
	}
	v, err := r.single(o, in)
	return []value{v}, err
}

// optional returns input i or an absent value.
func optional(in []value, i int) value {
	if i < len(in) {
		return in[i]
	}
	return value{absent: true}
}

// single translates operators with one result.
func (r *importer) single(o operator, in []value) (value, error) {
	var x value
	if len(in) > 0 {
		x = in[0]
	}
	if name, ok := functions[o.op]; ok {
		return r.unary(name, x)
	}
	if name, ok := pairs[o.op]; ok {
		var err error
		for _, y := range in[1:] {
			if x, err = r.binary(name, x, y); err != nil {
				return x, err
			}
		}
		return x, nil
	}
	if len(in) > 0 {
		if y, ok, err := r.activation(o, in); ok {
			return y, err
		}
	}
	switch o.op {
	case "Identity", "Dropout":
		return x, nil
	case "Constant":
		return r.constant(o)
	case "ConstantOfShape", "Range", "Shape", "Size", "Trilu":
		return r.create(o, in)
	case "Cast":
		return r.cast(x, o.int("to", kindFloat))
	case "IsNaN", "IsInf": // there are none in a network that works
		v := constant(newArray(true, slices.Repeat([]int{1}, len(x.inner))))
		v.at, v.kind = x.at, kindBool
		return v, nil
	case "Not":
		y, err := r.binary("subtract", constant(numbers(1).reshape(nil)), x)
		y.kind = kindBool
		return y, err
	case "Greater":
		return r.binary("less", in[1], x)
	case "LessOrEqual", "GreaterOrEqual":
		a, b := in[1], x
		if o.op == "GreaterOrEqual" {
			a, b = b, a
		}
		y, err := r.binary("less", a, b)
		if err != nil {
			return y, err
		}
		y, err = r.binary("subtract", constant(numbers(1).reshape(nil)), y)
		y.kind = kindBool
		return y, err
	case "Neg":
		return r.scale(x, -1), nil
	case "Reciprocal":
		return r.binary("power", x, number(-1))
	case "Clip":
		return r.clip(o, in)
	case "LeakyRelu":
		return r.leaky(o, x)
	case "HardSigmoid":
		return r.clamp(r.shift(r.scale(x, o.float("alpha", 0.2)), o.float("beta", 0.5)), 0, 1), nil
	case "HardSwish":
		return r.binary("multiply", x, r.clamp(r.shift(r.scale(x, 1.0/6), 0.5), 0, 1))
	case "Gelu":
		return r.gelu(o, x)
	case "Softmax", "LogSoftmax":
		return r.softmax(o, x)
	case "Where":
		return r.where(in[0], in[1], in[2])
	case "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "Slice", "Concat", "Expand", "Gather", "Pad":
		return r.arrange(o, in)
	case "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL2", "GlobalAveragePool", "GlobalMaxPool":
		return r.reduceOperator(o, in)
	case "MatMul":
		return r.matmul(o, in[0], in[1])
	case "Gemm":
		return r.gemm(o, in)
	case "Conv", "ConvTranspose":
		return r.conv(o, in)
	case "QuantizeLinear":
		return r.quantize(o, in)
	case "QLinearMatMul", "QLinearConv":
		return r.qlinear(o, in)
	case "MatMulInteger", "ConvInteger":
		return r.integer(o, in)
	case "MaxPool", "AveragePool":
		return r.pool(o, x)
	case "Resize", "Upsample":
		return r.resize(o, in)
	case "BatchNormalization":
		return r.batchNorm(o, in)
	case "InstanceNormalization", "GroupNormalization", "LayerNormalization":
		return r.norm(o, in)
	}
	if len(in) == 0 {
		return x, unsupported("this operator")
	}
	return r.more(o, in)
}

func number(v float64) value {
	a := newArray(false, nil)
	a.floats[0] = float32(v)
	return constant(a)
}

// known returns the values of an input that must not depend on the input of the
// network.
func known(v value, what string) (*array, error) {
	if v.known == nil || v.at >= 0 {
		return nil, unsupported("%s must be constant", what)
	}
	return v.known, nil
}

func (r *importer) constant(o operator) (value, error) {
	a := newArray(true, nil)
	for name, s := range o.settings {
		switch name {
		case "value":
			if s.t == nil {
				return value{}, ErrFormat
			}
			a = s.t
			a.trained = !a.whole && len(a.shape) > 0 && a.len() > 1 && !a.all(func(v float64) bool { return v == 0 || v == 1 || v >= 1e4 || v <= -1e4 })
		case "value_float":
			return number(float64(s.f)), nil
		case "value_floats":
			a = &array{shape: []int{len(s.floats)}, floats: s.floats}
		case "value_int":
			a.ints[0] = s.i
		case "value_ints":
			a = &array{shape: []int{len(s.ints)}, ints: s.ints, whole: true}
		default:
			return value{}, unsupported("constants of the type %s", name)
		}
	}
	return constant(a), nil
}

// spend counts created values.
func (r *importer) spend(n int) error {
	if n < 0 || r.folded+n > maxFolded {
		return fmt.Errorf("%w: too many constant values", ErrFormat)
	}
	r.folded += n
	return nil
}

// create translates operators whose result does not depend on the values of
// the input of the network.
func (r *importer) create(o operator, in []value) (value, error) {
	x := in[0]
	switch o.op {
	case "Shape":
		s := x.shape()
		from, to := bounds(o.int("start", 0), o.int("end", len(s)), len(s))
		return constant(numbers(s[from:to]...)), nil
	case "Size":
		if x.at >= 0 {
			return x, unsupported("the number of values of all samples")
		}
		return constant(numbers(product(x.inner)).reshape(nil)), nil
	case "Range":
		var v [3]float64
		whole := true
		for i := range v {
			a, err := known(in[i], "the range")
			if err != nil || a.len() != 1 {
				return x, errors.Join(err, unsupported("this range"))
			}
			v[i], whole = a.at(0), whole && a.whole
		}
		n := max(math.Ceil((v[1]-v[0])/v[2]), 0)
		if !(n <= maxFolded) {
			return x, unsupported("ranges over the samples")
		}
		if err := r.spend(int(n)); err != nil {
			return x, err
		}
		a := newArray(whole, []int{int(n)})
		for i := range a.len() {
			a.set(i, v[0]+float64(i)*v[2])
		}
		return constant(a), nil
	case "Trilu":
		a, err := known(x, "the matrix")
		if err != nil || len(a.shape) != 2 {
			return x, errors.Join(err, unsupported("other than a matrix"))
		}
		k := 0
		if d := optional(in, 1); !d.absent {
			if d.known == nil || d.known.len() != 1 {
				return x, unsupported("this diagonal")
			}
			k = d.known.list()[0]
		}
		b := newArray(a.whole, a.shape)
		upper := o.int("upper", 1) != 0
		for i := range a.len() {
			row, col := i/a.shape[1], i%a.shape[1]
			if upper && col-row >= k || !upper && col-row <= k {
				b.set(i, a.at(i))
			}
		}
		v := constant(b)
		v.kind = x.kind
		return v, nil
	}
	shape, err := known(x, "the shape") // ConstantOfShape
	if err != nil {
		return x, err
	}
	content := newArray(false, []int{1})
	if t := o.settings["value"].t; t != nil && t.len() == 1 {
		content = t
	}
	return r.expand(constant(content.reshape(nil)), shape.list())
}

func (r *importer) cast(x value, to int) (value, error) {
	switch to {
	case kindFloat, kindHalf, kindDouble, kindBrain:
		if x.whole {
			return x, unsupported("computing with fractions that were rounded")
		}
		if x.known != nil {
			x.known = x.known.convert(false)
		}
		x.kind = kindFloat
	case kindBool:
		if x.kind == kindBool {
			return x, nil
		}
		y, err := r.binary("equal", x, number(0))
		if err != nil {
			return y, err
		}
		y, err = r.binary("subtract", constant(numbers(1).reshape(nil)), y)
		y.kind = kindBool
		return y, err
	case kindUint8, kindInt8, kindInt32, kindInt64:
		if x.known != nil {
			x.known = x.known.convert(true)
		}
		x.whole = x.whole || x.kind == kindFloat && x.known == nil
		x.kind = kindInt64
	default:
		return x, unsupported("the type %d", to)
	}
	return x, nil
}

// align finds the common position of the samples and removes it from the
// shapes, so that the rest can be compared from the last dimension on.
func (r *importer) align(in ...value) (out []value, at int, err error) {
	rank, at := 0, -1
	for _, v := range in {
		rank = max(rank, len(v.shape()))
	}
	for _, v := range in {
		if v.at < 0 {
			continue
		}
		p := v.at + rank - len(v.inner) - 1
		if at >= 0 && p != at {
			return nil, 0, unsupported("mixing the samples: %v", shapes(in))
		}
		at = p
	}
	for _, v := range in {
		if p := at - rank + len(v.inner); at >= 0 && v.at < 0 && p >= 0 {
			if v.inner[p] != 1 {
				return nil, 0, unsupported("other values for every sample: %v", shapes(in))
			}
			v.known = v.known.choose(p, []int{0})
			v.known = v.known.reshape(slices.Delete(slices.Clone(v.inner), p, p+1))
			v.inner = v.known.shape
		}
		out = append(out, v)
	}
	return out, at, nil
}

func shapes(in []value) [][]int {
	var out [][]int
	for _, v := range in {
		s := v.shape()
		if v.at >= 0 {
			s[v.at] = -1
		}
		out = append(out, s)
	}
	return out
}

func (r *importer) unary(op string, x value) (value, error) {
	if x.known != nil {
		if err := r.spend(x.known.len()); err != nil {
			return x, err
		}
		a := newArray(x.known.whole, x.known.shape)
		for i := range a.len() {
			a.set(i, unary[op](x.known.at(i)))
		}
		x.known = a
		return x, nil
	}
	switch op {
	case "round": // to the even number, as the rounding to 8 bits with a scale of 1
		return r.emit("quantize", x.inner, nil, []float64{1, 0, -1 << 30, 1 << 30}, x), nil
	case "floor", "ceil", "sin", "cos", "sign":
		return x, unsupported("this operator")
	}
	return r.emit(op, x.inner, nil, nil, x), nil
}

func (r *importer) scale(x value, f float64) value {
	if x.known != nil {
		a := newArray(x.known.whole, x.known.shape)
		for i := range a.len() {
			a.set(i, f*x.known.at(i))
		}
		x.known = a
		return x
	}
	return r.emit("scale", x.inner, nil, []float64{f}, x)
}

// shift adds a number.
func (r *importer) shift(x value, v float64) value {
	y, _ := r.binary("add", x, number(v)) // fits every shape
	return y
}

func (r *importer) clamp(x value, low, high float64) value {
	if x.known != nil {
		a := newArray(x.known.whole, x.known.shape)
		for i := range a.len() {
			a.set(i, max(low, min(x.known.at(i), high)))
		}
		x.known = a
		return x
	}
	return r.emit("clamp", x.inner, nil, []float64{low, high}, x)
}

// onlyValue returns the only value of a constant that does not enlarge other.
func onlyValue(v, other value) (float64, bool) {
	if v.known == nil || v.known.len() != 1 || len(v.shape()) > len(other.shape()) {
		return 0, false
	}
	f := v.known.at(0)
	return f, math.Abs(f) <= 1e30
}

func (r *importer) binary(op string, a, b value) (value, error) {
	kind := max(a.kind, b.kind)
	if a.kind == kindFloat || b.kind == kindFloat {
		kind = kindFloat
	}
	if op == "equal" || op == "less" {
		kind = kindBool
	}
	y, err := r.pair(op, a, b)
	y.kind, y.whole = kind, false
	return y, err
}

func (r *importer) pair(op string, a, b value) (value, error) {
	if a.known != nil && b.known != nil {
		in, at, err := r.align(a, b)
		if err != nil {
			return a, err
		}
		whole := a.known.whole && b.known.whole || op == "equal" || op == "less"
		known, err := combine(op, in[0].known, in[1].known, whole)
		if err != nil {
			return a, err
		}
		if err := r.spend(known.len()); err != nil {
			return a, err
		}
		return value{known: known, inner: known.shape, at: at}, nil
	}
	if op == "divide" && a.kind != kindFloat && b.kind != kindFloat {
		return a, unsupported("dividing whole numbers")
	}
	if _, ok := onlyValue(a, b); ok && (op == "add" || op == "multiply") {
		a, b = b, a
	}
	if f, ok := onlyValue(b, a); ok {
		switch {
		case op == "multiply" && f == 1, op == "divide" && f == 1, op == "add" && f == 0, op == "subtract" && f == 0, op == "power" && f == 1:
			return a, nil
		case op == "multiply":
			return r.scale(a, f), nil
		case op == "divide" && f != 0:
			return r.scale(a, 1/f), nil
		case op == "power":
			return r.emit("power", a.inner, nil, []float64{f}, a), nil
		}
	}
	if op == "power" {
		return a, unsupported("exponents that are not one constant number")
	}
	in, at, err := r.align(a, b)
	if err != nil {
		return a, err
	}
	out, err := common(in[0].inner, in[1].inner)
	if err != nil {
		return a, fmt.Errorf("%w: %w", ErrFormat, err)
	}
	if op == "subtract" || op == "divide" { // means and deviations of the data
		in[1] = r.untrained(in[1])
	}
	y := r.emit(op, out, nil, nil, in...)
	y.at = at
	return y, nil
}

func (r *importer) untrained(v value) value {
	if v.known != nil && v.known.trained {
		a := *v.known
		a.trained = false
		v.known = &a
	}
	return v
}

// where returns a for all values where c is true, otherwise b.
func (r *importer) where(c, a, b value) (value, error) {
	kind := a.kind
	if c.known != nil && a.known != nil && b.known != nil {
		in, at, err := r.align(c, a, b)
		if err != nil {
			return c, err
		}
		shape, err := common(in[0].inner, in[1].inner)
		if err == nil {
			shape, err = common(shape, in[2].inner)
		}
		if err != nil {
			return c, fmt.Errorf("%w: %w", ErrFormat, err)
		}
		if n, err := count(shape); err != nil || r.spend(n) != nil {
			return c, fmt.Errorf("%w: too many constant values", ErrFormat)
		}
		out := newArray(a.known.whole && b.known.whole, shape)
		test, yes, no := in[0].known.expand(shape), in[1].known.expand(shape), in[2].known.expand(shape)
		for i := range out.len() {
			if test.at(i) != 0 {
				out.set(i, yes.at(i))
			} else {
				out.set(i, no.at(i))
			}
		}
		return value{known: out, inner: shape, at: at, kind: kind}, nil
	}
	finite := func(v value) value { // zero times infinity is not a number
		if v.known != nil {
			w := newArray(false, v.known.shape)
			copy(w.floats, v.known.float32s())
			v.known = w
		}
		return v
	}
	yes, err := r.binary("multiply", finite(a), c)
	if err != nil {
		return c, err
	}
	rest, err := r.binary("subtract", constant(numbers(1).reshape(nil)), c)
	if err != nil {
		return c, err
	}
	no, err := r.binary("multiply", finite(b), rest)
	if err != nil {
		return c, err
	}
	y, err := r.binary("add", yes, no)
	y.kind = kind
	return y, err
}

func (r *importer) clip(o operator, in []value) (value, error) {
	low, high := o.float("min", -largest), o.float("max", largest)
	for i, limit := range []*float64{&low, &high} {
		if v := optional(in, i+1); !v.absent {
			a, err := known(v, "the limits")
			if err != nil || a.len() != 1 {
				return in[0], errors.Join(err, unsupported("these limits"))
			}
			*limit = max(-largest, min(a.at(0), largest))
		}
	}
	if !(low <= high) {
		return in[0], fmt.Errorf("%w: limits %v and %v", ErrFormat, low, high)
	}
	if low == 0 && high == largest {
		return r.unary("relu", in[0])
	}
	return r.clamp(in[0], low, high), nil
}

func (r *importer) leaky(o operator, x value) (value, error) {
	slope := o.float("alpha", 0.01)
	if !(slope > 0 && slope < 1) || x.known != nil {
		return x, unsupported("a slope of %v", slope)
	}
	return r.layer(nn.LeakyReLU(slope), x, x.inner, nil), nil
}

func (r *importer) gelu(o operator, x value) (value, error) {
	if x.known != nil {
		return x, unsupported("constant values")
	}
	if o.text("approximate", "none") == "none" {
		return r.emit("gelu", x.inner, nil, nil, x), nil
	}
	// 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))
	cube := r.scale(r.emit("power", x.inner, nil, []float64{3}, x), 0.044715)
	sum := r.emit("add", x.inner, nil, nil, x, cube)
	t := r.emit("tanh", x.inner, nil, nil, r.scale(sum, math.Sqrt(2/math.Pi)))
	return r.emit("multiply", x.inner, nil, nil, x, r.scale(r.shift(t, 1), 0.5)), nil
}

// axis turns a dimension of the file into one of the inner shape.
func (v value) axis(d int) (int, error) {
	rank := len(v.shape())
	if d < 0 {
		d += rank
	}
	switch {
	case d < 0 || d >= rank:
		return 0, fmt.Errorf("%w: there is no dimension %d", ErrFormat, d)
	case d == v.at:
		return 0, unsupported("computing across the samples")
	case v.at >= 0 && d > v.at:
		d--
	}
	return d, nil
}

func (r *importer) softmax(o operator, x value) (value, error) {
	otherwise := -1
	if r.file.version < 13 {
		otherwise = 1
	}
	d := o.int("axis", otherwise)
	k, err := x.axis(d)
	if err != nil {
		return x, err
	}
	if x.known != nil {
		return x, unsupported("constant values")
	}
	op, last := "softmax", len(x.inner)-1
	if o.op == "LogSoftmax" {
		op = "logsoftmax"
	}
	if k == last {
		return r.emit(op, x.inner, nil, nil, x), nil
	}
	if r.file.version < 13 { // all dimensions from this one on together
		y := r.reshape(x, []int{product(x.inner[:k]), product(x.inner[k:])})
		return r.reshape(r.emit(op, y.inner, nil, nil, y), x.inner), nil
	}
	order := make([]int, last+1)
	for i := range order {
		order[i] = i
	}
	order[k], order[last] = last, k
	y := r.permute(x, order)
	return r.permute(r.emit(op, y.inner, nil, nil, y), order), nil
}

// matmul turns products with a constant matrix into dense layers.
func (r *importer) matmul(o operator, a, b value) (value, error) {
	x, y := a.shape(), b.shape()
	if len(x) == 0 || len(y) < 2 {
		return a, unsupported("the shapes %v", shapes([]value{a, b}))
	}
	if x[len(x)-1] != y[len(y)-2] || a.at == len(x)-1 && a.at >= 0 || b.at >= len(y)-2 {
		return a, unsupported("the shapes %v", shapes([]value{a, b}))
	}
	if a.known != nil && b.known != nil {
		if len(x) != 2 || len(y) != 2 || a.at >= 0 || b.at >= 0 || product(x)*y[1] > maxFolded {
			return a, unsupported("products of large constants")
		}
		return constant(a.known.matmul(b.known)), r.spend(x[0] * y[1])
	}
	if b.known != nil && len(b.inner) == 2 && b.at < 0 {
		out := append(slices.Clone(a.inner[:len(a.inner)-1]), y[1])
		if bias, next := r.bias(o, y[1]); bias != nil && b.known.trained {
			z := r.layer(nn.Dense(y[1]), a, out, map[string][]float32{"weight": b.known.permute([]int{1, 0}).float32s(), "bias": bias})
			r.done[next] = true
			r.values[r.file.nodes[next].out[0]] = z
			return z, nil
		}
		return r.emit("matmul", out, nil, nil, a, b), nil
	}
	if len(x) < 2 || a.at == len(x)-2 {
		return a, unsupported("the shapes %v", shapes([]value{a, b}))
	}
	// Only the other dimensions are repeated.
	leadA, leadB := a, b
	leadA.inner, leadB.inner = a.inner[:len(a.inner)-2], b.inner[:len(b.inner)-2]
	leadA.known, leadB.known = nil, nil
	rank := max(len(x), len(y))
	at := -1
	for _, v := range []value{a, b} {
		if v.at >= 0 {
			p := v.at + rank - len(v.shape())
			if at >= 0 && at != p {
				return a, unsupported("mixing the samples: %v", shapes([]value{a, b}))
			}
			at = p
		}
	}
	operands := []value{a, b}
	for i, v := range operands {
		if p := at - rank + len(v.inner); v.at < 0 && p >= 0 { // a constant with a place for the samples
			if v.inner[p] != 1 {
				return a, unsupported("other values for every sample")
			}
			v.known = v.known.reshape(slices.Delete(slices.Clone(v.inner), p, p+1))
			v.inner = v.known.shape
			operands[i] = v
		}
	}
	p, q := operands[0].inner, operands[1].inner
	lead, err := common(p[:len(p)-2], q[:len(q)-2])
	if err != nil {
		return a, fmt.Errorf("%w: %w", ErrFormat, err)
	}
	z := r.emit("matmul", append(lead, p[len(p)-2], q[len(q)-1]), nil, nil, operands...)
	z.at = at
	return z, nil
}

// bias finds the operator that adds a bias to the result of this one.
func (r *importer) bias(o operator, n int) (bias []float32, next int) {
	users := r.users[o.out[0]]
	if len(users) != 1 || users[0] < 0 {
		return nil, 0
	}
	add := r.file.nodes[users[0]]
	if add.op != "Add" || len(add.in) != 2 || len(add.out) != 1 {
		return nil, 0
	}
	other := add.in[0]
	if other == o.out[0] {
		other = add.in[1]
	}
	v := r.values[other]
	if v.known == nil || v.at >= 0 || len(v.inner) != 1 || v.inner[0] != n || v.known.whole {
		return nil, 0
	}
	return v.known.float32s(), users[0]
}

func (r *importer) gemm(o operator, in []value) (value, error) {
	x := in[0]
	b, err := known(in[1], "the weights")
	if err != nil {
		return x, err
	}
	if x.known != nil || x.at != 0 || len(x.inner) != 1 || len(b.shape) != 2 || o.int("transA", 0) != 0 {
		return x, unsupported("the shapes %v", shapes(in[:2]))
	}
	if o.int("transB", 0) == 0 {
		b = b.permute([]int{1, 0})
	}
	n := b.shape[0]
	if b.shape[1] != x.inner[0] {
		return x, fmt.Errorf("%w: the shapes %v", ErrFormat, shapes(in[:2]))
	}
	weight, bias := b.float32s(), make([]float32, n)
	for i := range weight {
		weight[i] *= float32(o.float("alpha", 1))
	}
	if c := optional(in, 2); !c.absent {
		a, err := known(c, "the bias")
		if err != nil {
			return x, err
		}
		if a.len() != n && a.len() != 1 {
			return x, unsupported("a bias of the shape %v", a.shape)
		}
		for i, v := range a.reshape([]int{a.len()}).expand([]int{n}).float32s() {
			bias[i] = v * float32(o.float("beta", 1))
		}
	}
	return r.layer(nn.Dense(n), x, []int{n}, map[string][]float32{"weight": weight, "bias": bias}), nil
}
