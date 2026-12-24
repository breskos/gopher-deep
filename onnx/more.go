package onnx

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

// This file translates operators that consist of simpler ones.

// do translates an operator that the file does not contain itself.
func (r *importer) do(op string, settings map[string]setting, in ...value) (value, error) {
	return r.single(operator{op: op, settings: settings}, in)
}

// chain applies operators with two values one after another and keeps the first error.
type chain struct {
	r   *importer
	err error
}

func (c *chain) binary(op string, a, b value) value {
	if c.err != nil {
		return a
	}
	y, err := c.r.binary(op, a, b)
	c.err = err
	return y
}

func (c *chain) unary(op string, x value) value {
	if c.err != nil {
		return x
	}
	y, err := c.r.unary(op, x)
	c.err = err
	return y
}

const largest = math.MaxFloat32

// activation translates functions of single values. ok is false for other operators.
func (r *importer) activation(o operator, in []value) (y value, ok bool, err error) {
	x, c := in[0], &chain{r: r}
	positive := func() value { return c.unary("relu", x) }
	negative := func() value { return r.clamp(x, -largest, 0) }
	// log(1 + exp(x)) without numbers that are too large
	softplus := func() value {
		small := c.unary("exp", r.scale(c.unary("abs", x), -1))
		return c.binary("add", positive(), c.unary("log", r.shift(small, 1)))
	}
	elu := func(slope, width float64) value {
		return c.binary("add", positive(), r.scale(r.shift(c.unary("exp", r.scale(negative(), 1/width)), -1), slope))
	}
	switch o.op {
	case "Elu":
		y = elu(o.float("alpha", 1), 1)
	case "Selu":
		y = r.scale(elu(o.float("alpha", 1.6732631921768188), 1), o.float("gamma", 1.0507010221481323))
	case "Celu":
		alpha := o.float("alpha", 1)
		if alpha == 0 {
			return x, true, ErrFormat
		}
		y = elu(alpha, alpha)
	case "Softplus":
		y = softplus()
	case "Softsign":
		y = c.binary("divide", x, r.shift(c.unary("abs", x), 1))
	case "Mish":
		y = c.binary("multiply", x, c.unary("tanh", softplus()))
	case "Swish":
		y = c.binary("multiply", x, c.unary("sigmoid", r.scale(x, o.float("alpha", 1))))
	case "ThresholdedRelu":
		y = c.binary("multiply", x, c.binary("less", number(o.float("alpha", 1)), x))
		y.kind = x.kind
	case "PRelu":
		y = c.binary("add", positive(), c.binary("multiply", negative(), in[1]))
	default:
		return x, false, nil
	}
	return y, true, c.err
}

// more translates the other operators of this file.
func (r *importer) more(o operator, in []value) (value, error) {
	x := in[0]
	switch o.op {
	case "Mean":
		y, err := r.do("Sum", nil, in...)
		return r.scale(y, 1/float64(len(in))), err
	case "Xor":
		y, err := r.binary("equal", x, in[1])
		if err != nil {
			return y, err
		}
		return r.do("Not", nil, y)
	case "ReduceL1", "ReduceSumSquare", "ReduceLogSum", "ReduceLogSumExp":
		return r.reduceMore(o, in)
	case "ArgMax", "ArgMin":
		return r.position(o, x)
	case "CumSum":
		return r.cumulate(o, in)
	case "Tile":
		return r.tile(in)
	case "OneHot":
		return r.oneHot(o, in)
	case "DepthToSpace", "SpaceToDepth":
		return r.blocks(o, x)
	case "Einsum":
		return r.einsum(o, in)
	case "DequantizeLinear":
		return r.dequantize(o, in)
	case "LpNormalization", "RMSNormalization":
		return r.length(o, in)
	}
	return x, unsupported("this operator")
}

func (r *importer) reduceMore(o operator, in []value) (y value, err error) {
	x, c := in[0], &chain{r: r}
	sum := func(v value) value {
		if c.err != nil {
			return v
		}
		y, err := r.single(operator{op: "ReduceSum", settings: o.settings}, slices.Concat([]value{v}, in[1:]))
		c.err = err
		return y
	}
	switch o.op {
	case "ReduceL1":
		return sum(c.unary("abs", x)), c.err
	case "ReduceSumSquare":
		return sum(c.binary("multiply", x, x)), c.err
	case "ReduceLogSum":
		return c.unary("log", sum(x)), c.err
	}
	// The largest value outside of the exponential function keeps the numbers small.
	kept := map[string]setting{"keepdims": {i: 1}}
	for name, s := range o.settings {
		if name != "keepdims" {
			kept[name] = s
		}
	}
	top, err := r.single(operator{op: "ReduceMax", settings: kept}, in)
	if err != nil {
		return x, err
	}
	rest := c.unary("log", sum(c.unary("exp", c.binary("subtract", x, top))))
	if o.int("keepdims", 1) == 0 {
		if top, err = r.single(operator{op: "ReduceMax", settings: o.settings}, in); err != nil {
			return x, err
		}
	}
	return c.binary("add", rest, top), c.err
}

// position returns where the largest or smallest value is, the first one of several.
func (r *importer) position(o operator, x value) (value, error) {
	axis := o.int("axis", 0)
	k, err := x.axis(axis)
	if err != nil {
		return x, err
	}
	n, c := x.inner[k], &chain{r: r}
	if o.op == "ArgMin" {
		x = r.scale(x, -1)
	}
	axes := map[string]setting{"axes": {ints: []int64{int64(axis)}}}
	top, err := r.do("ReduceMax", axes, x)
	if err != nil {
		return x, err
	}
	// The best values become n for the first position, n-1 for the second one and so on,
	// or 1, 2, 3 … if the last one counts. All others become 0.
	last := o.int("select_last_index", 0) != 0
	places := newArray(false, slices.Repeat([]int{1}, len(x.inner)))
	places.shape[k], places.floats = n, make([]float32, n)
	for i := range n {
		places.floats[i] = float32(n - i)
		if last {
			places.floats[i] = float32(i + 1)
		}
	}
	p := constant(places)
	if x.at >= 0 {
		p.inner = slices.Insert(slices.Clone(places.shape), x.at, 1)
		p.known = places.reshape(p.inner)
	}
	best := c.binary("multiply", c.binary("equal", x, top), p)
	if c.err != nil {
		return x, c.err
	}
	axes["keepdims"] = setting{i: int64(o.int("keepdims", 1))}
	y, err := r.do("ReduceMax", axes, best)
	if last {
		y = r.shift(y, -1)
	} else {
		y = r.shift(r.scale(y, -1), float64(n))
	}
	y.kind, y.whole = kindInt64, false
	return y, err
}

// last moves dimension k of the inner shape to the end. The same call moves it back.
func (r *importer) last(x value, k int) value {
	order := make([]int, len(x.inner))
	for i := range order {
		order[i] = i
	}
	end := len(order) - 1
	order[k], order[end] = end, k
	return r.permute(x, order)
}

// along multiplies dimension k of the inner shape with a matrix.
func (r *importer) along(x value, k int, m *array) value {
	y := r.last(x, k)
	out := slices.Clone(y.inner)
	out[len(out)-1] = m.shape[1]
	z := r.emit("matmul", out, nil, nil, y, constant(m))
	return r.last(z, k)
}

func (r *importer) cumulate(o operator, in []value) (value, error) {
	x := in[0]
	axis, err := known(in[1], "the dimension")
	if err != nil || axis.len() != 1 {
		return x, errors.Join(err, unsupported("this dimension"))
	}
	k, err := x.axis(axis.list()[0])
	if err != nil {
		return x, err
	}
	n := x.inner[k]
	if x.known != nil || n > 1<<12 {
		return x, unsupported("the shape %v", shapes(in[:1]))
	}
	m := newArray(false, []int{n, n})
	for from := range n {
		for to := range n {
			a, b := from, to
			if o.int("reverse", 0) != 0 {
				a, b = b, a
			}
			if a < b || a == b && o.int("exclusive", 0) == 0 {
				m.floats[from*n+to] = 1
			}
		}
	}
	if err := r.spend(n * n); err != nil {
		return x, err
	}
	y := r.along(x, k, m)
	y.kind = x.kind
	return y, nil
}

func (r *importer) tile(in []value) (value, error) {
	x := in[0]
	repeats, err := known(in[1], "the number of copies")
	if err != nil {
		return x, err
	}
	list := repeats.list()
	if len(list) != len(x.shape()) {
		return x, fmt.Errorf("%w: %v copies of %v", ErrFormat, list, shapes(in[:1]))
	}
	for d, n := range list {
		if n == 1 {
			continue
		}
		k, err := x.axis(d)
		if err != nil {
			return x, err
		}
		if n < 1 || n > 1<<12 {
			return x, unsupported("%d copies", n)
		}
		if x, err = r.join(k, slices.Repeat([]value{x}, n)...); err != nil {
			return x, err
		}
	}
	return x, nil
}

func (r *importer) oneHot(o operator, in []value) (value, error) {
	x := in[0]
	depth, err1 := known(in[1], "the number of classes")
	values, err2 := known(in[2], "the values")
	if err := errors.Join(err1, err2); err != nil {
		return x, err
	}
	rank := len(x.shape())
	if axis := o.int("axis", -1); depth.len() != 1 || values.len() != 2 || axis != -1 && axis != rank || x.kind == kindFloat {
		return x, unsupported("these settings")
	}
	n := depth.list()[0]
	if n < 1 || n > 1<<12 {
		return x, unsupported("%d classes", n)
	}
	if err := r.spend(n * n); err != nil {
		return x, err
	}
	table := newArray(false, []int{n, n})
	for i := range table.floats {
		table.floats[i] = float32(values.at(int(truth(i%(n+1) == 0))))
	}
	return r.do("Gather", nil, constant(table), x)
}

// blocks exchanges channels for more pixels, or the other way around.
func (r *importer) blocks(o operator, x value) (value, error) {
	b := o.int("blocksize", 0)
	if x.at != 0 || len(x.inner) != 3 || b < 1 || b > 1<<10 {
		return x, unsupported("the shape %v with blocks of %d", shapes([]value{x}), b)
	}
	c, h, w := x.inner[0], x.inner[1], x.inner[2]
	if o.op == "SpaceToDepth" {
		if h%b != 0 || w%b != 0 {
			return x, fmt.Errorf("%w: blocks of %d for %v", ErrFormat, b, x.inner)
		}
		y := r.permute(r.reshape(x, []int{c, h / b, b, w / b, b}), []int{2, 4, 0, 1, 3})
		return r.reshape(y, []int{c * b * b, h / b, w / b}), nil
	}
	if c%(b*b) != 0 {
		return x, fmt.Errorf("%w: blocks of %d for %v", ErrFormat, b, x.inner)
	}
	c /= b * b
	split, order := []int{b, b, c, h, w}, []int{2, 3, 0, 4, 1}
	if o.text("mode", "DCR") == "CRD" {
		split, order = []int{c, b, b, h, w}, []int{0, 3, 1, 4, 2}
	}
	return r.reshape(r.permute(r.reshape(x, split), order), []int{c, h * b, w * b}), nil
}

// dequantize computes weights that are stored as small whole numbers.
func (r *importer) dequantize(o operator, in []value) (value, error) {
	x := in[0]
	a, err1 := known(x, "values with 8 bits; only weights may have them, so the values")
	scale, err2 := known(in[1], "the scale")
	if err := errors.Join(err1, err2); err != nil {
		return x, err
	}
	zero := newArray(true, scale.shape)
	if z := optional(in, 2); !z.absent {
		var err error
		if zero, err = known(z, "the zero"); err != nil {
			return x, err
		}
	}
	if o.int("block_size", 0) != 0 || zero.len() != scale.len() {
		return x, unsupported("these settings")
	}
	step := 0 // from one scale to the next
	if scale.len() > 1 {
		k, err := x.axis(o.int("axis", 1))
		if err != nil {
			return x, err
		}
		if a.shape[k] != scale.len() {
			return x, fmt.Errorf("%w: %d scales for %v", ErrFormat, scale.len(), a.shape)
		}
		step = strides(a.shape)[k]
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
	return constant(y), nil
}

// length divides values by their length.
func (r *importer) length(o operator, in []value) (value, error) {
	x, c := in[0], &chain{r: r}
	axis, rank := o.int("axis", -1), len(x.shape())
	if axis < 0 {
		axis += rank
	}
	axes, op, square := []int64{int64(axis)}, "ReduceL2", x
	if o.op == "RMSNormalization" {
		op, square = "ReduceMean", c.binary("multiply", x, x)
		for d := axis + 1; d < rank; d++ {
			axes = append(axes, int64(d))
		}
	} else if o.int("p", 2) == 1 {
		op = "ReduceL1"
	}
	size, err := r.do(op, map[string]setting{"axes": {ints: axes}}, square)
	if err != nil {
		return x, err
	}
	if o.op == "RMSNormalization" {
		size = c.unary("sqrt", r.shift(size, o.float("epsilon", 1e-5)))
		return c.binary("multiply", c.binary("divide", x, size), in[1]), c.err
	}
	return c.binary("divide", x, size), c.err
}

// einsum translates sums of products of one or two values.
func (r *importer) einsum(o operator, in []value) (value, error) {
	x := in[0]
	equation := strings.ReplaceAll(o.text("equation", ""), " ", "")
	left, out, explicit := strings.Cut(equation, "->")
	terms := strings.Split(left, ",")
	other := func(l rune) bool { return (l < 'a' || l > 'z') && (l < 'A' || l > 'Z') }
	if len(terms) != len(in) || len(in) > 2 || strings.ContainsFunc(strings.Join(terms, "")+out, other) {
		return x, unsupported("the equation %q", equation)
	}
	if !explicit { // all letters that appear once, in the order of the alphabet
		letters := []rune(strings.ReplaceAll(left, ",", ""))
		slices.Sort(letters)
		for _, l := range letters {
			if strings.Count(left, string(l)) == 1 {
				out += string(l)
			}
		}
	}
	twice := func(s string) bool {
		return strings.ContainsFunc(s, func(l rune) bool { return strings.Count(s, string(l)) > 1 })
	}
	if twice(out) || strings.ContainsFunc(out, func(l rune) bool { return !strings.ContainsRune(left, l) }) {
		return x, unsupported("the equation %q", equation)
	}
	samples := "" // the letter of the samples
	sizes := map[rune]int{}
	for i, v := range in {
		if len(terms[i]) != len(v.shape()) || twice(terms[i]) {
			return x, unsupported("the equation %q for %v", equation, shapes(in))
		}
		if v.at >= 0 {
			s := terms[i][v.at : v.at+1]
			if samples != "" && s != samples {
				return x, unsupported("mixing the samples: %q", equation)
			}
			samples = s
		}
	}
	at := -1
	if samples != "" {
		if at = strings.Index(out, samples); at < 0 {
			return x, unsupported("computing across the samples: %q", equation)
		}
	}
	for i, v := range in {
		if v.at < 0 && samples != "" && strings.Contains(terms[i], samples) {
			return x, unsupported("other values for every sample: %q", equation)
		}
		if v.at >= 0 {
			terms[i] = strings.Replace(terms[i], samples, "", 1)
			in[i].at = 0
		}
		for k, l := range terms[i] {
			if n, ok := sizes[l]; ok && n != v.inner[k] {
				return x, fmt.Errorf("%w: %q for %v", ErrFormat, equation, shapes(in))
			}
			sizes[l] = v.inner[k]
		}
	}
	if samples != "" {
		out = strings.Replace(out, samples, "", 1)
	}
	for i := range in { // sum over letters that nobody else needs
		var dims []int
		rest := ""
		for k, l := range terms[i] {
			if strings.ContainsRune(out, l) || len(in) == 2 && strings.ContainsRune(terms[1-i], l) {
				rest += string(l)
			} else {
				dims = append(dims, k)
			}
		}
		if len(dims) > 0 {
			before := in[i].at
			in[i] = r.reduce("sum", in[i], dims, false)
			in[i].at, terms[i] = before, rest
		}
	}
	turn := func(v value, from, to string) value {
		order := make([]int, 0, len(to))
		for _, l := range to {
			order = append(order, strings.IndexRune(from, l))
		}
		return r.permute(v, order)
	}
	if len(in) == 1 {
		y := turn(in[0], terms[0], out)
		y.at = at
		return y, nil
	}
	if in[0].known != nil && in[1].known != nil {
		return x, unsupported("only constant values")
	}
	var common, first, second, inside string
	shape := func(s string) (d []int) {
		for _, l := range s {
			d = append(d, sizes[l])
		}
		return d
	}
	for _, l := range terms[0] {
		switch {
		case !strings.ContainsRune(terms[1], l):
			first += string(l)
		case strings.ContainsRune(out, l):
			common += string(l)
		default:
			inside += string(l)
		}
	}
	for _, l := range terms[1] {
		if !strings.ContainsRune(terms[0], l) {
			second += string(l)
		}
	}
	lead, n := shape(common), product(shape(inside))
	a := r.reshape(turn(in[0], terms[0], common+first+inside), append(slices.Clone(lead), product(shape(first)), n))
	b := r.reshape(turn(in[1], terms[1], common+inside+second), append(slices.Clone(lead), n, product(shape(second))))
	y := r.emit("matmul", append(slices.Clone(lead), product(shape(first)), product(shape(second))), nil, nil, a, b)
	all := common + first + second
	y = turn(r.reshape(y, shape(all)), all, out)
	y.at = at
	return y, nil
}

// scaled computes the new size of an image from the inputs of Resize and Upsample. The
// scales are those of the file or follow from the sizes.
func (r *importer) scaled(o operator, in []value) (sizes []int, scales []float64, err error) {
	x := in[0]
	wanted := unsupported("the new size; it must be constant")
	from := x.shape()
	axes, some := o.ints("axes")
	if !some {
		for d := range from {
			axes = append(axes, d)
		}
	}
	factor, size := optional(in, 2), optional(in, 3)
	if len(in) == 2 {
		factor = in[1] // Upsample and the first version of Resize
	}
	list := factor
	if factor.absent || factor.known == nil || factor.known.len() == 0 {
		list = size
	}
	if list.absent || list.known == nil || list.known.len() != len(axes) {
		return nil, nil, wanted
	}
	sizes, scales = slices.Clone(x.inner), slices.Repeat([]float64{1}, len(x.inner))
	for i, d := range axes {
		v := list.known.at(i)
		if d < 0 {
			d += len(from)
		}
		if d == x.at {
			if v != 1 && !(list.kind == kindInt64 && r.fixed > 0 && v == float64(r.fixed)) {
				return nil, nil, unsupported("another number of samples")
			}
			continue
		}
		k, err := x.axis(d)
		if err != nil {
			return nil, nil, err
		}
		n := float64(x.inner[k])
		to, scale := math.Floor(n*v), v
		if list.kind == kindInt64 {
			to, scale = v, v/n
		}
		if !(to >= 1 && to <= 1<<16) {
			return nil, nil, fmt.Errorf("%w: a new size of %v", ErrFormat, to)
		}
		sizes[k], scales[k] = int(to), scale
	}
	return sizes, scales, nil
}

// interpolate changes the size of images. Every new value is a weighted mean of old ones,
// so every dimension is a product with a matrix.
func (r *importer) interpolate(o operator, x value, sizes []int, scales []float64) (value, error) {
	mode, how := o.text("mode", "nearest"), o.text("coordinate_transformation_mode", "half_pixel")
	rounding, a := o.text("nearest_mode", "round_prefer_floor"), o.float("cubic_coeff_a", -0.75)
	if o.op == "Upsample" {
		how, rounding = "asymmetric", "floor"
	}
	if o.int("antialias", 0) != 0 || o.int("exclude_outside", 0) != 0 || o.text("keep_aspect_ratio_policy", "stretch") != "stretch" {
		return x, unsupported("these settings")
	}
	for k, to := range sizes {
		from, scale := x.inner[k], scales[k]
		if from == to && scale == 1 {
			continue
		}
		place := func(i int) float64 {
			v := float64(i)
			switch {
			case how == "asymmetric":
				return v / scale
			case how == "align_corners" && to == 1, how == "pytorch_half_pixel" && to == 1:
				return 0
			case how == "align_corners":
				return v * float64(from-1) / float64(to-1)
			}
			return (v+0.5)/scale - 0.5
		}
		switch how {
		case "asymmetric", "align_corners", "half_pixel", "pytorch_half_pixel":
		default:
			return x, unsupported("the mode %s", how)
		}
		if mode == "nearest" {
			round := map[string]func(float64) float64{
				"round_prefer_floor": func(v float64) float64 { return math.Ceil(v - 0.5) },
				"round_prefer_ceil":  func(v float64) float64 { return math.Floor(v + 0.5) }, "floor": math.Floor, "ceil": math.Ceil,
			}[rounding]
			if round == nil {
				return x, unsupported("the mode %s", rounding)
			}
			indices := make([]int, to)
			for i := range indices {
				indices[i] = max(0, min(int(round(place(i))), from-1))
			}
			x = r.choose(x, k, indices)
			continue
		}
		if mode != "linear" && mode != "cubic" {
			return x, unsupported("the mode %s", mode)
		}
		if from > maxFolded/to {
			return x, unsupported("images of this size")
		}
		if err := r.spend(from * to); err != nil {
			return x, err
		}
		m := newArray(false, []int{from, to})
		for i := range to {
			v := place(i)
			start := math.Floor(v)
			t := v - start
			weights := []float64{1 - t, t}
			if mode == "cubic" {
				start--
				near := func(t float64) float64 { return ((a+2)*t-(a+3))*t*t + 1 }
				far := func(t float64) float64 { return ((a*t-5*a)*t+8*a)*t - 4*a }
				weights = []float64{far(1 + t), near(t), near(1 - t), far(2 - t)}
			}
			for d, w := range weights {
				row := max(0, min(int(start)+d, from-1))
				m.floats[row*to+i] += float32(w)
			}
		}
		x = r.along(x, k, m)
	}
	return x, nil
}

// fill turns filters with gaps, or with another height than width, into larger square ones
// with zeros.
func (w windows) fill(weight *array) (windows, *array) {
	n := len(w.size)
	k := 0
	for i := range n {
		k = max(k, w.reach(i))
	}
	in := weight.shape
	out := newArray(false, append(slices.Clone(in[:2]), slices.Repeat([]int{k}, n)...))
	out.trained = weight.trained
	to, start := strides(out.shape), 0
	wide := windows{size: slices.Repeat([]int{k}, n), stride: w.stride, spacing: slices.Repeat([]int{1}, n), before: make([]int, n), after: make([]int, n)}
	for i := range n {
		zeros := k - w.reach(i)
		wide.before[i], wide.after[i] = w.before[i]+zeros/2, w.after[i]+zeros-zeros/2
		start += zeros / 2 * to[2+i]
	}
	from := strides(in)
	for i := range weight.len() {
		p := start
		for d := range in {
			v := i / from[d] % in[d]
			if d >= 2 {
				v *= w.spacing[d-2]
			}
			p += v * to[d]
		}
		out.floats[p] = float32(weight.at(i))
	}
	return wide, out
}
