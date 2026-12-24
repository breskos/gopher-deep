package onnx

import (
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/nn"
)

// windows are parts of an image or a sequence that filters and pools look at.
type windows struct {
	size, stride  []int
	before, after []int
	spacing       []int // between the values that a filter looks at
}

// windows reads and checks the settings of windows that slide over the
// dimensions after the channels.
func (r *importer) windows(o operator, x value, kernel []int) (windows, error) {
	n := len(x.inner) - 1
	w := windows{size: kernel, stride: slices.Repeat([]int{1}, max(n, 0)), before: make([]int, max(n, 0)), after: make([]int, max(n, 0))}
	if x.at != 0 || x.known != nil || n < 1 || n > 3 || len(kernel) != n {
		return w, unsupported("windows of the shape %v for %v", kernel, shapes([]value{x}))
	}
	if s, ok := o.ints("strides"); ok {
		w.stride = s
	}
	w.spacing = slices.Repeat([]int{1}, n)
	dilations, _ := o.ints("dilations")
	if o.op == "Conv" && len(dilations) == n {
		w.spacing = dilations
	} else if slices.ContainsFunc(dilations, func(d int) bool { return d != 1 }) {
		return w, unsupported("windows with gaps (dilations %v)", dilations)
	}
	if len(w.stride) != n || slices.Min(w.spacing) < 1 || slices.Max(w.spacing) > 1<<16 {
		return w, ErrFormat
	}
	for i := range n {
		if w.size[i] < 1 || w.size[i] > 1<<16 || w.stride[i] < 1 || w.stride[i] > 1<<16 {
			return w, fmt.Errorf("%w: windows of %v with strides %v", ErrFormat, w.size, w.stride)
		}
	}
	switch auto := o.text("auto_pad", "NOTSET"); auto {
	case "NOTSET":
		if pads, ok := o.ints("pads"); ok {
			if len(pads) != 2*n {
				return w, ErrFormat
			}
			w.before, w.after = pads[:n], pads[n:]
		}
	case "VALID":
	case "SAME_UPPER", "SAME_LOWER":
		if o.op == "ConvTranspose" {
			return w, unsupported("auto_pad")
		}
		for i := range n {
			size := x.inner[i+1]
			total := max(((size+w.stride[i]-1)/w.stride[i]-1)*w.stride[i]+w.reach(i)-size, 0)
			w.before[i], w.after[i] = total/2, total-total/2
			if auto == "SAME_LOWER" {
				w.before[i], w.after[i] = w.after[i], w.before[i]
			}
		}
	default:
		return w, fmt.Errorf("%w: auto_pad %q", ErrFormat, auto)
	}
	for i := range n {
		if min(w.before[i], w.after[i]) < 0 || max(w.before[i], w.after[i]) > 1<<16 {
			return w, unsupported("borders of %v and %v", w.before, w.after)
		}
		if o.op != "ConvTranspose" && x.inner[i+1]+w.before[i]+w.after[i] < w.reach(i) {
			return w, unsupported("windows of %v that are larger than the input %v", w.size, x.inner)
		}
	}
	return w, nil
}

// reach returns the length of the windows with their gaps.
func (w windows) reach(i int) int { return (w.size[i]-1)*w.spacing[i] + 1 }

// square reports whether the windows are the same in all directions, except for
// the depth of flat ones.
func (w windows) square() bool {
	k := 0
	if w.flat() {
		k = 1
	}
	return !slices.ContainsFunc(w.size[k:], func(n int) bool { return n != w.size[k] }) &&
		!slices.ContainsFunc(w.stride[k:], func(n int) bool { return n != w.stride[k] })
}

// flat reports whether windows over volumes are only one layer deep.
func (w windows) flat() bool {
	return len(w.size) == 3 && w.size[0] == 1 && w.stride[0] == 1 && w.before[0] == 0 && w.after[0] == 0 && (w.size[1] > 1 || w.stride[1] > 1)
}

// slid returns the shape after windows with even borders have moved over x.
func (w windows) slid(x value, channels, pad int, transposed bool) []int {
	out := []int{channels}
	for i, n := range x.inner[1:] {
		p := pad
		if i == 0 && w.flat() {
			p = 0
		}
		if transposed {
			out = append(out, (n-1)*w.stride[i]+w.size[i]-2*p)
		} else {
			out = append(out, (n+2*p-w.reach(i))/w.stride[i]+1)
		}
	}
	return out
}

// even returns the width of the border if it is the same everywhere.
func (w windows) even() (int, bool) {
	last := len(w.before) - 1
	p := w.before[last]
	for i := range w.before {
		if i == 0 && w.flat() {
			continue
		}
		if w.before[i] != p || w.after[i] != p {
			return 0, false
		}
	}
	return p, true
}

// border adds the borders as values.
func (r *importer) border(x value, w windows, v float32) value {
	for i := range w.before {
		x = r.pad(x, i+1, w.before[i], w.after[i], v)
	}
	return x
}

func (r *importer) conv(o operator, in []value) (value, error) {
	x := in[0]
	weight, err := known(in[1], "the weights")
	if err != nil {
		return x, err
	}
	if len(weight.shape) < 3 {
		return x, unsupported("weights of the shape %v", weight.shape)
	}
	w, err := r.windows(o, x, weight.shape[2:])
	if err != nil {
		return x, err
	}
	groups, transposed := o.int("group", 1), o.op == "ConvTranspose"
	filters, channels := weight.shape[0], weight.shape[1]
	if transposed {
		filters, channels = channels, filters
	}
	if groups < 1 || x.inner[0] != channels*groups {
		return x, fmt.Errorf("%w: weights %v for %v in %d groups", ErrFormat, weight.shape, shapes(in[:1]), groups)
	}
	last := len(w.size) - 1
	if last == 0 && groups > 1 { // a sequence is an image with a height of 1
		n := weight.shape[2]
		y := r.reshape(x, []int{x.inner[0], 1, x.inner[1]})
		w = windows{size: []int{1, n}, stride: []int{w.stride[0], w.stride[0]}, spacing: []int{1, w.spacing[0]}, before: []int{0, w.before[0]}, after: []int{0, w.after[0]}}
		z, err := r.filter(o, y, weight.reshape([]int{filters, channels, 1, n}), w, in)
		if err != nil {
			return z, err
		}
		return r.reshape(z, []int{z.inner[0], z.inner[2]}), nil
	}
	return r.filter(o, x, weight, w, in)
}

// filter moves filters over x. The first two dimensions of the weights are valid.
func (r *importer) filter(o operator, x value, weight *array, w windows, in []value) (value, error) {
	groups, transposed, last := o.int("group", 1), o.op == "ConvTranspose", len(w.size)-1
	filters := weight.shape[0]
	if transposed {
		filters = weight.shape[1]
	}
	if !transposed && last > 0 && (!w.square() || !w.spaced()) && !slices.ContainsFunc(w.stride, func(s int) bool { return s != w.stride[0] }) {
		reach := 0
		for i := range w.size {
			reach = max(reach, w.reach(i))
		}
		size := weight.shape[0] * weight.shape[1]
		for range w.size {
			if size > maxFolded/reach {
				return x, unsupported("filters of %v with gaps of %v", w.size, w.spacing)
			}
			size *= reach
		}
		if err := r.spend(size); err != nil {
			return x, err
		}
		w, weight = w.fill(weight)
	}
	if !w.square() || last > 0 && !w.spaced() {
		return x, unsupported("filters of %v with strides %v; the strides must be the same", w.size, w.stride)
	}
	params := map[string][]float32{}
	opts := []nn.ConvOption{nn.Stride(w.stride[last])}
	if b := optional(in, 2); !b.absent {
		bias, err := known(b, "the bias")
		if err != nil {
			return x, err
		}
		params["bias"] = bias.float32s()
	} else {
		opts = append(opts, nn.NoBias())
	}
	if w.flat() {
		opts = append(opts, nn.Flat())
	}
	pad, even := w.even()
	if transposed {
		extra, _ := o.ints("output_padding")
		size, _ := o.ints("output_shape")
		if last < 1 || groups != 1 || !even || pad >= w.size[last] || len(size) > 0 || slices.ContainsFunc(extra, func(v int) bool { return v != 0 }) {
			return x, unsupported("these settings")
		}
		params["weight"] = weight.float32s()
		return r.layer(nn.ConvTranspose(filters, w.size[last], append(opts, nn.Padding(pad))...), x, w.slid(x, filters, pad, true), params), nil
	}
	steps := (x.inner[1]+w.before[0]+w.after[0]-w.reach(0))/w.stride[0] + 1
	if len(w.size) == 1 && w.before[0] == w.reach(0)-1 && w.after[0] == 0 {
		opts = append(opts, nn.PastOnly())
	} else {
		if !even || pad >= w.reach(last) {
			x, pad = r.border(x, w, 0), 0
		}
		opts = append(opts, nn.Padding(pad))
	}
	if last > 0 {
		if groups > 1 {
			if last > 1 {
				return x, unsupported("filters over volumes in %d groups", groups)
			}
			opts = append(opts, nn.Groups(groups))
		}
		params["weight"] = weight.float32s()
		if w.spacing[last] > 1 {
			opts = append(opts, nn.Dilation(w.spacing[last]))
		}
		return r.layer(nn.Conv(filters, w.size[last], opts...), x, w.slid(x, filters, pad, false), params), nil
	}
	// Conv1D expects the steps before the values.
	params["weight"] = weight.permute([]int{0, 2, 1}).float32s()
	if w.spacing[0] > 1 {
		opts = append(opts, nn.Dilation(w.spacing[0]))
	}
	y := r.layer(nn.Conv1D(filters, w.size[0], opts...), r.permute(x, []int{1, 0}), []int{steps, filters}, params)
	return r.permute(y, []int{1, 0}), nil
}

func (r *importer) pool(o operator, x value) (value, error) {
	kernel, _ := o.ints("kernel_shape")
	if len(r.file.nodes[r.current].out) > 1 && len(r.users[r.file.nodes[r.current].out[1]]) > 0 {
		return x, unsupported("the positions of the largest values")
	}
	w, err := r.windows(o, x, kernel)
	if err != nil {
		return x, err
	}
	largest := o.op == "MaxPool"
	if o.int("ceil_mode", 0) != 0 {
		w.before, w.after = slices.Clone(w.before), slices.Clone(w.after)
		for i := range w.size {
			size := x.inner[i+1] + w.before[i]
			rest := (size + w.after[i] - w.size[i]) % w.stride[i]
			// One more window, unless it would lie in the border.
			if next := size + w.after[i] - w.size[i] - rest + w.stride[i]; rest > 0 && next < size {
				if !largest {
					return x, unsupported("incomplete windows at the border (ceil_mode)")
				}
				w.after[i] += w.stride[i] - rest
			}
		}
	}
	pad, even := w.even()
	var fill float32
	if largest {
		fill = -1e30
	}
	counted := largest || pad == 0 && even || o.int("count_include_pad", 0) != 0
	from := x.inner
	if len(w.size) == 1 { // windows over sequences: choose the steps, then reduce
		if !counted {
			return x, unsupported("averages without the border over sequences")
		}
		x = r.border(x, w, fill)
		n := (x.inner[1]-w.size[0])/w.stride[0] + 1
		if n > maxFolded/w.size[0] {
			return x, unsupported("%d windows", n)
		}
		indices := make([]int, 0, n*w.size[0])
		for i := range n {
			for k := range w.size[0] {
				indices = append(indices, i*w.stride[0]+k)
			}
		}
		if !ordered(indices) || len(indices) != x.inner[1] {
			x = r.choose(x, 1, indices)
		}
		x = r.reshape(x, []int{x.inner[0], n, w.size[0]})
		op := "mean"
		if largest {
			op = "max"
		}
		return r.reduce(op, x, []int{2}, false), nil
	}
	if !w.square() {
		return x, unsupported("windows of %v with strides %v; they must be square", w.size, w.stride)
	}
	last := len(w.size) - 1
	if !even || pad > w.size[last]/2 {
		x, pad = r.border(x, w, fill), 0
	}
	out := w.slid(x, x.inner[0], pad, false)
	opts := []nn.ConvOption{nn.Stride(w.stride[last]), nn.Padding(pad)}
	if w.flat() {
		opts = append(opts, nn.Flat())
	}
	if largest {
		return r.layer(nn.MaxPool(w.size[last], opts...), x, out, nil), nil
	}
	y := r.layer(nn.AvgPool(w.size[last], opts...), x, out, nil)
	if counted {
		return y, nil
	}
	if last > 1 {
		return x, unsupported("averages without the border over volumes")
	}
	// The mean of the values without the border.
	inside := func(d, i int) int {
		start := i*w.stride[d] - w.before[d]
		return min(start+w.size[d], from[d+1]) - max(start, 0)
	}
	f := newArray(false, []int{1, out[1], out[2]})
	for i := range f.floats {
		f.floats[i] = float32(w.size[0]*w.size[1]) / float32(max(inside(0, i/out[2])*inside(1, i%out[2]), 1))
	}
	return r.emit("multiply", out, nil, nil, y, constant(f)), nil
}

func (r *importer) resize(o operator, in []value) (value, error) {
	x := in[0]
	if x.at != 0 || x.known != nil || len(x.inner) != 3 && len(x.inner) != 4 {
		return x, unsupported("the shape %v", shapes(in[:1]))
	}
	sizes, scales, err := r.scaled(o, in)
	if err != nil {
		return x, err
	}
	how, rounding := o.text("coordinate_transformation_mode", "half_pixel"), o.text("nearest_mode", "round_prefer_floor")
	repeats := how == "asymmetric" && rounding == "floor" || how == "half_pixel" && rounding != "floor" && rounding != "ceil"
	factor := scales[1]
	if o.text("mode", "nearest") == "nearest" && (repeats || o.op == "Upsample") && scales[0] == 1 && factor == math.Trunc(factor) && factor >= 1 &&
		!slices.ContainsFunc(scales[1:], func(f float64) bool { return f != factor }) {
		return r.layer(nn.Upsample(int(factor)), x, sizes, nil), nil
	}
	return r.interpolate(o, x, sizes, scales)
}

func (r *importer) batchNorm(o operator, in []value) (value, error) {
	x := in[0]
	if o.int("training_mode", 0) != 0 {
		return x, unsupported("the training mode; export the model for predictions")
	}
	if x.at != 0 || x.known != nil || len(x.inner) == 0 {
		return x, unsupported("the shape %v", shapes(in[:1]))
	}
	params := map[string][]float32{}
	for i, name := range []string{"gain", "shift", "mean", "variance"} {
		a, err := known(in[i+1], name)
		if err != nil {
			return x, err
		}
		if a.len() != x.inner[0] {
			return x, fmt.Errorf("%w: %d values for %d channels", ErrFormat, a.len(), x.inner[0])
		}
		params[name] = a.float32s()
	}
	// The layer adds 1e-5 to the variance; another number goes into the gain.
	if e := o.float("epsilon", epsilon); math.Abs(e-epsilon) > 1e-9 {
		for i, v := range params["variance"] {
			params["gain"][i] *= float32(math.Sqrt((float64(v) + epsilon) / (float64(v) + e)))
		}
	}
	return r.layer(nn.BatchNorm(), x, x.inner, params), nil
}

// standardize brings the values along some dimensions to mean 0 and deviation 1.
func (r *importer) standardize(x value, dims []int, e float64) value {
	d := r.emit("subtract", x.inner, nil, nil, x, r.reduce("mean", x, dims, true))
	v := r.reduce("mean", r.emit("multiply", x.inner, nil, nil, d, d), dims, true)
	return r.emit("divide", x.inner, nil, nil, d, r.emit("sqrt", v.inner, nil, nil, r.shift(v, e)))
}

func (r *importer) norm(o operator, in []value) (value, error) {
	x, e := in[0], o.float("epsilon", epsilon)
	usual := math.Abs(e-epsilon) < 1e-9
	if x.known != nil || x.at != 0 || len(x.inner) == 0 {
		return x, unsupported("the shape %v", shapes(in[:1]))
	}
	gain, err := known(in[1], "the gain")
	if err != nil {
		return x, err
	}
	shift := newArray(false, gain.shape)
	if b := optional(in, 2); !b.absent {
		if shift, err = known(b, "the shift"); err != nil {
			return x, err
		}
	}
	params := map[string][]float32{"gain": gain.float32s(), "shift": shift.float32s()}
	channels, last := x.inner[0], len(x.inner)-1
	fits := func(n int) bool { return len(params["gain"]) == n && len(params["shift"]) == n }
	var y value
	shape := gain.shape
	switch o.op {
	case "LayerNormalization":
		first, err := x.axis(o.int("axis", -1))
		if err != nil {
			return x, err
		}
		if first == last && e > 0 && fits(x.inner[last]) {
			var opts []nn.NormOption
			if !usual {
				opts = append(opts, nn.Epsilon(e))
			}
			return r.layer(nn.LayerNorm(opts...), x, x.inner, params), nil
		}
		var dims []int
		for d := first; d <= last; d++ {
			dims = append(dims, d)
		}
		y = r.standardize(x, dims, e)
	case "GroupNormalization":
		groups := o.int("num_groups", 0)
		if !fits(channels) || !usual || groups < 1 || channels%groups != 0 {
			return x, unsupported("%d groups of %d channels with %d gains", groups, channels, gain.len())
		}
		return r.layer(nn.GroupNorm(groups), x, x.inner, params), nil
	default:
		if !fits(channels) || last == 0 {
			return x, fmt.Errorf("%w: %d gains for %v", ErrFormat, gain.len(), shapes(in[:1]))
		}
		if usual {
			return r.layer(nn.GroupNorm(channels), x, x.inner, params), nil
		}
		dims := make([]int, last)
		for i := range dims {
			dims[i] = i + 1
		}
		y = r.standardize(x, dims, e)
		shape = slices.Concat([]int{channels}, slices.Repeat([]int{1}, last))
	}
	if gain.len() != product(shape) || shift.len() != product(shape) {
		return x, ErrFormat
	}
	for _, step := range []struct {
		op string
		a  *array
	}{{"multiply", gain}, {"add", shift}} {
		if y, err = r.binary(step.op, y, constant(step.a.reshape(shape))); err != nil {
			return x, err
		}
	}
	return y, nil
}

// reduce combines all values along dimensions of the inner shape.
func (r *importer) reduce(op string, x value, dims []int, keep bool) value {
	y := x
	y.inner = nil
	for i, d := range x.inner {
		switch {
		case !slices.Contains(dims, i):
			y.inner = append(y.inner, d)
		case keep:
			y.inner = append(y.inner, 1)
		}
	}
	if x.known != nil {
		n := product(x.inner) / max(product(y.inner), 1)
		switch op {
		case "max":
			y.known = x.known.reduce(dims, math.Inf(-1), math.Max)
		case "product":
			y.known = x.known.reduce(dims, 1, func(p, v float64) float64 { return p * v })
		default:
			y.known = x.known.reduce(dims, 0, func(s, v float64) float64 { return s + v })
			if op == "mean" {
				for i := range y.known.len() {
					y.known.set(i, y.known.at(i)/float64(n))
				}
			}
		}
		y.known = y.known.reshape(y.inner)
		return y
	}
	var args []float64
	if keep {
		args = []float64{1}
	}
	z := r.emit(op, y.inner, dims, args, x)
	z.kind = x.kind
	return z
}

func (r *importer) reduceOperator(o operator, in []value) (value, error) {
	x := in[0]
	var dims []int
	keep := o.int("keepdims", 1) != 0
	if o.op == "GlobalAveragePool" || o.op == "GlobalMaxPool" {
		if x.at != 0 || len(x.inner) < 2 {
			return x, unsupported("the shape %v", shapes(in[:1]))
		}
		for d := 1; d < len(x.inner); d++ {
			dims = append(dims, d)
		}
	} else {
		axes, _, err := integers(o, in, 1, "axes")
		if err != nil {
			return x, err
		}
		if len(axes) == 0 {
			if o.int("noop_with_empty_axes", 0) != 0 {
				return x, nil
			}
			for d := range x.shape() {
				axes = append(axes, d)
			}
		}
		for _, d := range axes {
			k, err := x.axis(d)
			if err != nil {
				return x, err
			}
			if slices.Contains(dims, k) {
				return x, ErrFormat
			}
			dims = append(dims, k)
		}
	}
	at := x.at // moves if dimensions before it disappear
	if !keep {
		for _, d := range dims {
			if d < x.at {
				at--
			}
		}
	}
	var y value
	switch o.op {
	case "ReduceMean", "GlobalAveragePool":
		y = r.reduce("mean", x, dims, keep)
	case "ReduceSum":
		y = r.reduce("sum", x, dims, keep)
	case "ReduceMax", "GlobalMaxPool":
		y = r.reduce("max", x, dims, keep)
	case "ReduceMin":
		y = r.scale(r.reduce("max", r.scale(x, -1), dims, keep), -1)
	case "ReduceL2":
		square, err := r.binary("multiply", x, x)
		if err != nil {
			return x, err
		}
		if y, err = r.unary("sqrt", r.reduce("sum", square, dims, keep)); err != nil {
			return x, err
		}
	default: // ReduceProd, mostly for shapes
		if x.known == nil {
			return x, unsupported("this operator")
		}
		y = r.reduce("product", x, dims, keep)
	}
	y.at = at
	return y, nil
}

func (r *importer) recurrent(o operator, in []value) ([]value, error) {
	x := in[0]
	at := 1
	if o.int("layout", 0) != 0 {
		at = 0
	}
	if x.known != nil || x.at != at || len(x.inner) != 2 {
		return nil, unsupported("the shape %v", shapes(in[:1]))
	}
	direction := o.text("direction", "forward")
	directions := 1
	if direction == "bidirectional" {
		directions = 2
	}
	order, names := []int{1, 0, 2}, []string{"Sigmoid", "Tanh"} // update, reset, new value
	if o.op == "LSTM" {
		order, names = []int{0, 3, 1, 2}, []string{"Sigmoid", "Tanh", "Tanh"} // input, output, forget, new value
		if out := r.file.nodes[r.current].out; len(out) > 2 && len(r.users[out[2]]) > 0 {
			return nil, unsupported("the inner state as a result")
		}
	} else if o.int("linear_before_reset", 0) == 0 {
		return nil, unsupported("linear_before_reset=0")
	}
	if words := o.settings["activations"].words; len(words) > 0 && !slices.Equal(words, slices.Repeat(names, directions)) {
		return nil, unsupported("the activations %v", words)
	}
	if o.float("clip", 0) != 0 || o.int("input_forget", 0) != 0 || !optional(in, 7).absent {
		return nil, unsupported("these settings")
	}
	if s := optional(in, 4); !s.absent && (s.known == nil || !s.known.all(func(v float64) bool { return v == float64(x.inner[0]) })) {
		return nil, unsupported("sequences of different length")
	}
	for i := 5; i <= 6; i++ {
		if s := optional(in, i); !s.absent && (s.known == nil || !s.known.all(func(v float64) bool { return v == 0 })) {
			return nil, unsupported("a start other than zero")
		}
	}
	steps, n, h, gates := x.inner[0], x.inner[1], o.int("hidden_size", 0), len(order)
	var parts [3][]float32
	for i, name := range []string{"weights", "weights of the state", "bias"} {
		v := optional(in, i+1)
		if v.absent && i == 2 {
			parts[i] = make([]float32, directions*2*gates*max(h, 0))
			continue
		}
		a, err := known(v, "the "+name)
		if err != nil {
			return nil, err
		}
		parts[i] = a.float32s()
	}
	if h < 1 || h > 1<<16 || len(parts[0]) != directions*gates*h*n || len(parts[1]) != directions*gates*h*h || len(parts[2]) != directions*2*gates*h {
		return nil, fmt.Errorf("%w: wrong number of weights", ErrFormat)
	}
	params := map[string][]float32{}
	for d := range directions {
		path := [...]string{"", "back."}[d]
		for _, p := range []struct {
			name        string
			from        []float32
			width, skip int
		}{{"input_weight", parts[0], n, gates}, {"state_weight", parts[1], h, gates}, {"input_bias", parts[2], 1, 2 * gates}, {"state_bias", parts[2][gates*h:], 1, 2 * gates}} {
			size, start := h*p.width, d*p.skip*h*p.width
			out := make([]float32, gates*size)
			for k, gate := range order {
				copy(out[gate*size:(gate+1)*size], p.from[start+k*size:])
			}
			params[path+p.name] = out
		}
	}
	var opts []nn.RecurrentOption
	if directions == 2 {
		opts = append(opts, nn.Bidirectional())
	}
	l := nn.GRU(h, opts...)
	if o.op == "LSTM" {
		l = nn.LSTM(h, opts...)
	}
	backwards := make([]int, steps)
	for i := range backwards {
		backwards[i] = steps - 1 - i
	}
	if direction == "reverse" {
		x = r.choose(x, 0, backwards)
	}
	y := r.layer(l, x, []int{steps, directions * h}, params)
	last := r.slice(y, 0, steps-1, steps)
	if directions == 2 { // the way back ends at the first step
		var err error
		if last, err = r.join(1, r.slice(last, 1, 0, h), r.slice(r.slice(y, 0, 0, 1), 1, h, 2*h)); err != nil {
			return nil, err
		}
	}
	if direction == "reverse" {
		y = r.choose(y, 0, backwards)
	}
	y, last = r.reshape(y, []int{steps, directions, h}), r.reshape(last, []int{directions, h})
	y.at, last.at = 2*at, at
	return []value{y, last}, nil
}

// spaced reports whether the gaps are the same in both directions of images,
// which Conv computes itself with Dilation, or whether there are none.
func (w windows) spaced() bool {
	if slices.Max(w.spacing) == 1 {
		return true
	}
	return len(w.spacing) == 2 && w.spacing[0] == w.spacing[1]
}
