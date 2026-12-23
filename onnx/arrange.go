package onnx

import (
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/nn"
)

// reshape changes the inner shape.
func (r *importer) reshape(x value, inner []int) value {
	y := x
	y.inner = slices.Clone(inner)
	if x.known != nil {
		y.known = x.known.reshape(inner)
		return y
	}
	source := x.id
	if source > 0 && r.nodes[source-1].Op == "reshape" { // two in a row are one
		source = r.nodes[source-1].In[0]
	}
	if slices.Equal(stored(inner), r.shapes[source]) {
		y.id = source
		return y
	}
	y.id = r.add(nn.Node{Op: "reshape", In: []int{source}, Dims: slices.Clone(stored(inner))}, inner, x.at).id
	return y
}

func ordered(order []int) bool {
	for i, d := range order {
		if i != d {
			return false
		}
	}
	return true
}

// permute reorders the dimensions of the inner shape.
func (r *importer) permute(x value, order []int) value {
	if ordered(order) {
		return x
	}
	y := x
	y.inner = make([]int, len(order))
	for i, d := range order {
		y.inner[i] = x.inner[d]
	}
	if x.known != nil {
		y.known = x.known.permute(order)
		return y
	}
	source := x.id
	if source > 0 && r.nodes[source-1].Op == "permute" && len(r.nodes[source-1].Dims) == len(order) {
		before := r.nodes[source-1]
		source = before.In[0]
		joined := make([]int, len(order))
		for i, d := range order {
			joined[i] = before.Dims[d]
		}
		if order = joined; ordered(order) {
			y.id = source
			return y
		}
	}
	y.id = r.add(nn.Node{Op: "permute", In: []int{source}, Dims: order}, y.inner, x.at).id
	return y
}

// slice keeps the entries from up to to of a dimension of the inner shape.
func (r *importer) slice(x value, dim, from, to int) value {
	if from == 0 && to == x.inner[dim] {
		return x
	}
	if x.known != nil {
		indices := make([]int, to-from)
		for i := range indices {
			indices[i] = from + i
		}
		return r.choose(x, dim, indices)
	}
	y := x
	y.inner = slices.Clone(x.inner)
	y.inner[dim] = to - from
	y.id = r.emit("slice", y.inner, []int{dim, from, to}, nil, x).id
	return y
}

func (r *importer) choose(x value, dim int, indices []int) value {
	y := x
	y.inner = slices.Clone(x.inner)
	y.inner[dim] = len(indices)
	if x.known != nil {
		y.known = x.known.choose(dim, indices)
		return y
	}
	y.id = r.emit("select", y.inner, append([]int{dim}, indices...), nil, x).id
	return y
}

// join puts values one after the other. All need the same shape otherwise.
func (r *importer) join(dim int, all ...value) (value, error) {
	if len(all) == 1 {
		return all[0], nil
	}
	out := slices.Clone(all[0].inner)
	out[dim] = 0
	arrays := make([]*array, 0, len(all))
	for _, v := range all {
		if len(v.inner) != len(out) || !slices.Equal(v.inner[:dim], out[:dim]) || !slices.Equal(v.inner[dim+1:], out[dim+1:]) {
			return v, fmt.Errorf("%w: the shapes %v do not fit", ErrFormat, shapes(all))
		}
		out[dim] += v.inner[dim]
		if v.known != nil {
			arrays = append(arrays, v.known)
		}
	}
	y := all[0]
	y.inner = out
	for _, v := range all {
		y.at = max(y.at, v.at)
		y.whole = y.whole || v.whole
	}
	if len(arrays) == len(all) {
		if err := r.spend(product(out)); err != nil {
			return y, err
		}
		y.known = joinArrays(dim, arrays)
		return y, nil
	}
	y.known = nil
	y.id = r.emit("concat", out, []int{dim}, nil, all...).id
	return y, nil
}

// expand repeats a value to a shape of the file.
func (r *importer) expand(x value, to []int) (value, error) {
	at := slices.Index(to, batch)
	inner := to
	if at >= 0 {
		inner = slices.Delete(slices.Clone(to), at, at+1)
	}
	if slices.Contains(inner, batch) || slices.ContainsFunc(inner, func(d int) bool { return d < 0 || d > batch }) {
		return x, unsupported("this use of the number of samples")
	}
	full, err := common(x.shape(), to)
	if x.at >= 0 && r.fixed > 0 && at < 0 { // the file has a number instead
		if p := len(to) - len(x.shape()) + x.at; p >= 0 && (to[p] == r.fixed || to[p] == 1) {
			fitted := slices.Clone(to)
			fitted[p] = batch
			full, err = common(x.shape(), fitted)
		}
	}
	if err != nil {
		return x, fmt.Errorf("%w: %w", ErrFormat, err)
	}
	at = slices.Index(full, batch)
	if x.at >= 0 && at != x.at+len(full)-len(x.shape()) {
		return x, unsupported("mixing the samples")
	}
	inner = full
	if at >= 0 {
		inner = slices.Delete(slices.Clone(full), at, at+1)
	}
	if n, err := count(inner); err != nil || n > maxFolded {
		return x, fmt.Errorf("%w: the shape %v is too large", ErrFormat, inner)
	}
	y := x
	if x.at < 0 && at >= 0 {
		if p := at - len(full) + len(x.inner); p >= 0 {
			y.known = x.known.reshape(slices.Delete(slices.Clone(x.inner), p, p+1))
			y.inner = y.known.shape
		}
	}
	y.at = at
	if slices.Equal(y.inner, inner) {
		return y, nil
	}
	if y.known != nil {
		if err := r.spend(product(inner)); err != nil {
			return x, err
		}
		y.known = y.known.expand(inner)
	} else {
		y.id = r.emit("expand", inner, stored(inner), nil, x).id
	}
	y.inner = slices.Clone(inner)
	return y, nil
}

// integers returns numbers that an operator has as input or, in older files, as
// setting.
func integers(o operator, in []value, i int, name string) (list []int, ok bool, err error) {
	if v := optional(in, i); !v.absent {
		a, err := known(v, name)
		if err != nil {
			return nil, false, err
		}
		return a.list(), true, nil
	}
	list, ok = o.ints(name)
	return list, ok, nil
}

// bounds limits a range to a dimension; negative numbers count from the end.
func bounds(from, to, size int) (int, int) {
	fit := func(v int) int {
		if v < 0 {
			v += size
		}
		return max(0, min(v, size))
	}
	from, to = fit(from), fit(to)
	return from, max(from, to)
}

// arrange translates operators that change the order and shape of values.
func (r *importer) arrange(o operator, in []value) (value, error) {
	x := in[0]
	shape := x.shape()
	switch o.op {
	case "Reshape":
		to, ok, err := integers(o, in, 1, "shape")
		if err != nil || !ok {
			return x, orFormat(err)
		}
		return r.reshapeTo(x, to)
	case "Flatten":
		d := o.int("axis", 1)
		if d < 0 {
			d += len(shape)
		}
		if d < 0 || d > len(shape) || x.at >= 0 && (x.at != 0 || d != 1) {
			return x, unsupported("mixing the samples")
		}
		if x.at < 0 {
			return r.reshape(x, []int{product(shape[:d]), product(shape[d:])}), nil
		}
		return r.reshape(x, []int{product(x.inner)}), nil
	case "Squeeze", "Unsqueeze":
		return r.squeeze(o, in)
	case "Transpose":
		order, ok := o.ints("perm")
		if !ok {
			for i := range shape {
				order = append(order, len(shape)-1-i)
			}
		}
		sorted := slices.Clone(order)
		slices.Sort(sorted)
		if len(order) != len(shape) || !ordered(sorted) {
			return x, fmt.Errorf("%w: order %v for %d dimensions", ErrFormat, order, len(shape))
		}
		at := -1
		var inner []int
		for i, d := range order {
			if d == x.at {
				at = i
				continue
			}
			k, _ := x.axis(d) // valid
			inner = append(inner, k)
		}
		y := r.permute(x, inner)
		y.at = at
		return y, nil
	case "Slice":
		return r.sliceOperator(o, in)
	case "Expand":
		to, err := known(in[1], "the shape")
		if err != nil {
			return x, err
		}
		return r.expand(x, to.list())
	case "Concat":
		return r.concat(o, in)
	case "Gather":
		return r.gather(o, in)
	}
	return r.padOperator(o, in)
}

func orFormat(err error) error {
	if err != nil {
		return err
	}
	return ErrFormat
}

// reshapeTo finds the samples in a new shape. They must stay together.
func (r *importer) reshapeTo(x value, to []int) (value, error) {
	shape := x.shape()
	n := product(x.inner)
	to = slices.Clone(to)
	open, rest, at := -1, 1, -1
	for i, d := range to {
		if d == 0 && i < len(shape) {
			d = shape[i]
			to[i] = d
		}
		switch {
		case d == -1 && open < 0:
			open = i
		case d == batch && at < 0 && x.at >= 0:
			at = i
		case d < 1 || d >= batch || rest > math.MaxInt32/d:
			return x, unsupported("the new shape %v", to)
		default:
			rest *= d
		}
	}
	total := n
	switch {
	case x.at < 0 || at >= 0:
	case r.fixed == 0 && open >= 0 && rest == n:
		at = open
		open = -1
		to[at] = batch
	case r.fixed > 0:
		total = n * r.fixed
	default:
		return x, unsupported("mixing the samples: %v to %v", shapes([]value{x}), to)
	}
	if open >= 0 {
		to[open] = total / rest
		rest *= to[open]
	}
	if rest != total {
		return x, fmt.Errorf("%w: %v cannot get the shape %v", ErrFormat, shapes([]value{x}), to)
	}
	before := func(s []int, at int) int { return product(s[:at]) }
	if x.at >= 0 {
		if at < 0 { // find the fixed number of samples
			for i, d := range to {
				if at < 0 && d == r.fixed && before(to, i) == before(shape, x.at) {
					at = i
				}
			}
		}
		if at < 0 || before(to, at) != before(shape, x.at) {
			return x, unsupported("mixing the samples: %v to %v", shapes([]value{x}), to)
		}
		to = slices.Delete(to, at, at+1)
	}
	y := r.reshape(x, to)
	y.at = at
	return y, nil
}

func (r *importer) squeeze(o operator, in []value) (value, error) {
	x := in[0]
	shape := x.shape()
	axes, ok, err := integers(o, in, 1, "axes")
	if err != nil {
		return x, err
	}
	rank := len(shape)
	if o.op == "Unsqueeze" {
		if !ok {
			return x, ErrFormat
		}
		rank += len(axes)
	} else if !ok {
		for i, d := range shape {
			if d == 1 {
				axes = append(axes, i)
			}
		}
	}
	axes = slices.Clone(axes)
	for i := range axes {
		if axes[i] < 0 {
			axes[i] += rank
		}
	}
	slices.Sort(axes)
	if len(slices.Compact(slices.Clone(axes))) != len(axes) || len(axes) > 0 && (axes[0] < 0 || axes[len(axes)-1] >= rank) {
		return x, fmt.Errorf("%w: dimensions %v", ErrFormat, axes)
	}
	if o.op == "Unsqueeze" {
		for _, d := range axes {
			shape = slices.Insert(shape, d, 1)
		}
	} else {
		for i := len(axes) - 1; i >= 0; i-- {
			if shape[axes[i]] != 1 {
				return x, unsupported("removing a dimension of size %d", shape[axes[i]])
			}
			shape = slices.Delete(shape, axes[i], axes[i]+1)
		}
	}
	at := slices.Index(shape, batch)
	if at >= 0 {
		shape = slices.Delete(shape, at, at+1)
	}
	y := r.reshape(x, shape)
	y.at = at
	return y, nil
}

func (r *importer) sliceOperator(o operator, in []value) (value, error) {
	x := in[0]
	starts, ok, err := integers(o, in, 1, "starts")
	ends, ok2, err2 := integers(o, in, 2, "ends")
	if err != nil || err2 != nil || !ok || !ok2 || len(starts) != len(ends) {
		return x, orFormat(firstError(err, err2))
	}
	axes, given, err := integers(o, in, 3, "axes")
	if err != nil {
		return x, err
	}
	steps, stepped, err := integers(o, in, 4, "steps")
	if err != nil {
		return x, err
	}
	if given && len(axes) != len(starts) || stepped && len(steps) != len(starts) || len(starts) > len(x.shape()) {
		return x, ErrFormat
	}
	for i := range starts {
		d, step := i, 1
		if given {
			d = axes[i]
		}
		if stepped {
			step = steps[i]
		}
		if x.at >= 0 && (d == x.at || d == x.at-len(x.shape())) && starts[i] == 0 && ends[i] >= batch && step == 1 {
			continue // all samples
		}
		k, err := x.axis(d)
		if err != nil {
			return x, err
		}
		size := x.inner[k]
		if step == 1 {
			from, to := bounds(starts[i], ends[i], size)
			if from == to && x.known == nil {
				return x, unsupported("results without values")
			}
			x = r.slice(x, k, from, to)
			continue
		}
		if step == 0 {
			return x, ErrFormat
		}
		var indices []int
		from, to := starts[i], ends[i]
		if from < 0 {
			from += size
		}
		if to < 0 {
			to += size
		}
		if step > 0 {
			for k := max(from, 0); k < min(to, size); k += step {
				indices = append(indices, k)
			}
		} else {
			for k := min(from, size-1); k > max(to, -1); k += step {
				indices = append(indices, k)
			}
		}
		if len(indices) == 0 {
			return x, unsupported("results without values")
		}
		x = r.choose(x, k, indices)
	}
	return x, nil
}

func firstError(all ...error) error {
	for _, err := range all {
		if err != nil {
			return err
		}
	}
	return nil
}

func (r *importer) split(o operator, in []value) ([]value, error) {
	x := in[0]
	k, err := x.axis(o.int("axis", 0))
	if err != nil {
		return nil, err
	}
	sizes, ok, err := integers(o, in, 1, "split")
	if err != nil {
		return nil, err
	}
	size := x.inner[k]
	if !ok {
		each := (size + len(o.out) - 1) / max(len(o.out), 1)
		for left := size; left > 0 && each > 0; left -= each {
			sizes = append(sizes, min(each, left))
		}
	}
	if len(sizes) != len(o.out) {
		return nil, fmt.Errorf("%w: %d parts for %d results", ErrFormat, len(sizes), len(o.out))
	}
	var out []value
	at := 0
	for _, n := range sizes {
		if n < 1 || n > size-at {
			return nil, fmt.Errorf("%w: parts %v of %d", ErrFormat, sizes, size)
		}
		out = append(out, r.slice(x, k, at, at+n))
		at += n
	}
	return out, nil
}

func (r *importer) concat(o operator, in []value) (value, error) {
	rank := len(in[0].shape())
	d := o.int("axis", 0)
	if d < 0 {
		d += rank
	}
	for _, v := range in {
		if v.absent || len(v.shape()) != rank || d < 0 || d >= rank {
			return in[0], fmt.Errorf("%w: the shapes %v", ErrFormat, shapes(in))
		}
	}
	all, at, err := r.align(in...)
	if err != nil {
		return in[0], err
	}
	if d == at {
		return in[0], unsupported("joining samples")
	}
	if at >= 0 && d > at {
		d--
	}
	return r.join(d, all...)
}

func (r *importer) gather(o operator, in []value) (value, error) {
	x, index := in[0], in[1]
	k, err := x.axis(o.int("axis", 0))
	if err != nil {
		return x, err
	}
	size := x.inner[k]
	if index.known != nil {
		indices := index.known.list()
		for i := range indices {
			if indices[i] < 0 {
				indices[i] += size
			}
			if indices[i] < 0 || indices[i] >= size {
				return x, fmt.Errorf("%w: entry %d of %d", ErrFormat, indices[i], size)
			}
		}
		if len(indices) == 0 || index.at >= 0 && x.at >= 0 {
			return x, unsupported("the shapes %v", shapes(in))
		}
		if x.known != nil {
			if err := r.spend(product(x.inner) / size * len(indices)); err != nil {
				return x, err
			}
		}
		at := x.at
		if x.at >= 0 && k >= x.at { // the samples stay before it
			at = x.at
		} else if x.at >= 0 {
			at = x.at - 1 + len(index.inner)
		} else if index.at >= 0 {
			at = k + index.at
		}
		y := r.choose(x, k, indices)
		y = r.reshape(y, slices.Concat(x.inner[:k], index.inner, x.inner[k+1:]))
		y.at = at
		return y, nil
	}
	table, err := known(x, "the table")
	if err != nil {
		return x, err
	}
	if len(table.shape) != 2 || k != 0 || index.kind == kindFloat {
		return x, unsupported("the shapes %v", shapes(in))
	}
	inner := append(slices.Clone(stored(index.inner)), table.shape[1])
	var y value
	if table.trained {
		y = r.layer(nn.Embedding(table.shape[0], table.shape[1]), index, inner, map[string][]float32{"weight": table.float32s()})
	} else {
		y = r.emit("lookup", inner, nil, nil, x, index)
	}
	return r.reshape(y, append(slices.Clone(index.inner), table.shape[1])), nil
}

// pad adds entries with a value before and after a dimension.
func (r *importer) pad(x value, dim, before, after int, v float32) value {
	part := func(n int) value {
		shape := slices.Clone(x.inner)
		shape[dim] = n
		a := newArray(false, shape)
		for i := range a.floats {
			a.floats[i] = v
		}
		return constant(a)
	}
	all := []value{x}
	if before > 0 {
		all = slices.Insert(all, 0, part(before))
	}
	if after > 0 {
		all = append(all, part(after))
	}
	y, _ := r.join(dim, all...) // the shapes fit
	return y
}

func (r *importer) padOperator(o operator, in []value) (value, error) {
	x := in[0]
	pads, ok, err := integers(o, in, 1, "pads")
	if err != nil || !ok {
		return x, orFormat(err)
	}
	rank := len(x.shape())
	axes, given, err := integers(o, in, 3, "axes")
	if err != nil {
		return x, err
	}
	if !given {
		for i := range rank {
			axes = append(axes, i)
		}
	}
	if len(pads) != 2*len(axes) || x.known != nil {
		return x, unsupported("%d borders for %d dimensions", len(pads), rank)
	}
	fill := o.float("value", 0)
	if v := optional(in, 2); !v.absent {
		a, err := known(v, "the value")
		if err != nil || a.len() != 1 {
			return x, orFormat(err)
		}
		fill = a.at(0)
	}
	for i, d := range axes {
		before, after := pads[i], pads[i+len(axes)]
		if before == 0 && after == 0 {
			continue
		}
		k, err := x.axis(d)
		if err != nil {
			return x, err
		}
		size := x.inner[k]
		if before < 0 || after < 0 || before > maxFolded/product(x.inner) || after > maxFolded/product(x.inner) {
			return x, unsupported("borders of %d and %d", before, after)
		}
		mode := o.text("mode", "constant")
		if mode == "constant" {
			x = r.pad(x, k, before, after, float32(max(-1e30, min(fill, 1e30))))
			continue
		}
		var indices []int
		for p := -before; p < size+after; p++ {
			at := max(0, min(p, size-1))
			if mode == "reflect" {
				at = p
				if at < 0 {
					at = -p
				}
				if at >= size {
					at = 2*(size-1) - at
				}
			}
			if at < 0 || at >= size || mode != "reflect" && mode != "edge" {
				return x, unsupported("borders of the type %s with %d and %d entries", mode, before, after)
			}
			indices = append(indices, at)
		}
		x = r.choose(x, k, indices)
	}
	return x, nil
}
