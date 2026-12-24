package onnx

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// batch stands for the number of samples in shapes, which is not known when a
// file is read. It is a prime number that no other dimension reaches.
const batch = 1<<30 - 35

// maxFolded is the number of values that operators without the input of the
// network may create, so that a small file cannot fill the memory.
const maxFolded = 1 << 26

// array is a value that is known when the file is read.
type array struct {
	shape  []int
	floats []float32
	ints   []int64 // instead of floats if whole
	whole  bool    // whole numbers, or true and false
	kind   int     // the type in the file, if it is known
	// trained is true for weights, also after their order or shape has changed.
	trained bool
}

// count returns the number of values of a shape.
func count(shape []int) (int, error) {
	n := 1
	for _, d := range shape {
		if d < 0 || d > 0 && n > math.MaxInt32/d {
			return 0, fmt.Errorf("%w: invalid shape %v", ErrFormat, shape)
		}
		n *= d
	}
	return n, nil
}

func newArray(whole bool, shape []int) *array {
	a := &array{shape: slices.Clone(shape), whole: whole}
	n := product(shape)
	if whole {
		a.ints = make([]int64, n)
	} else {
		a.floats = make([]float32, n)
	}
	return a
}

// numbers returns an array of whole numbers with one dimension.
func numbers(v ...int) *array {
	a := newArray(true, []int{len(v)})
	for i, n := range v {
		a.ints[i] = int64(n)
	}
	return a
}

func (a *array) len() int { return len(a.floats) + len(a.ints) }

func (a *array) at(i int) float64 {
	if a.whole {
		return float64(a.ints[i])
	}
	return float64(a.floats[i])
}

func (a *array) set(i int, v float64) {
	if a.whole {
		a.ints[i] = int64(max(-1<<62, min(v, 1<<62)))
	} else {
		a.floats[i] = float32(v)
	}
}

// all reports whether all values pass a test.
func (a *array) all(test func(float64) bool) bool {
	for i := range a.len() {
		if !test(a.at(i)) {
			return false
		}
	}
	return true
}

// list returns the values as whole numbers in the range of int.
func (a *array) list() []int {
	out := make([]int, a.len())
	for i := range out {
		out[i] = int(clampInt(int64(max(-1<<62, min(a.at(i), 1<<62)))))
	}
	return out
}

// float32s returns the values for a network, which has no infinite ones.
func (a *array) float32s() []float32 {
	const largest = 1e30
	out := make([]float32, a.len())
	for i := range out {
		out[i] = float32(max(-largest, min(a.at(i), largest)))
	}
	return out
}

// convert returns the values as whole or other numbers.
func (a *array) convert(whole bool) *array {
	if a.whole == whole {
		return a
	}
	out := newArray(whole, a.shape)
	for i := range a.len() {
		out.set(i, a.at(i))
	}
	return out
}

func (a *array) reshape(shape []int) *array {
	b := *a
	b.shape = slices.Clone(shape)
	return &b
}

// pick returns an array whose values come from other places. from[i] is the
// distance in a between two neighbors along dimension i.
func (a *array) pick(shape, from []int, start int) *array {
	out := newArray(a.whole, shape)
	out.trained = a.trained
	at := make([]int, len(shape))
	for i, pos := 0, start; i < out.len(); i++ {
		if a.whole {
			out.ints[i] = a.ints[pos]
		} else {
			out.floats[i] = a.floats[pos]
		}
		for d := len(shape) - 1; d >= 0; d-- {
			at[d]++
			pos += from[d]
			if at[d] < shape[d] {
				break
			}
			pos -= shape[d] * from[d]
			at[d] = 0
		}
	}
	return out
}

func strides(shape []int) []int {
	out, n := make([]int, len(shape)), 1
	for i := len(shape) - 1; i >= 0; i-- {
		out[i] = n
		n *= shape[i]
	}
	return out
}

func (a *array) permute(order []int) *array {
	s := strides(a.shape)
	shape, from := make([]int, len(order)), make([]int, len(order))
	for i, d := range order {
		shape[i], from[i] = a.shape[d], s[d]
	}
	return a.pick(shape, from, 0)
}

// expand repeats an array to a shape that common has checked.
func (a *array) expand(shape []int) *array {
	if slices.Equal(a.shape, shape) {
		return a
	}
	s, from, missing := strides(a.shape), make([]int, len(shape)), len(shape)-len(a.shape)
	for i := range from {
		if i >= missing && a.shape[i-missing] > 1 {
			from[i] = s[i-missing]
		}
	}
	return a.pick(shape, from, 0)
}

// choose returns the entries of a dimension with the given numbers.
func (a *array) choose(dim int, indices []int) *array {
	outer, inner := product(a.shape[:dim]), product(a.shape[dim+1:])
	shape := slices.Clone(a.shape)
	shape[dim] = len(indices)
	out := newArray(a.whole, shape)
	out.trained = a.trained
	to := 0
	for o := range outer {
		for _, k := range indices {
			from := (o*a.shape[dim] + k) * inner
			if a.whole {
				copy(out.ints[to:], a.ints[from:from+inner])
			} else {
				copy(out.floats[to:], a.floats[from:from+inner])
			}
			to += inner
		}
	}
	return out
}

func joinArrays(dim int, all []*array) *array {
	shape := slices.Clone(all[0].shape)
	shape[dim] = 0
	for _, a := range all {
		shape[dim] += a.shape[dim]
	}
	out := newArray(all[0].whole, shape)
	to, outer := 0, product(shape[:dim])
	for o := range outer {
		for _, a := range all {
			n := a.len() / outer
			for i := range n {
				out.set(to, a.at(o*n+i))
				to++
			}
		}
	}
	return out
}

// reduce combines the values along some dimensions, which stay with size 1.
func (a *array) reduce(dims []int, start float64, f func(sum, v float64) float64) *array {
	shape := slices.Clone(a.shape)
	for _, d := range dims {
		shape[d] = 1
	}
	out, s, own := newArray(a.whole, shape), strides(shape), strides(a.shape)
	for i := range out.len() {
		out.set(i, start)
	}
	for i := range a.len() {
		to := 0
		for d := range shape {
			if shape[d] > 1 {
				to += i / own[d] % a.shape[d] * s[d]
			}
		}
		out.set(to, f(out.at(to), a.at(i)))
	}
	return out
}

func (a *array) matmul(b *array) *array {
	rows, n, cols := a.shape[0], a.shape[1], b.shape[1]
	out := newArray(a.whole && b.whole, []int{rows, cols})
	for i := range rows {
		for j := range cols {
			var sum float64
			for k := range n {
				sum += a.at(i*n+k) * b.at(k*cols+j)
			}
			out.set(i*cols+j, sum)
		}
	}
	return out
}

// common returns the shape to which both can be repeated, as in NumPy.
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
			return nil, fmt.Errorf("the shapes %v and %v do not fit", a, b)
		}
	}
	return out, nil
}

func truth(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// unary functions of numbers that are known when the file is read. The name is
// that of the operation in nn.Graph.
func softplus(v float64) float64 { return max(v, 0) + math.Log1p(math.Exp(-math.Abs(v))) }

var unary = map[string]func(float64) float64{
	"relu": func(v float64) float64 { return max(v, 0) }, "sigmoid": func(v float64) float64 { return 1 / (1 + math.Exp(-v)) },
	"tanh": math.Tanh, "exp": math.Exp, "log": math.Log, "sqrt": math.Sqrt, "abs": math.Abs, "erf": math.Erf,
	"softplus": softplus, "mish": func(v float64) float64 { return v * math.Tanh(softplus(v)) },
	"hardswish": func(v float64) float64 { return v * min(max(v+3, 0), 6) / 6 },
	"floor":     math.Floor, "ceil": math.Ceil, "round": math.RoundToEven, "sin": math.Sin, "cos": math.Cos, "sign": func(v float64) float64 { return truth(v > 0) - truth(v < 0) },
}

var pairwise = map[string]func(a, b float64) float64{
	"add": func(a, b float64) float64 { return a + b }, "subtract": func(a, b float64) float64 { return a - b },
	"multiply": func(a, b float64) float64 { return a * b }, "divide": func(a, b float64) float64 { return a / b },
	"maximum": math.Max, "minimum": math.Min, "power": math.Pow,
	"equal": func(a, b float64) float64 { return truth(a == b) }, "less": func(a, b float64) float64 { return truth(a < b) },
}

var errDivide = errors.New("division of whole numbers by zero")

// combine applies a function to two arrays.
func combine(op string, a, b *array, whole bool) (*array, error) {
	shape, err := common(a.shape, b.shape)
	if err != nil {
		return nil, err
	}
	if n, err := count(shape); err != nil || n > maxFolded {
		return nil, fmt.Errorf("%w: too many constant values", ErrFormat)
	}
	if op == "divide" && a.whole && !b.all(func(v float64) bool { return v != 0 }) {
		return nil, errDivide
	}
	a, b = a.expand(shape), b.expand(shape)
	out, f := newArray(whole, shape), pairwise[op]
	for i := range out.len() {
		out.set(i, f(a.at(i), b.at(i)))
	}
	return out, nil
}
