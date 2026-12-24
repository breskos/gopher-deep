package grad

import (
	"slices"
	"strings"
)

// Einsum multiplies values and adds up the products as an equation tells. Every
// dimension gets a letter; those that are missing after the arrow are added up:
//
//	"ij,jk->ik"      the matrix product
//	"bij,bjk->bik"   the same for several pairs of matrices
//	"i,j->ij"        every value of one times every value of the other
//	"ii->i"          the diagonal
//	"ij->ji"         rows and columns exchanged
//	"...i,i->..."    three dots stand for any other dimensions
//
// Without an arrow, the result has the letters that occur once, in the order of
// the alphabet. More than two inputs are multiplied from left to right, so put
// those first whose product is small.
func (t *Tape) Einsum(equation string, xs ...*Var) *Var {
	if !t.valid("Einsum", xs...) {
		return t.failed()
	}
	terms, out, problem := parseEinsum(equation, xs)
	if problem != "" {
		return t.fail("Einsum", ErrValue, "%q: %s", equation, problem)
	}
	e := &einsum{t: t, sizes: map[rune]int{}}
	for i, x := range xs {
		for k, l := range terms[i] {
			n, known := e.sizes[l]
			if known && n != x.shape[k] && n != 1 && x.shape[k] != 1 {
				return t.fail("Einsum", ErrShape, "%q: %d and %d for the same letter", equation, n, x.shape[k])
			}
			e.sizes[l] = max(n, x.shape[k])
		}
	}
	y, term := xs[0], terms[0]
	for i := 1; i < len(xs); i++ {
		rest := string(out)
		for _, s := range terms[i+1:] {
			rest += string(s)
		}
		y, term = e.pair(y, term, xs[i], terms[i], []rune(rest))
	}
	y, term = e.sum(y, term, out)
	return e.arrange(y, term, out)
}

// parseEinsum returns the letters of every input and of the result.
func parseEinsum(equation string, xs []*Var) (terms [][]rune, out []rune, problem string) {
	left, right, arrow := strings.Cut(strings.ReplaceAll(equation, " ", ""), "->")
	parts := strings.Split(left, ",")
	if len(parts) != len(xs) || len(xs) == 0 {
		return nil, nil, "another number of inputs"
	}
	// The dimensions behind the dots get digits, aligned at the last one.
	most := 0
	for i, p := range parts {
		if strings.Contains(p, "...") {
			most = max(most, len(xs[i].shape)-len(p)+3)
		}
	}
	if most > 10 {
		return nil, nil, "too many dimensions"
	}
	letters := func(s string) bool {
		return !strings.ContainsFunc(s, func(l rune) bool { return (l < 'a' || l > 'z') && (l < 'A' || l > 'Z') })
	}
	const digits = "0123456789"
	count := map[rune]int{}
	for i, p := range parts {
		n := len(xs[i].shape)
		if before, after, dots := strings.Cut(p, "..."); dots {
			n -= len(p) - 3
			if n < 0 || !letters(before+after) {
				return nil, nil, "it does not fit the inputs"
			}
			p = before + digits[most-n:most] + after
		} else if n != len(p) || !letters(p) {
			return nil, nil, "it does not fit the inputs"
		}
		terms = append(terms, []rune(p))
		for _, l := range p {
			count[l]++
		}
	}
	if !arrow {
		right = "..."
		var once []rune
		for l, n := range count {
			if n == 1 && l > '9' {
				once = append(once, l)
			}
		}
		slices.Sort(once)
		right += string(once)
	}
	before, after, dots := strings.Cut(right, "...")
	if !letters(before + after) {
		return nil, nil, "the result needs letters"
	}
	if dots {
		right = before + digits[:most] + after
	}
	out = []rune(right)
	for i, l := range out {
		if count[l] == 0 || slices.Contains(out[:i], l) {
			return nil, nil, "every letter of the result must occur once there and in an input"
		}
	}
	return terms, out, ""
}

// einsum holds the size of every letter.
type einsum struct {
	t     *Tape
	sizes map[rune]int
}

func (e *einsum) size(term []rune) int {
	n := 1
	for _, l := range term {
		n *= e.sizes[l]
	}
	return n
}

func (e *einsum) shape(term []rune) []int {
	shape := make([]int, len(term))
	for i, l := range term {
		shape[i] = e.sizes[l]
	}
	return shape
}

// arrange brings x with the letters from into the order to. A letter that occurs
// several times in from takes the diagonal, and size 1 is repeated.
func (e *einsum) arrange(x *Var, from, to []rune) *Var {
	if e.t.err != nil || slices.Equal(from, to) && slices.Equal(x.shape, e.shape(to)) {
		return x
	}
	strides := map[rune]int{}
	for i, size := len(from)-1, 1; i >= 0; i-- {
		if x.shape[i] > 1 {
			strides[from[i]] += size
		}
		size *= x.shape[i]
	}
	steps := make([]int, len(to))
	for i, l := range to {
		steps[i] = strides[l]
	}
	return e.t.arrange(x, e.shape(to), steps)
}

// sum adds up all letters of x that are not in keep.
func (e *einsum) sum(x *Var, term, keep []rune) (*Var, []rune) {
	var stay, gone []rune
	for i, l := range term {
		switch {
		case slices.Contains(term[:i], l):
		case slices.Contains(keep, l):
			stay = append(stay, l)
		default:
			gone = append(gone, l)
		}
	}
	if len(gone) == 0 {
		return x, term
	}
	x = e.arrange(x, term, slices.Concat(stay, gone))
	if len(stay) == 0 {
		return e.t.Sum(x), stay
	}
	return e.t.Scale(e.t.MeanLast(x, len(gone)), float64(e.size(gone))), stay
}

// pair multiplies a and b and adds up the letters that are not in rest.
func (e *einsum) pair(a *Var, ta []rune, b *Var, tb []rune, rest []rune) (*Var, []rune) {
	t := e.t
	a, ta = e.sum(a, ta, slices.Concat(tb, rest))
	b, tb = e.sum(b, tb, slices.Concat(ta, rest))
	var common, first, inside, second []rune
	for i, l := range ta {
		switch {
		case slices.Contains(ta[:i], l):
		case !slices.Contains(tb, l):
			first = append(first, l)
		case slices.Contains(rest, l):
			common = append(common, l)
		default:
			inside = append(inside, l)
		}
	}
	for i, l := range tb {
		if !slices.Contains(ta, l) && !slices.Contains(tb[:i], l) {
			second = append(second, l)
		}
	}
	term := slices.Concat(common, first, second)
	if len(inside) == 0 || len(first)+len(second) == 0 && len(common) > 0 {
		all := slices.Concat(term, inside)
		return e.sum(t.Mul(e.arrange(a, ta, all), e.arrange(b, tb, all)), all, term)
	}
	n, m, k, s := e.size(common), e.size(first), e.size(inside), e.size(second)
	a = e.arrange(a, ta, slices.Concat(common, first, inside))
	b = e.arrange(b, tb, slices.Concat(common, inside, second))
	if len(common) == 0 {
		return t.Reshape(t.MatMul(t.Reshape(a, m, k), t.Reshape(b, k, s)), e.shape(term)...), term
	}
	return t.Reshape(t.MatMul(t.Reshape(a, n, m, k), t.Reshape(b, n, k, s)), e.shape(term)...), term
}
