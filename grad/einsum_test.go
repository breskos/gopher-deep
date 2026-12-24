package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

// slowEinsum goes through all combinations of the letters.
func slowEinsum(terms []string, out string, xs []*Param) []float64 {
	sizes, letters := map[rune]int{}, []rune{}
	for i, s := range terms {
		for k, l := range s {
			if _, ok := sizes[l]; !ok {
				letters = append(letters, l)
			}
			sizes[l] = max(sizes[l], xs[i].Value.Dim(k))
		}
	}
	n := 1
	for _, l := range out {
		n *= sizes[l]
	}
	y, at := make([]float64, n), map[rune]int{}
	index := func(term string, size func(k int) int) (i int) {
		for k, l := range term {
			i = i*size(k) + at[l]%size(k)
		}
		return i
	}
	var walk func(k int)
	walk = func(k int) {
		if k < len(letters) {
			for i := range sizes[letters[k]] {
				at[letters[k]] = i
				walk(k + 1)
			}
			return
		}
		p := 1.0
		for i, s := range terms {
			p *= float64(xs[i].Value.Data()[index(s, xs[i].Value.Dim)])
		}
		y[index(out, func(k int) int { return sizes[rune(out[k])] })] += p
	}
	walk(0)
	return y
}

func TestEinsum(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 1))
	for _, c := range []struct {
		equation, plain string // plain has no dots and always an arrow
		shapes          [][]int
	}{
		{"ij,jk->ik", "", [][]int{{2, 3}, {3, 4}}},
		{"ij,jk", "ij,jk->ik", [][]int{{2, 3}, {3, 4}}},
		{"b i j, b j k -> b i k", "bij,bjk->bik", [][]int{{2, 2, 3}, {2, 3, 2}}},
		{"ij,kj->ki", "", [][]int{{2, 3}, {4, 3}}},
		{"i,j->ij", "", [][]int{{3}, {4}}},
		{"i,i->", "", [][]int{{4}, {4}}},
		{"ij,ij->i", "", [][]int{{3, 4}, {3, 4}}},
		{"ij,ij->ji", "", [][]int{{3, 4}, {3, 4}}},
		{"ii->i", "", [][]int{{4, 4}}},
		{"ii", "ii->", [][]int{{4, 4}}},
		{"iji->j", "", [][]int{{3, 2, 3}}},
		{"ij->ji", "", [][]int{{2, 3}}},
		{"ij->ij", "", [][]int{{2, 3}}},
		{"ijk->j", "", [][]int{{2, 3, 2}}},
		{"ij->", "", [][]int{{2, 3}}},
		{"ii,ij->j", "", [][]int{{3, 3}, {3, 2}}},
		{"...i,i->...", "abi,i->ab", [][]int{{2, 3, 4}, {4}}},
		{"...ij,...jk", "abij,bjk->abik", [][]int{{2, 3, 2, 3}, {3, 3, 2}}},
		{"b...,b->...", "bxy,b->xy", [][]int{{2, 3, 2}, {2}}},
		{"ij,jk->ik", "", [][]int{{2, 1}, {3, 4}}}, // size 1 is repeated
		{"ij,ik->jk", "", [][]int{{1, 2}, {3, 2}}},
		{"ij,jk,kl->il", "", [][]int{{2, 3}, {3, 2}, {2, 4}}},
		{"bi,ij,bj->b", "", [][]int{{2, 3}, {3, 4}, {2, 4}}},
		{"qhd,khd->hqk", "", [][]int{{2, 3, 4}, {5, 3, 4}}},
		{"a,b,ab->", "", [][]int{{2}, {3}, {2, 3}}},
		{",i->i", "", [][]int{{}, {3}}},
	} {
		if c.plain == "" {
			c.plain = c.equation
		}
		var ps []*Param
		for _, s := range c.shapes {
			p := param(t, rng, 1)
			if len(s) > 0 {
				p = param(t, rng, s...)
			} else if v, err := p.Value.Reshape(); err == nil {
				p = NewParam("scalar", v)
			}
			ps = append(ps, p)
		}
		left, out, _ := strings.Cut(c.plain, "->")
		want := slowEinsum(strings.Split(left, ","), out, ps)
		tp := NewTape(NoGrad())
		xs := make([]*Var, len(ps))
		for i, p := range ps {
			xs[i] = tp.Param(p)
			if len(c.shapes[i]) == 0 {
				xs[i] = tp.Reshape(xs[i])
			}
		}
		y := tp.Einsum(c.equation, xs...)
		if tp.Err() != nil {
			t.Errorf("%s: %v", c.equation, tp.Err())
			continue
		}
		if y.Dims() != len(out) || !slices.EqualFunc(y.Data(), want, func(a float32, b float64) bool { return math.Abs(float64(a)-b) < 1e-5 }) {
			t.Errorf("%s: %v %v, want %v", c.equation, y.Shape(), y.Data(), want)
		}
		if len(out) > 0 && len(c.shapes[0]) > 0 {
			checkOp(t, c.equation, func(tp *Tape, v []*Var) *Var { return tp.Einsum(c.equation, v...) }, ps...)
		}
	}
}

func TestEinsumErrors(t *testing.T) {
	a, _ := tensor.New(2, 3)
	for equation, n := range map[string]int{
		"ij,jk->ik": 1, "ijk->i": 1, "ij->ii": 1, "ij->k": 1, "i1->i": 1, "ij->1": 1, "...ijk->i": 1, "": 0, "ij,ji->i": 2, "...1->...": 1,
	} {
		tp := NewTape()
		xs := make([]*Var, n)
		for i := range xs {
			xs[i] = tp.Const(a)
		}
		if tp.Einsum(equation, xs...); !errors.Is(tp.Err(), ErrValue) && !errors.Is(tp.Err(), ErrShape) {
			t.Errorf("%q: %v", equation, tp.Err())
		}
	}
	tp := NewTape()
	if tp.Einsum("ij", nil); !errors.Is(tp.Err(), ErrVar) {
		t.Error(tp.Err())
	}
	big, _ := tensor.New(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
	tp = NewTape()
	if tp.Einsum("...", tp.Const(big)); !errors.Is(tp.Err(), ErrValue) {
		t.Error(tp.Err())
	}
}

func TestTopK(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 1))
	const rows, n = 40, 33
	x, _ := tensor.New(rows, n)
	for i := range x.Data() {
		x.Data()[i] = float32(rng.IntN(20)) // many are equal
	}
	for _, k := range []int{1, 2, 7, n} {
		for _, workers := range []int{1, 4} {
			tp := NewTape(NoGrad(), Workers(workers))
			y, at := tp.TopK(tp.Const(x), k)
			if tp.Err() != nil || !slices.Equal(y.Shape(), []int{rows, k}) {
				t.Fatal(y.Shape(), tp.Err())
			}
			for r := range rows {
				row, order := x.Data()[r*n:(r+1)*n], make([]int, n)
				for i := range order {
					order[i] = i
				}
				slices.SortStableFunc(order, func(a, b int) int { return int(row[b] - row[a]) })
				if !slices.Equal(at[r*k:(r+1)*k], order[:k]) {
					t.Fatalf("k %d: %v, want %v", k, at[r*k:(r+1)*k], order[:k])
				}
				for i, p := range order[:k] {
					if y.Data()[r*k+i] != row[p] {
						t.Fatal(y.Data()[r*k : (r+1)*k])
					}
				}
			}
		}
	}
}
