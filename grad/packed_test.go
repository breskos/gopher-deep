package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/tensor"
)

// packed returns random weights [out, in].
func packed(t *testing.T, rng *rand.Rand, out, in, bits int) *PackedWeights {
	t.Helper()
	w, err := NewPackedWeights(out, in, bits, 10)
	if err != nil {
		t.Fatal(err)
	}
	for o := range out {
		w.SetRow(o, param(t, rng, in).Value.Data())
	}
	return w
}

func TestLanguageOperations(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 1))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	type vars = []*Var
	checkOp(t, "RMSNorm", func(tp *Tape, v vars) *Var { return tp.RMSNorm(v[0], v[1], 1e-5) }, p(2, 3, 5), p(5))
	checkOp(t, "RotaryWith", func(tp *Tape, v vars) *Var { return tp.RotaryWith(v[0], NewAngles(2, 4, RotarySpeeds(4, 500))) }, p(2, 3, 8))
	for _, heads := range []int{1, 2} {
		checkOp(t, "shared keys", func(tp *Tape, v vars) *Var {
			return tp.AttentionWith(v[0], v[1], v[2], AttentionConfig{Heads: 4, KeyHeads: heads, Causal: true})
		}, p(2, 3, 8), p(2, 3, 2*heads), p(2, 3, 2*heads))
	}

	// Packed weights are the same as unpacked ones, also for the gradients. Inputs are
	// rounded, so numerical gradients would be too inexact.
	for _, bits := range []int{4, 8} {
		w, x, b := packed(t, rng, 70, 40, bits), p(2, 3, 40), p(70)
		exact, err := tensor.New(70, 40)
		if err != nil {
			t.Fatal(err)
		}
		for o := range 70 {
			w.Row(exact.Data()[40*o:][:40], o)
		}
		var results [2][]float32
		for i := range results {
			x.ZeroGrad()
			b.ZeroGrad()
			tp := NewTape()
			var y *Var
			if i == 0 {
				y = tp.Linear(tp.Param(x), tp.Const(exact), tp.Param(b))
			} else {
				y = tp.LinearPacked(tp.Param(x), w, tp.Param(b))
			}
			if !slices.Equal(y.Shape(), []int{2, 3, 70}) {
				t.Fatalf("shape %v", y.Shape())
			}
			results[i] = slices.Clone(y.Data())
			if err := tp.Backward(tp.Sum(tp.Scale(y, 0.5))); err != nil {
				t.Fatal(err)
			}
			results[i] = append(append(results[i], x.Grad.Data()...), b.Grad.Data()...)
		}
		for i, v := range results[0] {
			if math.Abs(float64(v-results[1][i])) > 0.2 {
				t.Fatalf("%d bits: value %d is %v, want %v", bits, i, results[1][i], v)
			}
		}
		tp := NewTape()
		rows := tp.EmbeddingPacked(w, tp.Const(tensorOf(1, 2)))
		if tp.Err() != nil || !slices.Equal(rows.Shape(), []int{1, 2, 40}) {
			t.Fatalf("%v %v", rows.Shape(), tp.Err())
		}
	}
}

// TestAttentionCached reads a sequence in pieces of any size.
func TestAttentionCached(t *testing.T) {
	rng := rand.New(rand.NewPCG(12, 1))
	const steps = 9
	q, k, v := param(t, rng, 1, steps, 24), param(t, rng, 1, steps, 12), param(t, rng, 1, steps, 12)
	cfg := AttentionConfig{Heads: 4, KeyHeads: 2, Causal: true}
	tp := NewTape(NoGrad())
	want := slices.Clone(tp.AttentionWith(tp.Const(q.Value), tp.Const(k.Value), tp.Const(v.Value), cfg).Data())
	for _, workers := range []int{1, 3} {
		tp := NewTape(NoGrad(), Workers(workers))
		var cache KeyCache
		read := func(from, to int) {
			t.Helper()
			part := func(p *Param) *Var { return tp.Slice(tp.Const(p.Value), 1, from, to) }
			y := tp.AttentionCached(part(q), part(k), part(v), &cache, cfg).Data()
			if tp.Err() != nil {
				t.Fatal(tp.Err())
			}
			for i, v := range y {
				if math.Abs(float64(v-want[from*24+i])) > 1e-5 {
					t.Fatalf("steps %d to %d: value %d is %v, want %v", from, to, i, v, want[from*24+i])
				}
			}
		}
		read(0, 4)
		read(4, 5)
		read(5, steps)
		cache.Cut(3) // go back and read the rest again
		read(3, 7)
		if cache.Len() != 7 || cache.Bytes() < 7*24*4 {
			t.Errorf("%d steps in %d bytes", cache.Len(), cache.Bytes())
		}
	}
}

func TestLanguageMistakes(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 1))
	w := packed(t, rng, 5, 8, 4)
	x, s := tensorOf(2, 8), tensorOf(1, 2, 8)
	var cache KeyCache
	for name, f := range map[string]func(tp *Tape) *Var{
		"no weights":   func(tp *Tape) *Var { return tp.LinearPacked(tp.Const(x), nil, nil) },
		"other inputs": func(tp *Tape) *Var { return tp.LinearPacked(tp.Const(tensorOf(2, 7)), w, nil) },
		"other bias":   func(tp *Tape) *Var { return tp.LinearPacked(tp.Const(x), w, tp.Const(tensorOf(4))) },
		"nil bias":     func(tp *Tape) *Var { return tp.LinearPacked(nil, w, nil) },
		"no table":     func(tp *Tape) *Var { return tp.EmbeddingPacked(nil, tp.Const(tensorOf(2))) },
		"nil rows":     func(tp *Tape) *Var { return tp.EmbeddingPacked(w, nil) },
		"no such row":  func(tp *Tape) *Var { return tp.EmbeddingPacked(w, tp.Scale(tp.Const(ones(2)), 5)) },
		"gain":         func(tp *Tape) *Var { return tp.RMSNorm(tp.Const(x), tp.Const(tensorOf(7)), 1) },
		"epsilon":      func(tp *Tape) *Var { return tp.RMSNorm(tp.Const(x), tp.Const(tensorOf(8)), 0) },
		"nil norm":     func(tp *Tape) *Var { return tp.RMSNorm(nil, nil, 1) },
		"no angles":    func(tp *Tape) *Var { return tp.RotaryWith(tp.Const(s), nil) },
		"few angles":   func(tp *Tape) *Var { return tp.RotaryWith(tp.Const(s), NewAngles(0, 1, RotarySpeeds(4, 10))) },
		"nil rotary":   func(tp *Tape) *Var { return tp.RotaryWith(nil, nil) },
		"heads": func(tp *Tape) *Var {
			return tp.AttentionWith(tp.Const(s), tp.Const(s), tp.Const(s), AttentionConfig{Heads: 4, KeyHeads: 3})
		},
		"no cache": func(tp *Tape) *Var {
			return tp.AttentionCached(tp.Const(s), tp.Const(s), tp.Const(s), nil, AttentionConfig{Heads: 2})
		},
		"nil cached": func(tp *Tape) *Var { return tp.AttentionCached(nil, nil, nil, &cache, AttentionConfig{Heads: 2}) },
		"cached gradients": func(tp *Tape) *Var {
			v := tp.Param(param(t, rng, 1, 2, 8))
			return tp.AttentionCached(v, v, v, &cache, AttentionConfig{Heads: 2})
		},
	} {
		for _, opts := range [][]Option{nil, {On(&reference)}} {
			tp := NewTape(opts...)
			if f(tp); tp.Err() == nil {
				t.Errorf("%s: no error", name)
			}
		}
	}
	for _, c := range []struct {
		out, in, bits int
		top           float32
	}{{0, 1, 4, 1}, {1, 0, 4, 1}, {1, 1, 5, 1}, {1, 1, 4, -1}, {1, 1, 4, float32(math.NaN())}} {
		if _, err := NewPackedWeights(c.out, c.in, c.bits, c.top); !errors.Is(err, ErrValue) {
			t.Errorf("%+v: %v", c, err)
		}
	}
}

var reference device.Reference

func ones(n int) *tensor.Tensor {
	x := tensorOf(n)
	for i := range x.Data() {
		x.Data()[i] = 1
	}
	return x
}

// A window lets every query see only the last keys; the cache gives the same.
func TestAttentionWindow(t *testing.T) {
	rng := rand.New(rand.NewPCG(12, 2))
	const steps, size, heads, window = 9, 8, 2, 3
	q, k, v := param(t, rng, 1, steps, size), param(t, rng, 1, steps, size), param(t, rng, 1, steps, size)
	cfg := AttentionConfig{Heads: heads, Causal: true, Window: window, Scale: 0.7}
	tp := NewTape(NoGrad())
	got := tp.AttentionWith(tp.Const(q.Value), tp.Const(k.Value), tp.Const(v.Value), cfg).Data()
	d := size / heads
	for i := range steps {
		for h := range heads {
			at := func(x *Param, s int) []float32 { return x.Value.Data()[s*size+h*d : s*size+h*d+d] }
			var weights []float64
			sum := 0.0
			for j := max(0, i-window+1); j <= i; j++ {
				w := 0.0
				for c, a := range at(q, i) {
					w += float64(a) * float64(at(k, j)[c])
				}
				weights = append(weights, math.Exp(0.7*w))
				sum += weights[len(weights)-1]
			}
			for c := range d {
				want := 0.0
				for n, w := range weights {
					want += w / sum * float64(at(v, max(0, i-window+1)+n)[c])
				}
				if g := got[i*size+h*d+c]; math.Abs(float64(g)-want) > 1e-5 {
					t.Fatalf("step %d, head %d: %v, want %v", i, h, g, want)
				}
			}
		}
	}
	var cache KeyCache
	tp = NewTape(NoGrad())
	for _, r := range [][2]int{{0, 4}, {4, 5}, {5, steps}} {
		part := func(p *Param) *Var { return tp.Slice(tp.Const(p.Value), 1, r[0], r[1]) }
		y := tp.AttentionCached(part(q), part(k), part(v), &cache, cfg).Data()
		for i, v := range y {
			if math.Abs(float64(v-got[r[0]*size+i])) > 1e-5 {
				t.Fatalf("cache, steps %d to %d: value %d is %v, want %v", r[0], r[1], i, v, got[r[0]*size+i])
			}
		}
	}
	for _, bad := range []AttentionConfig{{Heads: 2, Window: 2}, {Heads: 2, Causal: true, Window: -1}, {Heads: 2, Scale: math.NaN()}} {
		tp := NewTape(NoGrad())
		if tp.AttentionWith(tp.Const(q.Value), tp.Const(k.Value), tp.Const(v.Value), bad); !errors.Is(tp.Err(), ErrValue) {
			t.Errorf("%+v: %v", bad, tp.Err())
		}
	}
}
