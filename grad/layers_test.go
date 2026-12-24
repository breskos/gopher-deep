package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestImageAndTextOperations(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 1))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	type vars = []*Var
	checkOp(t, "GroupNorm", func(tp *Tape, v vars) *Var { return tp.GroupNorm(v[0], v[1], v[2], 2) }, p(2, 4, 2, 3), p(4), p(4))
	checkOp(t, "GroupedConv2D", func(tp *Tape, v vars) *Var { return tp.GroupedConv2D(v[0], v[1], v[2], 2, 1, 2) }, p(2, 4, 5, 4), p(6, 2, 3, 3), p(6))
	checkOp(t, "depthwise", func(tp *Tape, v vars) *Var { return tp.GroupedConv2D(v[0], v[1], nil, 1, 1, 3) }, p(2, 3, 4, 4), p(3, 1, 3, 3))
	checkOp(t, "ConvTranspose2D", func(tp *Tape, v vars) *Var { return tp.ConvTranspose2D(v[0], v[1], v[2], 2, 1) }, p(2, 3, 3, 2), p(3, 2, 4, 4), p(2))
	checkOp(t, "Upsample2D", func(tp *Tape, v vars) *Var { return tp.Upsample2D(v[0], 2) }, p(2, 2, 2, 3))
	checkOp(t, "ReverseSteps", func(tp *Tape, v vars) *Var { return tp.ReverseSteps(v[0]) }, p(2, 3, 2))
	checkOp(t, "Rotary", func(tp *Tape, v vars) *Var { return tp.Rotary(v[0], 2, 3) }, p(2, 3, 8))
	ignore := []bool{true, false, false, true, true, true} // sample 1 sees nothing
	for _, causal := range []bool{false, true} {
		checkOp(t, "AttentionWith", func(tp *Tape, v vars) *Var {
			return tp.AttentionWith(v[0], v[1], v[2], AttentionConfig{Heads: 2, Causal: causal, Past: 1, Ignore: ignore})
		}, p(2, 2, 4), p(2, 3, 4), p(2, 3, 4))
	}
	checkOp(t, "AttentionWith, window", func(tp *Tape, v vars) *Var {
		return tp.AttentionWith(v[0], v[1], v[2], AttentionConfig{Heads: 2, Causal: true, Past: 1, Window: 2, Scale: 0.3, Ignore: ignore})
	}, p(2, 2, 4), p(2, 3, 4), p(2, 3, 4))
}

// Values of PyTorch 2.8: conv_transpose2d of a 2×2 image with a 3×3 filter of
// ones, stride 2.
func TestConvTransposeValues(t *testing.T) {
	x, w := tensorOf(1, 1, 2, 2), tensorOf(1, 1, 3, 3)
	copy(x.Data(), []float32{1, 2, 3, 4})
	for i := range w.Data() {
		w.Data()[i] = 1
	}
	tp := NewTape(NoGrad())
	y := tp.ConvTranspose2D(tp.Const(x), tp.Const(w), nil, 2, 0)
	want := []float32{1, 1, 3, 2, 2, 1, 1, 3, 2, 2, 4, 4, 10, 6, 6, 3, 3, 7, 4, 4, 3, 3, 7, 4, 4}
	if !slices.Equal(y.Data(), want) || !slices.Equal(y.Shape(), []int{1, 1, 5, 5}) {
		t.Errorf("%v %v", y.Shape(), y.Data())
	}
}

func TestIgnoredKeysDoNotMatter(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 1))
	q, k := param(t, rng, 1, 2, 4), param(t, rng, 1, 3, 4)
	run := func(opts ...Option) []float32 {
		tp := NewTape(append(opts, NoGrad())...)
		kv := tp.Const(k.Value)
		return slices.Clone(tp.AttentionWith(tp.Const(q.Value), kv, kv, AttentionConfig{Heads: 2, Ignore: []bool{false, true, false}}).Data())
	}
	var seen AttentionWeights
	a := run(WatchAttention(func(w AttentionWeights) { seen = w }))
	for i := range 4 {
		k.Value.Data()[4+i] = 1000
	}
	if b := run(); !slices.Equal(a, b) {
		t.Errorf("%v and %v", a, b)
	}
	if !slices.Equal(seen.Weights.Shape(), []int{1, 2, 2, 3}) {
		t.Fatalf("weights %v", seen.Weights)
	}
	for i := 0; i < seen.Weights.Len(); i += 3 {
		w := seen.Weights.Data()[i : i+3]
		if w[1] != 0 || math.Abs(float64(w[0]+w[2]-1)) > 1e-6 {
			t.Errorf("weights %v", w)
		}
	}
}

func TestLayerOperationErrors(t *testing.T) {
	x := tensorOf(1, 4, 4, 4)
	s := tensorOf(1, 2, 4)
	for name, f := range map[string]func(tp *Tape) *Var{
		"groups": func(tp *Tape) *Var { return tp.GroupNorm(tp.Const(x), tp.Const(tensorOf(4)), tp.Const(tensorOf(4)), 3) },
		"gain":   func(tp *Tape) *Var { return tp.GroupNorm(tp.Const(x), tp.Const(tensorOf(3)), tp.Const(tensorOf(4)), 2) },
		"filters": func(tp *Tape) *Var {
			return tp.GroupedConv2D(tp.Const(x), tp.Const(tensorOf(4, 4, 3, 3)), nil, 1, 1, 2)
		},
		"stride": func(tp *Tape) *Var {
			return tp.GroupedConv2D(tp.Const(x), tp.Const(tensorOf(4, 2, 3, 3)), nil, 0, 1, 2)
		},
		"channels":     func(tp *Tape) *Var { return tp.ConvTranspose2D(tp.Const(x), tp.Const(tensorOf(3, 4, 2, 2)), nil, 1, 0) },
		"nothing left": func(tp *Tape) *Var { return tp.ConvTranspose2D(tp.Const(x), tp.Const(tensorOf(4, 4, 1, 1)), nil, 1, 2) },
		"pad": func(tp *Tape) *Var {
			return tp.ConvTranspose2D(tp.Const(x), tp.Const(tensorOf(4, 4, 1, 1)), nil, 1, -1)
		},
		"upsample":     func(tp *Tape) *Var { return tp.Upsample2D(tp.Const(s), 2) },
		"reverse":      func(tp *Tape) *Var { return tp.ReverseSteps(tp.Const(x)) },
		"rotary":       func(tp *Tape) *Var { return tp.Rotary(tp.Const(s), 4, 0) },
		"rotary shape": func(tp *Tape) *Var { return tp.Rotary(tp.Const(x), 1, 0) },
		"ignore": func(tp *Tape) *Var {
			v := tp.Const(s)
			return tp.AttentionWith(v, v, v, AttentionConfig{Heads: 1, Ignore: []bool{true}})
		},
	} {
		tp := NewTape()
		if f(tp); !errors.Is(tp.Err(), ErrShape) && !errors.Is(tp.Err(), ErrValue) {
			t.Errorf("%s: %v", name, tp.Err())
		}
	}
}

func TestTrackAndFixedParams(t *testing.T) {
	x, _ := tensor.FromSlice([]float32{2, 3}, 1, 2)
	w, _ := tensor.FromSlice([]float32{5, 7}, 1, 2)
	p := NewParam("w", w)
	tape := NewTape(FixedParams())
	in := tape.Const(x)
	tape.Track(in)
	if err := tape.Backward(tape.Sum(tape.Mul(in, tape.Param(p)))); err != nil {
		t.Fatal(err)
	}
	if g := in.Grad(); len(g) != 2 || g[0] != 5 || g[1] != 7 || p.Grad != nil {
		t.Errorf("gradients %v and %v", g, p.Grad)
	}
	quiet := NewTape(NoGrad())
	in = quiet.Const(x)
	if quiet.Track(in); in.Grad() != nil {
		t.Error("a gradient without recording")
	}
	drop := NewTape(NoGrad(), ActiveDropout(nil))
	if drop.Training() {
		t.Error("ActiveDropout turns on training")
	}
	ones, _ := tensor.New(1, 1000)
	for i := range ones.Data() {
		ones.Data()[i] = 1
	}
	zeros := 0
	for _, v := range drop.Dropout(drop.Const(ones), 0.5).Data() {
		if v == 0 {
			zeros++
		}
	}
	if zeros < 400 || zeros > 600 {
		t.Errorf("%d of 1000 values dropped", zeros)
	}
}
