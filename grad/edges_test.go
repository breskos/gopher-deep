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

// TestBadInputs passes inputs that are nil, belong to another tape or do not fit,
// on the processor and on a device. Every operation must fail with an error.
func TestBadInputs(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 5))
	image, filters, matrix := param(t, rng, 1, 2, 4, 4), param(t, rng, 2, 2, 3, 3), param(t, rng, 3, 4)
	cases := map[string]func(tp *Tape, foreign *Var) *Var{
		"Normalize":        func(tp *Tape, _ *Var) *Var { return tp.Normalize(nil, []float32{1}, []float32{1}) },
		"GroupedConv2D":    func(tp *Tape, _ *Var) *Var { return tp.GroupedConv2D(nil, tp.Param(filters), nil, 1, 0, 2) },
		"ConvTranspose2D":  func(tp *Tape, _ *Var) *Var { return tp.ConvTranspose2D(nil, tp.Param(filters), nil, 1, 0) },
		"ConvTranspose2D2": func(tp *Tape, f *Var) *Var { return tp.ConvTranspose2D(f, tp.Param(filters), nil, 1, 0) },
		"ConvTranspose2D3": func(tp *Tape, _ *Var) *Var { return tp.ConvTranspose2D(tp.Param(image), tp.Param(matrix), nil, 1, 0) },
		"Conv2D":           func(tp *Tape, f *Var) *Var { return tp.Conv2D(f, tp.Param(filters), nil, 1, 0) },
		"Conv2D2":          func(tp *Tape, _ *Var) *Var { return tp.Conv2D(tp.Param(image), tp.Param(matrix), nil, 1, 0) },
		"Clamp":            func(tp *Tape, _ *Var) *Var { return tp.Clamp(nil, 0, 1) },
		"Clamp2":           func(tp *Tape, _ *Var) *Var { return tp.Clamp(tp.Param(matrix), 1, 0) },
		"ReverseSteps":     func(tp *Tape, _ *Var) *Var { return tp.ReverseSteps(nil) },
		"MaxLast":          func(tp *Tape, _ *Var) *Var { return tp.MaxLast(nil, 1) },
		"FFT":              func(tp *Tape, _ *Var) *Var { return tp.FFT(Complex{}).Re },
		"Linear":           func(tp *Tape, _ *Var) *Var { return tp.Linear(nil, tp.Param(matrix), nil) },
		"Linear2":          func(tp *Tape, f *Var) *Var { return tp.Linear(tp.Reshape(f, -1, 4), tp.Param(matrix), nil) },
		"Linear3":          func(tp *Tape, f *Var) *Var { return tp.Linear(f, tp.Param(matrix), nil) },
		"MatMul":           func(tp *Tape, _ *Var) *Var { return tp.MatMul(nil, tp.Param(matrix)) },
		"MatMul2":          func(tp *Tape, _ *Var) *Var { return tp.MatMul(tp.Param(matrix), tp.Param(matrix)) },
		"Add":              func(tp *Tape, _ *Var) *Var { return tp.Add(nil, tp.Param(matrix)) },
		"Add2":             func(tp *Tape, _ *Var) *Var { return tp.Add(tp.Param(matrix), tp.Param(image)) },
		"Transpose":        func(tp *Tape, _ *Var) *Var { return tp.Transpose(nil, 0, 1) },
		"Slice":            func(tp *Tape, _ *Var) *Var { return tp.Slice(nil, 0, 0, 1) },
		"Concat":           func(tp *Tape, _ *Var) *Var { return tp.Concat(5, tp.Param(matrix), tp.Param(matrix)) },
		"Concat2":          func(tp *Tape, _ *Var) *Var { return tp.Concat(0, tp.Param(matrix), tp.Param(image)) },
		"LayerNorm": func(tp *Tape, _ *Var) *Var {
			g := tp.Slice(tp.Param(matrix), 0, 0, 1)
			return tp.LayerNormWith(tp.Param(matrix), tp.Reshape(g, 4), tp.Reshape(g, 4), 0)
		},
		"Attention": func(tp *Tape, _ *Var) *Var {
			x := tp.Reshape(tp.Param(matrix), 1, 3, 4)
			return tp.AttentionWith(x, x, x, AttentionConfig{Heads: 1, Ignore: make([]bool, 2)})
		},
	}
	for name, op := range cases {
		for _, opts := range [][]Option{nil, {On(&device.Reference{})}} {
			other := NewTape(opts...)
			foreign := other.Tanh(other.Param(image))
			tp := NewTape(opts...)
			if y := op(tp, foreign); tp.Err() == nil || len(y.Data()) != 0 {
				t.Errorf("%s with %d options: no error", name, len(opts))
			}
		}
	}
}

// TestDeviceShapes checks operations on a device whose dimensions count from the
// end or that need more dimensions than the device can copy.
func TestDeviceShapes(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 6))
	x := param(t, rng, 2, 3, 4)
	many := param(t, rng, 2, 2, 2, 2, 2, 2, 2)
	loss := func(tp *Tape) *Var {
		a := tp.Transpose(tp.Param(x), 0, -1)
		b := tp.Slice(tp.Param(x), -1, 1, 3)
		c := tp.Permute(tp.Param(many), 6, 5, 4, 3, 2, 1, 0)
		return tp.Add(tp.Add(tp.Sum(tp.Mul(a, a)), tp.Sum(tp.Exp(b))), tp.Sum(tp.Mul(c, tp.Param(many))))
	}
	for _, p := range []*Param{x, many} {
		p.ZeroGrad()
	}
	tp := NewTape()
	if err := tp.Backward(loss(tp)); err != nil {
		t.Fatal(err)
	}
	compareDevice(t, "shapes", loss, []*Param{x, many})
}

// TestScalarPermute permutes a value without dimensions.
func TestScalarPermute(t *testing.T) {
	s, err := tensor.New()
	if err != nil {
		t.Fatal(err)
	}
	s.Data()[0] = 3
	for _, opts := range [][]Option{nil, {On(&device.Reference{})}} {
		tp := NewTape(opts...)
		if y := tp.Permute(tp.Const(s)); tp.Err() != nil || y.Item() != 3 {
			t.Errorf("%d options: %v %v", len(opts), y.Item(), tp.Err())
		}
	}
}

// TestDevicePredictions runs operations without gradients on a device.
func TestDevicePredictions(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 7))
	x, gain := param(t, rng, 3, 4), param(t, rng, 4)
	run := func(opts ...Option) []float32 {
		tp := NewTape(append(opts, NoGrad())...)
		y := tp.RMSNorm(tp.Param(x), tp.Param(gain), 1e-5)
		l := tp.CrossEntropy(y, []int{0, 1, 2})
		if err := tp.Err(); err != nil {
			t.Fatal(err)
		}
		return append(slices.Clone(y.Data()), l.Data()...)
	}
	want, got := run(), run(On(&device.Reference{}))
	for i := range want {
		if math.Abs(float64(want[i]-got[i])) > 1e-5 {
			t.Errorf("%v, want %v", got, want)
			break
		}
	}
}

func TestGradEdges(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 8))
	p := param(t, rng, 3)
	// Grad works on the processor only.
	tp := NewTape(On(&device.Reference{}))
	x := tp.Param(p)
	if g := tp.Grad(tp.Sum(x), x); tp.Err() == nil || len(g[0].Data()) != 0 {
		t.Error("Grad on a device: no error")
	}
	// A constant input of a step gets no gradient; Abs has none at zero.
	p.Value.Data()[0] = 0
	tp = NewTape()
	x = tp.Param(p)
	c := tp.Const(tensorOf(3))
	g := tp.Grad(tp.Sum(tp.Add(tp.Abs(x), tp.Mul(x, c))), x)
	if err := tp.Err(); err != nil {
		t.Fatal(err)
	}
	for i, v := range p.Value.Data() {
		want := float32(0)
		if v > 0 {
			want = 1
		} else if v < 0 {
			want = -1
		}
		if g[0].Data()[i] != want {
			t.Errorf("value %v: gradient %v, want %v", v, g[0].Data()[i], want)
		}
	}
}

// TestLongAttention compares attention in tiles on several workers with one
// worker: one long sample whose heads are divided, and a batch.
func TestLongAttention(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	for _, n := range []int{1, 2} {
		q, k := param(t, rng, n, 128, 4), param(t, rng, n, 128, 4)
		run := func(opts ...Option) []float32 {
			tp := NewTape(append(opts, NoGrad())...)
			y := tp.AttentionWith(tp.Param(q), tp.Param(k), tp.Param(k), AttentionConfig{Heads: 2, Causal: true})
			if err := tp.Err(); err != nil {
				t.Fatal(err)
			}
			return slices.Clone(y.Data())
		}
		want, got := run(), run(Workers(3))
		for i := range want {
			if math.Abs(float64(want[i]-got[i])) > 1e-5 {
				t.Errorf("%d samples, value %d: %v, want %v", n, i, got[i], want[i])
				break
			}
		}
	}
}

func TestLayerNormWorkers(t *testing.T) {
	rng := rand.New(rand.NewPCG(10, 10))
	x, gain, shift := param(t, rng, 2048, 64), param(t, rng, 64), param(t, rng, 64)
	run := func(opts ...Option) []float32 {
		tp := NewTape(append(opts, NoGrad())...)
		y := tp.LayerNorm(tp.Param(x), tp.Param(gain), tp.Param(shift))
		if err := tp.Err(); err != nil {
			t.Fatal(err)
		}
		return slices.Clone(y.Data())
	}
	want, got := run(), run(Workers(4))
	if !slices.Equal(want, got) {
		t.Error("the workers change the result")
	}
}

func TestSplitWrongResult(t *testing.T) {
	x := param(t, rand.New(rand.NewPCG(11, 11)), 4, 3)
	tp := NewTape()
	if tp.Split(2, tp.Param(x), func(t *Tape, x *Var) *Var { return t.Slice(x, 0, 0, 1) }); tp.Err() == nil {
		t.Error("one result for two samples: no error")
	}
}

// TestDeviceFailsLater lets the device fail at every place of two passes with
// operations that TestDeviceErrors leaves out.
func TestDeviceFailsLater(t *testing.T) {
	rng := rand.New(rand.NewPCG(12, 12))
	x, gain, volume := param(t, rng, 2, 3, 4), param(t, rng, 4), param(t, rng, 1, 1, 2, 2, 2)
	pass := func(tp *Tape) error {
		tp.Reset()
		y := tp.RMSNorm(tp.Param(x), tp.Param(gain), 1e-5)
		y = tp.Mul(y, tp.Expand(tp.Param(gain), 2, 3, 4))
		v := tp.Upsample3D(tp.Param(volume), 2)
		return tp.Backward(tp.Add(tp.Sum(tp.Mul(y, y)), tp.Sum(v)))
	}
	calls := 0
	for ; calls < 500; calls++ {
		tp := NewTape(On(&broken{left: calls}))
		err := pass(tp)
		if err == nil {
			err = pass(tp)
		}
		if err == nil {
			break
		}
		if !errors.Is(err, errBroken) {
			t.Fatalf("after %d calls: %v", calls, err)
		}
	}
	if calls == 500 {
		t.Error("the passes never succeed")
	}
}
