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

func param(t *testing.T, rng *rand.Rand, shape ...int) *Param {
	t.Helper()
	x, err := tensor.New(shape...)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(rng.NormFloat64())
	}
	return NewParam("p", x)
}

// checkOp compares the gradients of an operation with numerical derivatives.
// The kernels are checked precisely in float64; this test finds mistakes in
// how the tape uses them, so the float32 tolerance is enough.
func checkOp(t *testing.T, name string, op func(tp *Tape, v []*Var) *Var, params ...*Param) {
	t.Helper()
	rng := rand.New(rand.NewPCG(9, 9))
	var weights *Param
	loss := func(tp *Tape) *Var {
		vars := make([]*Var, len(params))
		for i, p := range params {
			vars[i] = tp.Param(p)
		}
		y := op(tp, vars)
		if tp.Err() != nil {
			return y
		}
		if weights == nil {
			weights = param(t, rng, y.Shape()...)
		}
		return tp.Sum(tp.Mul(y, tp.Const(weights.Value)))
	}
	for _, p := range params {
		p.ZeroGrad()
	}
	tp := NewTape()
	if err := tp.Backward(loss(tp)); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	compareDevice(t, name, loss, params)
	value := func() float64 { return loss(NewTape(NoGrad())).Item() }
	const step = 1e-2
	for k, p := range params {
		x, g := p.Value.Data(), p.Grad.Data()
		for i, v := range x {
			x[i] = v + step
			up := value()
			x[i] = v - step
			down := value()
			x[i] = v
			num := (up - down) / (2 * step)
			if err := math.Abs(num-float64(g[i])) / max(1, math.Abs(num)); !(err < 5e-3) {
				t.Errorf("%s: input %d, value %d: gradient %g, numerically %g", name, k, i, g[i], num)
				return
			}
		}
	}
}

func TestOperations(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	pos := func(shape ...int) *Param {
		q := p(shape...)
		for i, v := range q.Value.Data() {
			q.Value.Data()[i] = 1 + v*v
		}
		return q
	}
	type vars = []*Var
	checkOp(t, "Add", func(tp *Tape, v vars) *Var { return tp.Add(v[0], v[1]) }, p(2, 3), p(3))
	checkOp(t, "Sub", func(tp *Tape, v vars) *Var { return tp.Sub(v[0], v[1]) }, p(2, 3), p(1))
	checkOp(t, "Mul", func(tp *Tape, v vars) *Var { return tp.Mul(v[0], v[1]) }, p(2, 3), p(2, 3))
	checkOp(t, "Div", func(tp *Tape, v vars) *Var { return tp.Div(v[0], v[1]) }, p(2, 3), pos(3))
	checkOp(t, "Scale", func(tp *Tape, v vars) *Var { return tp.Scale(v[0], -3) }, p(4))
	checkOp(t, "MatMul", func(tp *Tape, v vars) *Var { return tp.MatMul(v[0], v[1]) }, p(2, 3), p(3, 4))
	checkOp(t, "MatMul, one matrix for all", func(tp *Tape, v vars) *Var { return tp.MatMul(v[0], v[1]) }, p(2, 2, 3), p(3, 2))
	checkOp(t, "MatMul, pairwise", func(tp *Tape, v vars) *Var { return tp.MatMul(v[0], v[1]) }, p(2, 2, 3), p(2, 3, 2))
	checkOp(t, "Linear", func(tp *Tape, v vars) *Var { return tp.Linear(v[0], v[1], v[2]) }, p(2, 3, 4), p(5, 4), p(5))
	checkOp(t, "Linear without bias", func(tp *Tape, v vars) *Var { return tp.Linear(v[0], v[1], nil) }, p(4), p(5, 4))
	checkOp(t, "Sigmoid", func(tp *Tape, v vars) *Var { return tp.Sigmoid(v[0]) }, p(6))
	checkOp(t, "Tanh", func(tp *Tape, v vars) *Var { return tp.Tanh(v[0]) }, p(6))
	checkOp(t, "Exp", func(tp *Tape, v vars) *Var { return tp.Exp(v[0]) }, p(6))
	checkOp(t, "Log", func(tp *Tape, v vars) *Var { return tp.Log(v[0]) }, pos(6))
	checkOp(t, "Sqrt", func(tp *Tape, v vars) *Var { return tp.Sqrt(v[0]) }, pos(6))
	checkOp(t, "ReLU", func(tp *Tape, v vars) *Var { return tp.ReLU(tp.Sub(v[0], v[1])) }, pos(6), p(1))
	checkOp(t, "Reshape", func(tp *Tape, v vars) *Var { return tp.Tanh(tp.Reshape(v[0], 3, -1)) }, p(2, 6))
	checkOp(t, "Mean", func(tp *Tape, v vars) *Var { return tp.Mean(tp.Mul(v[0], v[0])) }, p(2, 3))
	checkOp(t, "Softmax", func(tp *Tape, v vars) *Var { return tp.Softmax(v[0]) }, p(2, 3))
	checkOp(t, "LogSoftmax", func(tp *Tape, v vars) *Var { return tp.LogSoftmax(v[0]) }, p(2, 3))
	checkOp(t, "CrossEntropy", func(tp *Tape, v vars) *Var { return tp.CrossEntropy(v[0], []int{2, -1, 0}) }, p(3, 4))
	checkOp(t, "MSE", func(tp *Tape, v vars) *Var { return tp.MSE(v[0], v[1]) }, p(2, 3), p(2, 3))
	checkOp(t, "Conv2D", func(tp *Tape, v vars) *Var { return tp.Conv2D(v[0], v[1], v[2], 1, 1) }, p(2, 2, 4, 5), p(3, 2, 3, 3), p(3))
	checkOp(t, "Conv2D without bias", func(tp *Tape, v vars) *Var { return tp.Conv2D(v[0], v[1], nil, 2, 0) }, p(2, 1, 5, 5), p(2, 1, 3, 3))
	checkOp(t, "Normalize", func(tp *Tape, v vars) *Var { return tp.Normalize(v[0], []float32{1, -2}, []float32{2, 0.5}) }, p(2, 2, 3))
	checkOp(t, "AvgPool2D", func(tp *Tape, v vars) *Var { return tp.AvgPool2D(v[0], 2, 2, 0) }, p(2, 1, 4, 5))
	checkOp(t, "AvgPool2D with border", func(tp *Tape, v vars) *Var { return tp.AvgPool2D(v[0], 3, 2, 1) }, p(2, 1, 4, 5))
	checkOp(t, "MeanLast", func(tp *Tape, v vars) *Var { return tp.MeanLast(v[0], 2) }, p(2, 2, 2, 3))
	mean, variance := pos(2), pos(2)
	checkOp(t, "BatchNorm", func(tp *Tape, v vars) *Var { return tp.BatchNorm(v[0], v[1], v[2], mean, variance, 0.1) }, p(3, 2, 2), p(2), p(2))
	checkOp(t, "Embedding", func(tp *Tape, v vars) *Var {
		x := tensorOf(2, 2)
		copy(x.Data(), []float32{2, 0, 2, 1})
		return tp.Embedding(v[0], tp.Const(x))
	}, p(3, 4))
	checkOp(t, "GRU", func(tp *Tape, v vars) *Var { return tp.GRU(v[0], v[1], v[2], v[3], v[4]) }, p(9, 3, 2), p(6, 2), p(6, 2), p(6), p(6))
	checkOp(t, "LSTM", func(tp *Tape, v vars) *Var { return tp.LSTM(v[0], v[1], v[2], v[3], v[4]) }, p(9, 3, 2), p(8, 2), p(8, 2), p(8), p(8))
	for _, causal := range []bool{false, true} {
		checkOp(t, "Attention", func(tp *Tape, v vars) *Var { return tp.Attention(v[0], v[1], v[2], 2, causal) }, p(3, 4, 6), p(3, 5, 6), p(3, 5, 6))
	}
	checkOp(t, "LayerNorm", func(tp *Tape, v vars) *Var { return tp.LayerNorm(v[0], v[1], v[2]) }, p(2, 3, 5), p(5), p(5))
	checkOp(t, "GELU", func(tp *Tape, v vars) *Var { return tp.GELU(v[0]) }, p(6))
	checkOp(t, "Windows", func(tp *Tape, v vars) *Var { return tp.Windows(v[0], 3, 2, 1, 4) }, p(2, 5, 2))
	checkOp(t, "SpacedWindows", func(tp *Tape, v vars) *Var { return tp.SpacedWindows(v[0], 3, 2, 2, 3, 1) }, p(2, 6, 2))
	checkOp(t, "Step", func(tp *Tape, v vars) *Var { return tp.Add(tp.Step(v[0], -1), tp.Step(v[0], 1)) }, p(2, 4, 3))
	checkOp(t, "MeanSteps", func(tp *Tape, v vars) *Var { return tp.MeanSteps(v[0]) }, p(2, 4, 3))
	checkOp(t, "value used twice", func(tp *Tape, v vars) *Var { return tp.Mul(tp.Tanh(v[0]), v[0]) }, p(5))
}

func tensorOf(shape ...int) *tensor.Tensor {
	x, err := tensor.New(shape...)
	if err != nil {
		panic(err)
	}
	return x
}

// Overlapping windows with a border, as in the first layers of ResNet-18.
func TestMaxPoolOverlap(t *testing.T) {
	x := tensorOf(1, 4, 4)
	copy(x.Data(), []float32{
		-9, -8, -7, -6,
		-5, -4, -3, -2,
		-1, -9, -8, -7,
		-6, -5, -4, -3,
	})
	p := NewParam("x", x)
	tp := NewTape()
	y := tp.MaxPool2D(tp.Param(p), 3, 2, 1)
	if err := tp.Backward(tp.Sum(y)); err != nil {
		t.Fatal(err)
	}
	// The border must not win, although all values are negative.
	if !slices.Equal(y.Shape(), []int{1, 2, 2}) || !slices.Equal(y.Data(), []float32{-4, -2, -1, -2}) {
		t.Errorf("%v %v", y.Shape(), y.Data())
	}
	if !slices.Equal(p.Grad.Data(), []float32{0, 0, 0, 0, 0, 1, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0}) {
		t.Errorf("gradient %v", p.Grad.Data())
	}
}

func TestMaxPool2D(t *testing.T) {
	x := tensorOf(1, 1, 2, 5)
	copy(x.Data(), []float32{1, 5, 2, 0, 9, 3, 4, 7, 6, 9})
	p := NewParam("x", x)
	tp := NewTape()
	y := tp.MaxPool2D(tp.Param(p), 2, 2, 0)
	if err := tp.Backward(tp.Sum(y)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Data(), []float32{5, 7}) || !slices.Equal(p.Grad.Data(), []float32{0, 1, 0, 0, 0, 0, 0, 1, 0, 0}) {
		t.Errorf("%v %v", y.Data(), p.Grad.Data())
	}
}

func TestMaxSteps(t *testing.T) {
	x := tensorOf(1, 3, 2)
	copy(x.Data(), []float32{1, 9, 5, 2, 5, 3})
	p := NewParam("x", x)
	tp := NewTape()
	y := tp.MaxSteps(tp.Param(p))
	if err := tp.Backward(tp.Sum(y)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Data(), []float32{5, 9}) || !slices.Equal(p.Grad.Data(), []float32{0, 1, 1, 0, 0, 0}) {
		t.Errorf("%v %v", y.Data(), p.Grad.Data())
	}
}

func TestBatchNormTraining(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 8))
	x, gain, shift := param(t, rng, 8, 2, 3), NewParam("g", tensorOf(2)), NewParam("s", tensorOf(2))
	gain.Value.Data()[0], gain.Value.Data()[1] = 1, 1
	mean, variance := NewParam("m", tensorOf(2)), NewParam("v", tensorOf(2))
	run := func(x *Param) []float32 {
		tp := NewTape(Training(rng))
		y := tp.BatchNorm(tp.Param(x), tp.Param(gain), tp.Param(shift), mean, variance, 0.5)
		if err := tp.Backward(tp.Mean(tp.Mul(y, y))); err != nil {
			t.Fatal(err)
		}
		return y.Data()
	}
	var sum, squares float64
	for _, v := range run(x) {
		sum += float64(v)
		squares += float64(v) * float64(v)
	}
	if math.Abs(sum) > 1e-4 || math.Abs(squares/48-1) > 1e-3 {
		t.Errorf("mean %g, variance %g", sum/48, squares/48)
	}
	before := slices.Clone(variance.Value.Data())
	if before[0] == 0 {
		t.Error("the running variance was not updated")
	}
	x.Value.Data()[0] = float32(math.NaN())
	run(x)
	if !slices.Equal(before, variance.Value.Data()) {
		t.Errorf("a NaN changed the running variance: %v", variance.Value.Data())
	}
	run(param(t, rng, 1, 2)) // a single value per channel has no variance
	if !slices.Equal(before, variance.Value.Data()) {
		t.Errorf("a single value changed the running variance: %v", variance.Value.Data())
	}
}

func TestErrors(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	a, b := param(t, rng, 4, 3), param(t, rng, 5, 2)
	other := NewTape()
	foreign := other.Param(a)
	cases := []struct {
		name string
		want error
		op   func(tp *Tape, a, b *Var) *Var
	}{
		{"Add", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.Add(a, b) }},
		{"MatMul", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.MatMul(a, b) }},
		{"Linear", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.Linear(a, b, nil) }},
		{"Linear", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.Linear(a, a, b) }},
		{"Linear", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.Linear(tp.Reshape(a, 4, 3), tp.Reshape(a, 4, 3), b) }},
		{"Reshape", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.Reshape(a, 5, -1) }},
		{"Reshape", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.Reshape(a, -1, -1) }},
		{"Reshape", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.Reshape(a, math.MaxInt, 2) }},
		{"Reshape", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.Reshape(a, 6) }},
		{"Dropout", ErrValue, func(tp *Tape, a, _ *Var) *Var { return tp.Dropout(a, 1) }},
		{"Softmax", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.Softmax(tp.Sum(a)) }},
		{"CrossEntropy", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.CrossEntropy(a, []int{1}) }},
		{"CrossEntropy", ErrValue, func(tp *Tape, a, _ *Var) *Var { return tp.CrossEntropy(a, []int{0, 1, 2, 3}) }},
		{"MSE", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.MSE(a, b) }},
		{"Conv2D", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.Conv2D(a, b, nil, 1, 0) }},
		{"Conv2D", ErrValue, func(tp *Tape, a, b *Var) *Var { return tp.Conv2D(a, b, nil, 0, 0) }},
		{"Conv2D", ErrShape, func(tp *Tape, a, b *Var) *Var {
			return tp.Conv2D(tp.Reshape(a, 1, 1, 4, 3), tp.Reshape(b, 10, 1, 1, 1), a, 1, 0)
		}},
		{"Normalize", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.Normalize(a, []float32{1}, []float32{1}) }},
		{"MaxPool2D", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.MaxPool2D(a, 2, 2, 0) }},
		{"MaxPool2D", ErrValue, func(tp *Tape, a, _ *Var) *Var { return tp.MaxPool2D(tp.Reshape(a, 1, 4, 3), 3, 2, 2) }},
		{"AvgPool2D", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.AvgPool2D(tp.Reshape(a, 1, 4, 3), 4, 4, 0) }},
		{"MeanLast", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.MeanLast(a, 2) }},
		{"BatchNorm", ErrShape, func(tp *Tape, a, b *Var) *Var {
			return tp.BatchNorm(a, b, b, NewParam("", tensorOf(2)), NewParam("", tensorOf(2)), 0.1)
		}},
		{"Embedding", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.Embedding(tp.Reshape(a, 12), b) }},
		{"Embedding", ErrValue, func(tp *Tape, a, b *Var) *Var { return tp.Embedding(a, b) }},
		{"GRU", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.GRU(a, a, a, b, b) }},
		{"LSTM", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.LSTM(a, a, a, b, b) }},
		{"Windows", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.Windows(a, 1, 1, 0, 0) }},
		{"Windows", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.SpacedWindows(tp.Reshape(a, 1, 4, 3), 3, 2, 1, 0, 0) }},
		{"Windows", ErrValue, func(tp *Tape, a, _ *Var) *Var { return tp.SpacedWindows(a, 1, 0, 1, 0, 0) }},
		{"Windows", ErrValue, func(tp *Tape, a, _ *Var) *Var { return tp.Windows(a, 0, 1, 0, 0) }},
		{"Attention", ErrShape, func(tp *Tape, a, b *Var) *Var { return tp.Attention(a, a, b, 1, false) }},
		{"Attention", ErrValue, func(tp *Tape, a, _ *Var) *Var { a = tp.Reshape(a, 1, 4, 3); return tp.Attention(a, a, a, 2, false) }},
		{"LayerNorm", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.LayerNorm(a, a, a) }},
		{"Step", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.Step(tp.Reshape(a, 1, 4, 3), 4) }},
		{"MeanSteps", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.MeanSteps(a) }},
		{"MaxSteps", ErrShape, func(tp *Tape, a, _ *Var) *Var { return tp.MaxSteps(a) }},
		{"Const", ErrValue, func(tp *Tape, _, _ *Var) *Var { return tp.Const(nil) }},
		{"Param", ErrValue, func(tp *Tape, _, _ *Var) *Var { return tp.Param(nil) }},
		{"Add", ErrVar, func(tp *Tape, a, _ *Var) *Var { return tp.Add(a, nil) }},
		{"Mul", ErrVar, func(tp *Tape, a, _ *Var) *Var { return tp.Mul(a, foreign) }},
	}
	for _, c := range cases {
		tp := NewTape()
		bad := c.op(tp, tp.Param(a), tp.Param(b))
		if len(bad.Data()) != 0 || !math.IsNaN(bad.Item()) || bad.Dim(0) != 0 {
			t.Errorf("%s: a failed operation must not return values", c.name)
		}
		// Everything after the error must be harmless and keep it.
		y := tp.Reshape(tp.Scale(tp.Linear(tp.MatMul(bad, tp.Param(b)), bad, nil), 2), 3)
		y = tp.Dropout(tp.Softmax(tp.Tanh(tp.Add(y, tp.Param(nil)))), 0.5)
		l := tp.Add(tp.Add(tp.CrossEntropy(y, nil), tp.MSE(y, y)), tp.Add(tp.Mean(y), tp.Sum(tp.Const(nil))))
		tp.MaxPool2D(tp.AvgPool2D(tp.MeanLast(tp.Conv2D(y, y, y, 1, 0), 1), 1, 1, 0), 1, 1, 0)
		tp.BatchNorm(y, y, y, nil, nil, 0.1)
		y = tp.Windows(tp.GRU(tp.Embedding(y, y), y, y, y, y), 1, 1, 0, 0)
		y = tp.LayerNorm(tp.Attention(y, y, y, 1, false), y, y)
		tp.MaxSteps(tp.MeanSteps(tp.Step(y, 0)))
		err := tp.Backward(l)
		if !errors.Is(err, c.want) || !strings.HasPrefix(err.Error(), "grad: "+c.name+": ") {
			t.Errorf("%s: got %v, want %v", c.name, err, c.want)
		}
		tp.Reset()
		if tp.Err() != nil {
			t.Errorf("%s: Reset must clear the error", c.name)
		}
	}
	tp := NewTape()
	tp.MatMul(tp.Param(a), tp.Param(b))
	if got, want := tp.Err().Error(), "grad: MatMul: shape mismatch: [4 3] and [5 2]"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestBackwardErrors(t *testing.T) {
	p := param(t, rand.New(rand.NewPCG(1, 3)), 3)
	tp := NewTape()
	if err := tp.Backward(tp.Param(p)); !errors.Is(err, ErrShape) {
		t.Errorf("loss with three values: %v", err)
	}
	if err := tp.Backward(tp.Sum(tp.Const(p.Value))); err != nil {
		t.Errorf("loss without parameters: %v", err)
	}
	tp = NewTape(NoGrad())
	if err := tp.Backward(tp.Sum(tp.Param(p))); !errors.Is(err, ErrNoGrad) {
		t.Errorf("NoGrad: %v", err)
	}
}

func TestResetReusesMemory(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 4))
	w, b, x := param(t, rng, 8, 16), param(t, rng, 8), param(t, rng, 4, 16)
	tp := NewTape(NoGrad())
	pass := func() []float32 {
		tp.Reset()
		return tp.Tanh(tp.Linear(tp.Const(x.Value), tp.Param(w), tp.Param(b))).Data()
	}
	first := slices.Clone(pass())
	if n := testing.AllocsPerRun(20, func() { pass() }); n != 0 {
		t.Errorf("a repeated pass allocates %v times", n)
	}
	if !slices.Equal(first, pass()) {
		t.Error("a repeated pass gives another result")
	}
	old := tp.Param(w)
	tp.Reset()
	tp.Tanh(old)
	if !errors.Is(tp.Err(), ErrVar) {
		t.Errorf("Var from before Reset: %v", tp.Err())
	}
}

func TestGradientsAccumulate(t *testing.T) {
	p := param(t, rand.New(rand.NewPCG(1, 5)), 3)
	p.ZeroGrad() // harmless without a gradient
	tp := NewTape()
	for range 2 {
		tp.Reset()
		if err := tp.Backward(tp.Sum(tp.Param(p))); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(p.Grad.Data(), []float32{2, 2, 2}) {
		t.Errorf("two passes: %v", p.Grad.Data())
	}
	p.ZeroGrad()
	if !slices.Equal(p.Grad.Data(), []float32{0, 0, 0}) {
		t.Errorf("after ZeroGrad: %v", p.Grad.Data())
	}
	buffer := param(t, rand.New(rand.NewPCG(1, 6)), 3)
	buffer.Buffer = true
	tp.Reset()
	if v := tp.Param(buffer); v.Grad() != nil || !slices.Equal(v.Shape(), []int{3}) || v.Dims() != 1 {
		t.Error("a buffer must not get a gradient")
	}
}

func TestDropout(t *testing.T) {
	x, _ := tensor.New(10000)
	for i := range x.Data() {
		x.Data()[i] = 1
	}
	p := NewParam("x", x)
	tp := NewTape(Training(rand.New(rand.NewPCG(1, 7))))
	if !tp.Training() {
		t.Error("Training must report true")
	}
	y := tp.Dropout(tp.Param(p), 0.25)
	mean := tp.Mean(y)
	if err := tp.Backward(mean); err != nil {
		t.Fatal(err)
	}
	zeros := 0
	for i, v := range y.Data() {
		if v == 0 {
			zeros++
		}
		if (v == 0) != (p.Grad.Data()[i] == 0) {
			t.Fatal("dropped values must not get a gradient")
		}
	}
	if zeros < 2300 || zeros > 2700 || math.Abs(mean.Item()-1) > 0.05 {
		t.Errorf("%d of 10000 dropped, mean %g", zeros, mean.Item())
	}
	tp = NewTape()
	v := tp.Param(p)
	if tp.Dropout(v, 0.25) != v {
		t.Error("without training Dropout must return its input")
	}
}
