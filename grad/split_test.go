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

// splitNet is a small network with batch normalization and, if wanted, dropout.
type splitNet struct {
	w, b, gain, shift, mean, variance, v *Param
	rate                                 float64
}

func newSplitNet(t *testing.T, rate float64) *splitNet {
	rng := rand.New(rand.NewPCG(3, 4))
	param := func(name string, fill float32, shape ...int) *Param {
		x, err := tensor.New(shape...)
		if err != nil {
			t.Fatal(err)
		}
		for i := range x.Data() {
			x.Data()[i] = fill
			if fill == 0 {
				x.Data()[i] = float32(rng.NormFloat64())
			}
		}
		return NewParam(name, x)
	}
	n := &splitNet{w: param("w", 0, 5, 3), b: param("b", 0, 5), gain: param("gain", 1, 5), shift: param("shift", 0, 5),
		mean: param("mean", 0.5, 5), variance: param("variance", 2, 5), v: param("v", 0, 2, 5), rate: rate}
	n.mean.Buffer, n.variance.Buffer = true, true
	return n
}

func (n *splitNet) forward(t *Tape, x *Var) *Var {
	x = t.Linear(x, t.Param(n.w), t.Param(n.b))
	x = t.Tanh(t.BatchNorm(x, t.Param(n.gain), t.Param(n.shift), n.mean, n.variance, 0.1))
	return t.Linear(t.Dropout(x, n.rate), t.Param(n.v), nil)
}

func (n *splitNet) values() []*Param {
	return []*Param{n.w, n.b, n.gain, n.shift, n.v, n.mean, n.variance}
}

// run trains nothing but returns output, gradients and running averages of two
// passes on the same tape.
func (n *splitNet) run(t *testing.T, parts, workers, samples int) (all []float32) {
	t.Helper()
	rng := rand.New(rand.NewPCG(1, 2))
	x, err := tensor.New(samples, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(rng.NormFloat64())
	}
	tape := NewTape(Training(rng), Workers(workers))
	for range 2 {
		tape.Reset()
		in := tape.Const(x)
		tape.Track(in)
		y := tape.Split(parts, in, n.forward)
		if err := tape.Backward(tape.Mean(tape.Mul(y, y))); err != nil {
			t.Fatal(err)
		}
		all = append(append(all, y.Data()...), in.Grad()...)
	}
	for _, p := range n.values() {
		if p.Buffer {
			all = append(all, p.Value.Data()...)
		} else {
			all = append(all, p.Grad.Data()...)
		}
	}
	return all
}

func TestSplitEqualsWhole(t *testing.T) {
	for _, samples := range []int{2, 7, 33} {
		want := newSplitNet(t, 0).run(t, 1, 1, samples)
		for _, parts := range []int{2, 3, 8, 50} {
			got := newSplitNet(t, 0).run(t, parts, 4, samples)
			if len(got) != len(want) {
				t.Fatalf("%d values, want %d", len(got), len(want))
			}
			for i, w := range want {
				if math.Abs(float64(got[i]-w)) > 2e-5*max(1, math.Abs(float64(w))) {
					t.Fatalf("%d samples, %d parts: value %d is %v, want %v", samples, parts, i, got[i], w)
				}
			}
		}
	}
}

func TestSplitWorkers(t *testing.T) {
	want := newSplitNet(t, 0.3).run(t, 6, 1, 40)
	for _, workers := range []int{0, 2, 5, 20} {
		if got := newSplitNet(t, 0.3).run(t, 6, workers, 40); !slices.Equal(got, want) {
			t.Errorf("another result with %d workers", workers)
		}
	}
	if slices.Equal(newSplitNet(t, 0).run(t, 6, 1, 40), want) {
		t.Error("dropout did nothing")
	}
}

func TestSplitPrediction(t *testing.T) {
	n := newSplitNet(t, 0.3)
	x, _ := tensor.New(9, 3)
	for i := range x.Data() {
		x.Data()[i] = float32(i%5) - 2
	}
	tape := NewTape(NoGrad(), Workers(3))
	whole := slices.Clone(n.forward(tape, tape.Const(x)).Data())
	work := tape.Work()
	tape.Reset()
	y := tape.Split(4, tape.Const(x), n.forward)
	if y.Grad() != nil || tape.Work() != work {
		t.Errorf("gradient %v and work %d, want %d", y.Grad(), tape.Work(), work)
	}
	for i, w := range whole {
		if math.Abs(float64(y.Data()[i]-w)) > 1e-5 {
			t.Fatalf("value %d is %v, want %v", i, y.Data()[i], w)
		}
	}
}

func TestSplitPadding(t *testing.T) {
	x, _ := tensor.New(5, 2)
	tape := NewTape(Workers(2))
	in := tape.Const(x)
	pad := []bool{true, false, false, false, true, true, false, true, false, false}
	tape.SetPadding(pad)
	tape.Split(3, in, func(t *Tape, x *Var) *Var {
		p := slices.Clone(t.Padding())
		if len(p) != 2*x.Dim(0) {
			return t.Fail(errors.New("wrong padding"))
		}
		for i := range p {
			p[i] = !p[i]
		}
		t.SetPadding(p)
		return x
	})
	if err := tape.Err(); err != nil {
		t.Fatal(err)
	}
	for i, p := range tape.Padding() {
		if p == pad[i] {
			t.Fatalf("padding %v after %v", tape.Padding(), pad)
		}
	}
}

func TestSplitErrors(t *testing.T) {
	n := newSplitNet(t, 0)
	x, _ := tensor.New(8, 3)
	own := errors.New("own error")
	for name, c := range map[string]struct {
		f    func(t *Tape, x *Var) *Var
		want string
	}{
		"nil":    {func(*Tape, *Var) *Var { return nil }, "one result per sample"},
		"single": {func(t *Tape, x *Var) *Var { return t.Mean(x) }, "one result per sample"},
		"all":    {func(t *Tape, _ *Var) *Var { return t.Fail(own) }, "own error"},
		"one": {func(t *Tape, x *Var) *Var {
			if t.member == 1 {
				return t.Fail(own) // the others wait in BatchNorm
			}
			return n.forward(t, x)
		}, "own error"},
		"different": {func(t *Tape, x *Var) *Var {
			if t.member == 1 {
				return x
			}
			return n.forward(t, x)
		}, "same operations"},
	} {
		for _, workers := range []int{1, 4} {
			tape := NewTape(Training(nil), Workers(workers))
			tape.Split(4, tape.Const(x), c.f)
			if err := tape.Err(); err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("%s: error %v, want %q", name, err, c.want)
			}
		}
	}
	tape := NewTape()
	tape.Fail(own)
	if tape.Split(2, nil, n.forward); !errors.Is(tape.Err(), own) {
		t.Error(tape.Err())
	}
}

func TestSplitPanic(t *testing.T) {
	defer func() {
		if recover() != "broken layer" {
			t.Error("the panic did not reach the caller")
		}
	}()
	x, _ := tensor.New(8, 3)
	tape := NewTape(Workers(4))
	tape.Split(4, tape.Const(x), func(t *Tape, x *Var) *Var {
		if t.member == 2 {
			panic("broken layer")
		}
		return x
	})
}
